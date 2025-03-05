import os
import json
import torch
import numpy as np
import cv2
from PIL import Image, ImageFilter
from diffusers import StableDiffusionPipeline, StableDiffusionControlNetImg2ImgPipeline, ControlNetModel
from transformers import pipeline
import random
import argparse
from tqdm import tqdm
import logging
from pathlib import Path
import yaml
from typing import List, Dict, Any, Tuple, Optional, Union, Callable

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("augmentation.log")
    ]
)
logger = logging.getLogger("satellite_augmentation")

# Default configuration
DEFAULT_CONFIG = {
    "seed": 42,
    "base_model_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "target_size": [512, 512],
    "strength": 0.5,
    "guidance_scale": 7.5,
    "num_inference_steps": 100,
    "controlnets": [
        {
            "type": "canny",
            "model_path": "lllyasviel/sd-controlnet-canny",
            "parameters": {
                "low_threshold": 100,
                "high_threshold": 200,
                "blur_size": [5, 5]
            }
        },
        {
            "type": "depth",
            "model_path": "lllyasviel/sd-controlnet-depth",
            "parameters": {
                "lower_percentile": 5,
                "upper_percentile": 95
            }
        }
    ],
    "augmentation_styles": {
        "snow": {
            "prompt": "Satellite image covered in snow, photo-realistic, detailed terrain",
            "negative_prompt": "low quality, blurry, distorted, noisy",
            "controlnet_conditioning_scale": [0.6, 0.8]
        },
        "night": {
            "prompt": "Night-time satellite image, moonlit landscape, photo-realistic, detailed terrain",
            "negative_prompt": "low quality, blurry, distorted, noisy, daylight",
            "controlnet_conditioning_scale": [0.7, 0.7]
        },
        "cloudy": {
            "prompt": "Satellite image with scattered clouds, photo-realistic, detailed terrain",
            "negative_prompt": "low quality, blurry, distorted, noisy, complete cloud cover",
            "controlnet_conditioning_scale": [0.6, 0.7]
        },
        "autumn": {
            "prompt": "Satellite image in autumn, fall colors, photo-realistic, detailed terrain",
            "negative_prompt": "low quality, blurry, distorted, noisy, snow, green vegetation",
            "controlnet_conditioning_scale": [0.5, 0.7]
        }
    },
    "images_dir": "images",
    "geojson_path": "data/geojson_files/xView_train_sample_cropped.geojson",
    "output_dir": "augmented_images",
    "save_control_images": False,
    "batch_size": 1
}

class SatelliteAugmenter:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.set_seed(config["seed"])
        self.setup_device()
        self.load_models()
        self.prepare_directories()
        
    def set_seed(self, seed: int):
        """Set seeds for reproducibility"""
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
    def setup_device(self):
        """Set up the appropriate device for computation"""
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        
        self.depth_device = 0 if self.device in ["cuda", "mps"] else -1
        logger.info(f"Using device: {self.device}")
        
    def load_models(self):
        """Load the required models for image augmentation"""
        logger.info("Loading models...")
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        
        # Load ControlNet models based on configuration
        self.controlnets = []
        self.controlnet_types = []
        
        for controlnet_config in self.config.get("controlnets", []):
            model_path = controlnet_config.get("model_path")
            controlnet_type = controlnet_config.get("type")
            
            if not model_path or not controlnet_type:
                logger.warning(f"Skipping controlnet with missing configuration: {controlnet_config}")
                continue
            
            logger.info(f"Loading controlnet {controlnet_type} from {model_path}")
            controlnet = ControlNetModel.from_pretrained(
                model_path,
                torch_dtype=dtype
            )
            self.controlnets.append(controlnet)
            self.controlnet_types.append(controlnet_type)
        
        if not self.controlnets:
            logger.warning("No controlnets configured. Using default controlnets.")
            self.controlnet_types = ["canny", "depth"]
            self.controlnets = [
                ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=dtype),
                ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-depth", torch_dtype=dtype)
            ]
        
        # Load base model
        base_pipe = StableDiffusionPipeline.from_pretrained(
            self.config["base_model_id"], 
            torch_dtype=dtype
        )
        
        # Create pipeline with configured control models
        self.pipe = StableDiffusionControlNetImg2ImgPipeline(
            vae=base_pipe.vae,
            text_encoder=base_pipe.text_encoder,
            tokenizer=base_pipe.tokenizer,
            unet=base_pipe.unet,
            scheduler=base_pipe.scheduler,
            safety_checker=base_pipe.safety_checker if hasattr(base_pipe, "safety_checker") else None,
            feature_extractor=base_pipe.feature_extractor if hasattr(base_pipe, "feature_extractor") else None,
            controlnet=self.controlnets
        )
        
        self.pipe.to(self.device)
        
        # Enable memory optimizations
        if self.device == "cuda" and hasattr(self.pipe, "enable_xformers_memory_efficient_attention"):
            self.pipe.enable_xformers_memory_efficient_attention()
        
        # Load depth estimator if a depth controlnet is configured
        if "depth" in self.controlnet_types:
            logger.info("Loading depth estimator...")
            self.depth_estimator = pipeline("depth-estimation", model="Intel/dpt-hybrid-midas", device=self.depth_device)
        
        logger.info(f"Loaded {len(self.controlnets)} controlnets: {', '.join(self.controlnet_types)}")
        logger.info("All models loaded successfully")
        
    def prepare_directories(self):
        """Create output directories"""
        for style in self.config["augmentation_styles"].keys():
            style_dir = os.path.join(self.config["output_dir"], style)
            os.makedirs(style_dir, exist_ok=True)
            
        if self.config["save_control_images"]:
            os.makedirs(os.path.join(self.config["output_dir"], "control_images"), exist_ok=True)
    
    def generate_control_image(self, pil_image, controlnet_type: str) -> Image.Image:
        """Generate a control image based on controlnet type"""
        # Find the controlnet config
        controlnet_config = next((c for c in self.config.get("controlnets", []) 
                                if c.get("type") == controlnet_type), {})
        params = controlnet_config.get("parameters", {})
        
        if controlnet_type == "canny":
            return self._generate_canny_control(pil_image, params)
        elif controlnet_type == "depth":
            return self._generate_depth_control(pil_image, params)
        elif controlnet_type == "mlsd":
            return self._generate_mlsd_control(pil_image, params)
        elif controlnet_type == "scribble":
            return self._generate_scribble_control(pil_image, params)
        elif controlnet_type == "pose":
            return self._generate_pose_control(pil_image, params)
        elif controlnet_type == "normal":
            return self._generate_normal_control(pil_image, params)
        elif controlnet_type == "segmentation":
            return self._generate_segmentation_control(pil_image, params)
        else:
            logger.warning(f"Unknown controlnet type: {controlnet_type}. Using canny as fallback.")
            return self._generate_canny_control(pil_image, {})
    
    def _generate_canny_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a control image using Canny edge detection"""
        image_np = np.array(pil_image)
        # Convert to grayscale
        image_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur for noise reduction
        blur_size = params.get("blur_size", [5, 5])
        if not isinstance(blur_size, list) or len(blur_size) != 2:
            blur_size = [5, 5]
        
        image_blurred = cv2.GaussianBlur(image_gray, tuple(blur_size), 0)
        
        # Use configured thresholds or compute dynamically
        low_threshold = params.get("low_threshold")
        high_threshold = params.get("high_threshold")
        
        if low_threshold is None or high_threshold is None:
            median_val = np.median(image_blurred)
            low_threshold = int(max(0, 0.66 * median_val))
            high_threshold = int(min(255, 1.33 * median_val))
        
        edges = cv2.Canny(image_blurred, threshold1=low_threshold, threshold2=high_threshold)
        # Convert edges to a 3-channel PIL image
        control_image = Image.fromarray(edges).convert("RGB")
        return control_image

    def _generate_depth_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a depth map using the depth estimator"""
        if not hasattr(self, "depth_estimator"):
            logger.error("Depth estimator not loaded but depth controlnet requested")
            # Return a blank image as fallback
            return Image.new('RGB', pil_image.size, color=(0, 0, 0))
            
        depth_result = self.depth_estimator(pil_image)
        depth_map = depth_result["depth"]
        
        # Convert to numpy array and use percentiles for normalization
        depth_map = np.array(depth_map)
        lower = params.get("lower_percentile", 5)
        upper = params.get("upper_percentile", 95)
        
        lower, upper = np.percentile(depth_map, lower), np.percentile(depth_map, upper)
        depth_map = np.clip(depth_map, lower, upper)
        depth_map = (depth_map - lower) / (upper - lower + 1e-8)
        depth_map = (depth_map * 255).astype(np.uint8)
        
        # Convert normalized depth map to a 3-channel image
        depth_map_rgb = Image.fromarray(depth_map).convert("RGB")
        return depth_map_rgb
        
    def _generate_mlsd_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a control image using MLSD (Line detection)"""
        # Placeholder for MLSD implementation
        # In a real implementation, you would use a line detection model here
        logger.warning("MLSD controlnet not fully implemented")
        return pil_image
        
    def _generate_scribble_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a scribble control image"""
        # Placeholder for scribble implementation
        # You could convert edges to scribble-like drawings
        logger.warning("Scribble controlnet not fully implemented")
        return pil_image
        
    def _generate_pose_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a pose control image"""
        # Placeholder for pose implementation
        # In a real implementation, you would use a pose estimation model
        logger.warning("Pose controlnet not fully implemented")
        return pil_image
        
    def _generate_normal_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a normal map control image"""
        # Placeholder for normal map implementation
        logger.warning("Normal map controlnet not fully implemented")
        return pil_image
        
    def _generate_segmentation_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a segmentation control image"""
        # Placeholder for segmentation implementation
        logger.warning("Segmentation controlnet not fully implemented")
        return pil_image
    
    def process_image(self, image_path: str, style: str) -> Tuple[str, bool]:
        """Process a single image with the specified augmentation style"""
        filename = os.path.basename(image_path)
        style_config = self.config["augmentation_styles"][style]
        output_path = os.path.join(self.config["output_dir"], style, f"{style}_{filename}")
        
        # Skip if already processed
        if os.path.exists(output_path):
            return output_path, False
        
        try:
            original_image = Image.open(image_path).convert("RGB")
            target_size = tuple(self.config["target_size"])
            original_image = original_image.resize(target_size)
            
            # Generate control images based on configured controlnet types
            control_images = []
            for controlnet_type in self.controlnet_types:
                control_image = self.generate_control_image(original_image, controlnet_type)
                control_images.append(control_image)
                
                # Save control images if configured
                if self.config["save_control_images"]:
                    control_dir = os.path.join(self.config["output_dir"], "control_images")
                    control_image.save(os.path.join(control_dir, f"{controlnet_type}_{filename}"))
            
            # Get conditioning scale - ensure it matches the number of controlnets
            conditioning_scale = style_config.get("controlnet_conditioning_scale", [0.6] * len(self.controlnet_types))
            if len(conditioning_scale) != len(self.controlnet_types):
                logger.warning(f"Conditioning scale length {len(conditioning_scale)} doesn't match controlnet count {len(self.controlnet_types)}. Adjusting...")
                if len(conditioning_scale) > len(self.controlnet_types):
                    conditioning_scale = conditioning_scale[:len(self.controlnet_types)]
                else:
                    conditioning_scale.extend([0.6] * (len(self.controlnet_types) - len(conditioning_scale)))
            
            # Generate augmented image
            augmented = self.pipe(
                prompt=style_config["prompt"],
                negative_prompt=style_config["negative_prompt"],
                image=original_image,
                control_image=control_images,
                strength=self.config["strength"],
                guidance_scale=self.config["guidance_scale"],
                num_inference_steps=self.config["num_inference_steps"],
                controlnet_conditioning_scale=conditioning_scale
            ).images[0]
            
            # Save augmented image
            augmented.save(output_path)
            return output_path, True
            
        except Exception as e:
            logger.error(f"Error processing {filename} with style {style}: {e}")
            return None, False
    
    def update_geojson(self, geojson_data: Dict[str, Any], augmented_images: Dict[str, List[str]]):
        """Update GeoJSON with augmentation information"""
        for feature in geojson_data.get("features", []):
            image_id = feature["properties"].get("image_id", "")
            if image_id in augmented_images:
                feature["properties"]["augmentations"] = augmented_images[image_id]
        
        # Save updated GeoJSON
        for style in self.config["augmentation_styles"].keys():
            updated_geojson_path = os.path.join(self.config["output_dir"], f"metadata_{style}.geojson")
            with open(updated_geojson_path, "w") as f:
                json.dump(geojson_data, f, indent=2)
            logger.info(f"Saved updated GeoJSON for {style} to {updated_geojson_path}")
    
    def run(self, styles: Optional[List[str]] = None):
        """Run the augmentation pipeline"""
        if styles is None:
            styles = list(self.config["augmentation_styles"].keys())
        
        # Load GeoJSON data
        geojson_data = None
        geojson_path = self.config["geojson_path"]
        if os.path.exists(geojson_path):
            try:
                with open(geojson_path, "r") as f:
                    geojson_data = json.load(f)
                logger.info(f"Loaded GeoJSON from {geojson_path}")
            except Exception as e:
                logger.error(f"Error loading GeoJSON: {e}")
        
        # Find all image files
        images_dir = self.config["images_dir"]
        image_files = []
        for ext in [".png", ".jpg", ".tif", ".jpeg"]:
            image_files.extend(list(Path(images_dir).glob(f"*{ext}")))
            image_files.extend(list(Path(images_dir).glob(f"*{ext.upper()}")))
        
        logger.info(f"Found {len(image_files)} images to process")
        
        # Process images with each style
        augmented_images = {}
        for style in styles:
            logger.info(f"Processing style: {style}")
            style_dir = os.path.join(self.config["output_dir"], style)
            os.makedirs(style_dir, exist_ok=True)
            
            for image_path in tqdm(image_files, desc=f"Applying {style} style"):
                image_id = os.path.basename(image_path)
                output_path, success = self.process_image(str(image_path), style)
                
                if success:
                    if image_id not in augmented_images:
                        augmented_images[image_id] = []
                    augmented_images[image_id].append({
                        "style": style,
                        "path": output_path
                    })
        
        # Update GeoJSON if available
        if geojson_data:
            self.update_geojson(geojson_data, augmented_images)
        
        logger.info("Augmentation pipeline completed successfully")
        return augmented_images


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file or use defaults"""
    config = DEFAULT_CONFIG.copy()
    
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                
            # Merge user config with defaults
            for key, value in user_config.items():
                if key in config and isinstance(config[key], dict) and isinstance(value, dict):
                    config[key].update(value)
                else:
                    config[key] = value
            
            logger.info(f"Loaded configuration from {config_path}")
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
    
    return config


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Satellite Image Augmentation Pipeline")
    parser.add_argument("--config", type=str, help="Path to configuration YAML file")
    parser.add_argument("--images", type=str, help="Path to images directory")
    parser.add_argument("--output", type=str, help="Output directory")
    parser.add_argument("--geojson", type=str, help="Path to GeoJSON metadata file")
    parser.add_argument("--styles", type=str, nargs='+', 
                        help="Augmentation styles to apply (e.g., snow night cloudy)")
    parser.add_argument("--save-control-images", action="store_true", 
                        help="Save control images for debugging")
    args = parser.parse_args()
    return args


def main():
    """Main entry point"""
    args = parse_arguments()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.images:
        config["images_dir"] = args.images
    if args.output:
        config["output_dir"] = args.output
    if args.geojson:
        config["geojson_path"] = args.geojson
    if args.save_control_images:
        config["save_control_images"] = True
    
    # Initialize and run augmenter
    augmenter = SatelliteAugmenter(config)
    augmenter.run(styles=args.styles)


if __name__ == "__main__":
    main()