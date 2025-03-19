import os
import re
import time
import json
import torch
import shutil
import random
import logging
import argparse
import numpy as np
import sys
from datetime import datetime
from PIL import Image
from glob import glob
from typing import Dict, List, Any, Tuple, Optional, Union, Callable
from pathlib import Path
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(stream=sys.stdout),  # Output to stdout for immediate visibility
    ]
)
logger = logging.getLogger('Diffusion')

# Ensure logs are immediately visible
for handler in logger.handlers:
    if hasattr(handler, 'flush'):
        handler.flush = lambda: sys.stdout.flush()

# Global imports needed for diffusion models
try:
    from diffusers import (
        StableDiffusionControlNetImg2ImgPipeline,
        StableDiffusionImg2ImgPipeline,
        ControlNetModel,
        DDIMScheduler,
        AutoencoderKL
    )
    from diffusers.utils import load_image
    
    # Import the FLUX-specific components if they're available
    try:
        from flux_pipeline import FluxPipeline, FluxControlPipeline
    except ImportError:
        logger.warning("FLUX components not found. FLUX models will not be available.")
        FluxPipeline = None
        FluxControlPipeline = None
        
    DIFFUSERS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Diffusers library not available: {e}")
    DIFFUSERS_AVAILABLE = False

import cv2
from PIL import ImageFilter
from controlnet_aux import CannyDetector
from image_gen_aux import DepthPreprocessor
from transformers import pipeline
import yaml

def debug_log(message, level="INFO", progress=None):
    """
    Enhanced logging function with optional progress indicator
    
    Args:
        message: The message to log
        level: Log level (INFO, WARNING, ERROR)
        progress: Optional progress percentage (0-100)
    """
    if level == "WARNING":
        logger.warning(message)
    elif level == "ERROR":
        logger.error(message)
    else:
        if progress is not None:
            prefix = f"[{progress:3.0f}%] "
            logger.info(f"{prefix}{message}")
        else:
            logger.info(message)
    
    sys.stdout.flush()  # Force output to be written immediately

# Default configuration
DEFAULT_CONFIG = {
    "seed": 42,
    "base_model_id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "model_type": "stable-diffusion",  # can be 'stable-diffusion' or 'flux'
    "target_size": [512, 512],
    "strength": 0.5,
    "guidance_scale": 7.5,
    "num_inference_steps": 100,
    "max_sequence_length": 256,  # for FLUX models
    "selected_images": [],
    "multi_gpu": True,
    "controlnets": [
        {
            "type": "canny",
            "model_path": "lllyasviel/sd-controlnet-canny",
            "flux_model_path": "black-forest-labs/FLUX.1-Canny-dev-lora",
            "adapter_name": "canny",
            "adapter_weight": 0.85,
            "parameters": {
                "low_threshold": 100,
                "high_threshold": 200,
                "blur_size": [5, 5]
            }
        },
        {
            "type": "depth",
            "model_path": "lllyasviel/sd-controlnet-depth",
            "flux_model_path": "black-forest-labs/FLUX.1-Depth-dev-lora",
            "adapter_name": "depth",
            "adapter_weight": 0.85,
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
            "controlnet_conditioning_scale": [0.6, 0.8],
            "enabled": True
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
        """Set up the appropriate device for computation with multi-GPU support"""
        self.devices = []
        self.multi_gpu = self.config.get("multi_gpu", True)
        
        # Check for CUDA (NVIDIA) GPUs
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            if num_gpus > 1 and self.multi_gpu:
                self.devices = [f"cuda:{i}" for i in range(num_gpus)]
                self.device = "cuda"
                self.main_device = 0  # Set main device to first GPU
                gpu_names = [torch.cuda.get_device_name(i) for i in range(num_gpus)]
                logger.info(f"Multi-GPU setup enabled with {num_gpus} GPUs: {', '.join(gpu_names)}")
                logger.info(f"Main device set to: cuda:{self.main_device}")
            else:
                self.device = "cuda"
                self.devices = ["cuda:0"]
                self.main_device = 0
                logger.info(f"Using single GPU: {torch.cuda.get_device_name(0)}")
        # Check for MPS (Apple Silicon)
        elif torch.backends.mps.is_available():
            self.device = "mps"
            self.devices = ["mps"]
            self.main_device = "mps"
            logger.info("Using Apple MPS device")
        # Fall back to CPU
        else:
            self.device = "cpu"
            self.devices = ["cpu"]
            self.main_device = "cpu"
            logger.info("No GPU detected, using CPU")
        
        # Depth estimator device setting
        self.depth_device = 0 if self.device in ["cuda", "mps"] else -1
        
    def load_models(self):
        """Load the required models for image augmentation with multi-GPU support"""
        logger.info("Loading models...")
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        
        # Determine if we're using FLUX models
        using_flux = self.config.get("model_type", "").lower() == "flux"
        
        # If using FLUX, ensure all controlnets have proper adapter settings
        if using_flux:
            # Map of default adapter settings for each controlnet type
            flux_adapter_defaults = {
                "canny": {
                    "adapter_name": "canny",
                    "flux_model_path": "black-forest-labs/FLUX.1-Canny-dev-lora",
                    "adapter_weight": 0.85
                },
                "depth": {
                    "adapter_name": "depth",
                    "flux_model_path": "black-forest-labs/FLUX.1-Depth-dev-lora",
                    "adapter_weight": 0.85
                }
                # Add more controlnet types as they become available
            }
            
            # Update controlnets with missing adapter settings
            for i, controlnet in enumerate(self.config.get("controlnets", [])):
                if controlnet.get("enabled", True) and controlnet.get("type") in flux_adapter_defaults:
                    # Set default adapter values if missing
                    if not controlnet.get("adapter_name"):
                        self.config["controlnets"][i]["adapter_name"] = flux_adapter_defaults[controlnet["type"]]["adapter_name"]
                        logger.info(f"Set default adapter_name '{flux_adapter_defaults[controlnet['type']]['adapter_name']}' for {controlnet['type']} controlnet")
                    
                    if not controlnet.get("flux_model_path"):
                        self.config["controlnets"][i]["flux_model_path"] = flux_adapter_defaults[controlnet["type"]]["flux_model_path"]
                        logger.info(f"Set default flux_model_path '{flux_adapter_defaults[controlnet['type']]['flux_model_path']}' for {controlnet['type']} controlnet")
                    
                    if not controlnet.get("adapter_weight"):
                        self.config["controlnets"][i]["adapter_weight"] = flux_adapter_defaults[controlnet["type"]]["adapter_weight"]
                        logger.info(f"Set default adapter_weight {flux_adapter_defaults[controlnet['type']]['adapter_weight']} for {controlnet['type']} controlnet")
        
        # Set up multi-GPU device mapping if available
        device_map = None
        if self.config["multi_gpu"] and len(self.devices) > 1:
            # Set device map to "balanced" (only supported option)
            device_map = "balanced"
            logger.info(f"Using device_map='{device_map}' for multi-GPU model distribution")
            # Disable model CPU offloading when using device_map
            self.use_cpu_offload = False
            logger.info("CPU offloading is disabled when using device map for multi-GPU setup")
        else:
            # If only one GPU, use that device directly and enable CPU offloading if needed
            device_map = None
            self.use_cpu_offload = self.config["multi_gpu"]  # Only use CPU offload if multi_gpu flag is set
            logger.info(f"Using single device: {self.devices[0]}")
            logger.info(f"CPU offloading is {'enabled' if self.use_cpu_offload else 'disabled'}")
        
        # Initialize processors for FLUX controlnets early
        if using_flux:
            try:
                logger.info("Initializing FLUX processors...")
                self.canny_processor = CannyDetector()
                self.depth_processor = DepthPreprocessor.from_pretrained("LiheYoung/depth-anything-large-hf")
                logger.info("Successfully initialized FLUX processors")
            except Exception as e:
                logger.warning(f"Error initializing FLUX processors: {e}")
                logger.warning("Will continue without control image support")
                self.canny_processor = None
                self.depth_processor = None
        
        # Load ControlNet models based on configuration
        self.controlnets = []
        self.controlnet_types = []
        
        for i, controlnet_config in enumerate(self.config.get("controlnets", [])):
            if not controlnet_config.get("enabled", True):
                continue
                
            controlnet_type = controlnet_config.get("type")
            
            if using_flux:
                # For FLUX models, we need the controlnet type
                if not controlnet_type:
                    logger.warning(f"Skipping FLUX controlnet with missing type: {controlnet_config}")
                    continue
                    
                # Add the controlnet type and continue - we'll load adapters later
                self.controlnet_types.append(controlnet_type)
                continue
            else:
                # For stable diffusion, we need both model_path and type
                model_path = controlnet_config.get("model_path")
                if not model_path or not controlnet_type:
                    logger.warning(f"Skipping controlnet with missing configuration: {controlnet_config}")
                    continue
                
                # Determine which device to place this controlnet on
                target_device = self.devices[i % len(self.devices)] if len(self.devices) > 1 else self.devices[0]
                logger.info(f"Loading controlnet {controlnet_type} from {model_path} on {target_device}")
                
                try:
                    # Load standard ControlNet model
                    controlnet_kwargs = {
                        "torch_dtype": dtype,
                        "use_safetensors": True,
                        "safety_checker": None,
                        "low_cpu_mem_usage": True
                    }
                    
                    # For multi-GPU setups, attempt to apply device map to controlnet as well if possible
                    if device_map and hasattr(ControlNetModel, "from_pretrained") and "device_map" in ControlNetModel.from_pretrained.__code__.co_varnames:
                        logger.info(f"Loading controlnet with device_map={device_map}")
                        controlnet_kwargs["device_map"] = device_map
                        controlnet = ControlNetModel.from_pretrained(model_path, **controlnet_kwargs)
                    else:
                        # Fall back to manual device placement
                        controlnet = ControlNetModel.from_pretrained(model_path, **controlnet_kwargs)
                        controlnet.to(target_device)
                        logger.info(f"Manually placed controlnet on {target_device}")
                    
                    self.controlnets.append(controlnet)
                    self.controlnet_types.append(controlnet_type)
                except Exception as e:
                    logger.warning(f"Error loading controlnet: {e}")
                    continue
        
        # Load base model
        main_device = self.devices[0]  # Main model always on first device
        logger.info(f"Loading base model on {main_device}")
        
        try:
            if using_flux:
                # Load FLUX model with proper device mapping
                logger.info(f"Loading FLUX model with device_map={device_map}")
                
                # Important: Use "balanced" explicitly rather than a potential different value from the config
                model_device_map = "balanced" if self.config["multi_gpu"] and len(self.devices) > 1 else None
                logger.info(f"Setting explicit device_map='{model_device_map}' for model distribution")
                
                base_pipe = FluxPipeline.from_pretrained(
                    "black-forest-labs/FLUX.1-schnell",
                    torch_dtype=torch.bfloat16,
                    use_safetensors=True,
                    low_cpu_mem_usage=True,
                    device_map=model_device_map  # Use explicit balanced mapping
                )
                
                # Create FLUX ControlNet pipeline with the same device mapping
                logger.info(f"Creating FLUX ControlNet pipeline with device_map={model_device_map}")
                self.pipe = FluxControlPipeline.from_pretrained(
                    base_pipe.name_or_path,  # Use the same model path for consistency
                    torch_dtype=torch.bfloat16,
                    device_map=model_device_map  # Use explicit balanced mapping
                )
                
                # Store reference to base pipe for fallback
                self.base_pipe = base_pipe

                # Expose active model devices for debugging
                model_device_set = set()
                if hasattr(self.pipe, "hf_device_map"):
                    for device in self.pipe.hf_device_map.values():
                        model_device_set.add(device)
                logger.info(f"Model distributed across devices: {model_device_set}")
                
                # Create a standard FLUX pipeline as fallback if controlnet fails
                self.pipe_img2img = base_pipe
                
                # Collect all adapter information first
                enabled_adapters = []
                for controlnet_config in self.config.get("controlnets", []):
                    if controlnet_config.get("enabled", True):
                        adapter_name = controlnet_config.get("adapter_name")
                        adapter_weight = controlnet_config.get("adapter_weight", 0.85)
                        flux_model_path = controlnet_config.get("flux_model_path")
                        
                        if adapter_name and flux_model_path and flux_model_path.strip():
                            enabled_adapters.append({
                                "name": adapter_name,
                                "weight": adapter_weight,
                                "path": flux_model_path
                            })
                
                # Load LoRA adapters - first clear any existing adapters
                adapters_loaded = False
                if enabled_adapters:
                    try:
                        # Disable any existing adapters first
                        if hasattr(self.pipe, "disable_adapters"):
                            self.pipe.disable_adapters()
                            logger.info("Disabled existing adapters before loading new ones")
                        
                        # Reset any existing adapter settings as fallback
                        if hasattr(self.pipe, "_active_adapters"):
                            self.pipe._active_adapters = {}
                            logger.info("Reset active adapters dictionary")
                            
                            # Load each adapter
                            for adapter in enabled_adapters:
                                try:
                                    logger.info(f"Loading FLUX adapter {adapter['name']} from {adapter['path']}")
                                    # Use additional parameters to help with memory management
                                    self.pipe.load_lora_weights(
                                        adapter['path'], 
                                        adapter_name=adapter['name'],
                                        use_safetensors=True,
                                        low_cpu_mem_usage=True
                                    )
                                    adapters_loaded = True
                                    logger.info(f"Successfully loaded FLUX adapter {adapter['name']} with weight {adapter['weight']}")
                                except Exception as e:
                                    logger.warning(f"Failed to load FLUX adapter {adapter['name']}: {e}")
                                
                        # Set adapter weights after loading all adapters
                        if adapters_loaded:
                            # Create a dictionary of adapter names to weights
                            adapter_weights = {adapter["name"]: adapter["weight"] for adapter in enabled_adapters}
                            try:
                                # Set all adapters with their respective weights
                                self.pipe.set_adapters(adapter_weights)
                                logger.info(f"Set weights for {len(adapter_weights)} adapters: {adapter_weights}")
                            except Exception as e:
                                logger.warning(f"Failed to set adapter weights with dictionary: {e}")
                                # Try alternate approach using individual adapter setting
                                try:
                                    for name, weight in adapter_weights.items():
                                        self.pipe.set_adapters(name, weight)
                                    logger.info(f"Set individual adapter weights")
                                except Exception as e2:
                                    logger.warning(f"Failed to set individual adapter weights: {e2}")
                            
                            # Free up some memory after loading all adapters
                            import gc
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            logger.info("Cleared memory cache after loading adapters")
                    except Exception as e:
                        logger.warning(f"Error during adapter setup: {e}")
                
                # If no adapters were loaded successfully, log a warning
                if not adapters_loaded:
                    logger.warning("No FLUX adapters were loaded successfully. Will use base model without control.")
                    
                # Make sure we have canny and depth processors regardless of adapter loading
                try:
                    self.canny_processor = CannyDetector()
                    self.depth_processor = DepthPreprocessor.from_pretrained("LiheYoung/depth-anything-large-hf")
                    logger.info("Successfully loaded control image processors for FLUX")
                except Exception as e:
                    logger.warning(f"Failed to load control image processors for FLUX: {e}")
            else:
                # Load standard Stable Diffusion model
                base_pipe = StableDiffusionPipeline.from_pretrained(
                    self.config["base_model_id"],
                    torch_dtype=dtype,
                    use_safetensors=True,
                    safety_checker=None,
                    low_cpu_mem_usage=True
                )
                base_pipe.to(main_device)
                
                # Create standard ControlNet pipeline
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
                self.pipe.to(main_device)
                
                # Create standard Img2Img pipeline as fallback option
                self.pipe_img2img = StableDiffusionImg2ImgPipeline(
                    vae=base_pipe.vae,
                    text_encoder=base_pipe.text_encoder,
                    tokenizer=base_pipe.tokenizer,
                    unet=base_pipe.unet,
                    scheduler=base_pipe.scheduler,
                    safety_checker=base_pipe.safety_checker if hasattr(base_pipe, "safety_checker") else None,
                    feature_extractor=base_pipe.feature_extractor if hasattr(base_pipe, "feature_extractor") else None,
                )
                self.pipe_img2img.to(main_device)
            
            # Enable memory optimizations
            if self.device == "cuda":
                if hasattr(self.pipe, "enable_xformers_memory_efficient_attention"):
                    self.pipe.enable_xformers_memory_efficient_attention()
                    logger.info("Enabled xformers memory efficient attention")
                
                # Only enable CPU offloading if we're not using device_map
                if not device_map and self.use_cpu_offload and hasattr(self.pipe, "enable_model_cpu_offload"):
                    logger.info("Enabling CPU offloading for memory optimization")
                    self.pipe.enable_model_cpu_offload()
                    if hasattr(self.pipe_img2img, "enable_model_cpu_offload"):
                        self.pipe_img2img.enable_model_cpu_offload()
                    logger.info("Enabled model CPU offloading")
            
            logger.info(f"Successfully loaded {'FLUX' if using_flux else 'Stable Diffusion'} pipeline")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
        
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
        logger.warning("MLSD controlnet not fully implemented")
        return pil_image
        
    def _generate_scribble_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a scribble control image"""
        # Placeholder for scribble implementation
        logger.warning("Scribble controlnet not fully implemented")
        return pil_image
        
    def _generate_pose_control(self, pil_image: Image.Image, params: Dict[str, Any]) -> Image.Image:
        """Generate a pose control image"""
        # Placeholder for pose implementation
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
    
    def process_image(self, prompt, negative_prompt, control_image=None, seed=None, steps=None):
        """Process an image with the model."""
        # Default to configured steps if not provided
        steps = steps or self.config["num_inference_steps"]
        
        # Setup generator for reproducibility
        if seed is None:
            seed = random.randint(0, 2147483647)
        
        # With balanced mapping, we need to use the first device for the generator
        if self.config["multi_gpu"] and len(self.devices) > 1:
            generator = torch.Generator(device=f"cuda:{self.main_device}").manual_seed(seed)
        else:
            generator = torch.Generator(device="cuda").manual_seed(seed)
        
        # Free up memory before inference
        torch.cuda.empty_cache()
        
        logger.info(f"Running inference with prompt: '{prompt}', seed: {seed}")
        
        # Check which pipeline to use (controlnet or regular)
        try:
            if control_image is not None and hasattr(self, 'pipe'):
                # When using balanced map, we need to handle control_image device issues
                if torch.is_tensor(control_image):
                    # Move to CPU first to avoid device conflicts
                    control_image = control_image.cpu()
                
                # Check if we have active adapters and verify they are loaded
                active_adapters = []
                try:
                    if hasattr(self.pipe, 'unet') and hasattr(self.pipe.unet, 'get_active_adapters'):
                        active_adapters = self.pipe.unet.get_active_adapters()
                        logger.info(f"Active adapters before inference: {active_adapters}")
                        if not active_adapters and self.config.get("use_peft", False):
                            # Adapters deactivated, reactivate them
                            logger.warning("Adapters are deactivated, reactivating...")
                            self._setup_adapters()
                except Exception as e:
                    logger.warning(f"Error checking adapters: {str(e)}")
                
                # With balanced mapping, the model can be on different devices
                # Get the appropriate unet device for our controlnet images
                target_device = "cuda"
                try:
                    if hasattr(self.pipe, 'unet') and hasattr(self.pipe.unet, 'device'):
                        unet_device = self.pipe.unet.device
                        # If unet is distributed, use first device
                        if str(unet_device) == "meta":
                            # Check if there's a device map to get the first device
                            if hasattr(self.pipe.unet, 'hf_device_map'):
                                for module, device in self.pipe.unet.hf_device_map.items():
                                    if not str(device).startswith("cuda"):
                                        continue
                                    target_device = device
                                    break
                        else:
                            target_device = unet_device
                        
                        logger.info(f"Target device for control image: {target_device}")
                except Exception as e:
                    logger.warning(f"Error determining unet device: {e}")
                    target_device = f"cuda:{self.main_device}"
                
                # Attempt to run inference with control image
                try:
                    # For PIL images we let the pipeline handle it
                    # For tensors we need to move to the right device
                    input_image = control_image.to(target_device) if torch.is_tensor(control_image) else control_image
                    
                    result = self.pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=input_image,
                        num_inference_steps=steps,
                        generator=generator
                    ).images[0]
                    return result
                except RuntimeError as e:
                    error_str = str(e)
                    logger.warning(f"Error with FLUX controlnet pipeline: {error_str}")
                    
                    # If it's a device mismatch, try to recover
                    if "device" in error_str.lower() and "expected device" in error_str.lower():
                        logger.info("Device mismatch detected, attempting to correct...")
                        
                        try:
                            # Try to manually move control image to 'cuda'
                            if torch.is_tensor(control_image):
                                # Try again with the control image on the main CUDA device
                                input_image = control_image.to("cuda")
                                
                                result = self.pipe(
                                    prompt=prompt,
                                    negative_prompt=negative_prompt,
                                    image=input_image,
                                    num_inference_steps=steps,
                                    generator=generator
                                ).images[0]
                                return result
                        except Exception as retry_e:
                            logger.warning(f"Failed second attempt with controlnet: {retry_e}")
                        
                        # If still failing, fall back to basic pipeline
                        logger.info("Falling back to basic pipeline without controlnet")
                        if hasattr(self, 'base_pipe'):
                            # Ensure the base pipe is ready
                            if hasattr(self.base_pipe, 'device') and self.base_pipe.device.type == 'meta':
                                logger.info("Moving base_pipe from meta device")
                                # Force-load the model to a specific device
                                self.base_pipe.to(f"cuda:{self.main_device}")
                            
                            result = self.base_pipe(
                                prompt=prompt,
                                negative_prompt=negative_prompt,
                                num_inference_steps=steps,
                                generator=generator
                            ).images[0]
                            return result
            
            # If no controlnet or if controlnet failed, use the base pipeline
            if hasattr(self, 'base_pipe'):
                # Optimize for faster inference
                if self.base_pipe.safety_checker is not None:
                    self.base_pipe.safety_checker = lambda images, **kwargs: (images, False)
                
                result = self.base_pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps,
                    generator=generator
                ).images[0]
                return result
            
            raise ValueError("No suitable pipeline found for inference")
            
        except Exception as e:
            logger.error(f"Error during inference: {str(e)}")
            if hasattr(self, 'base_pipe'):
                # Last resort fallback
                logger.info("Using base pipeline as last resort")
                result = self.base_pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps,
                    generator=generator
                ).images[0]
                return result
            raise
    
    def process_satellite_image(self, image_path: str, style: str, force: bool = False) -> Tuple[str, bool]:
        """Process a single satellite image with the specified augmentation style"""
        filename = os.path.basename(image_path)
        
        # Verify style exists in configuration
        if style not in self.config.get("augmentation_styles", {}):
            logger.error(f"Style '{style}' not found in configuration. Available styles: {list(self.config.get('augmentation_styles', {}).keys())}")
            return None, False
            
        style_config = self.config["augmentation_styles"][style]
        output_path = os.path.join(self.config["output_dir"], style, f"{style}_{filename}")
        
        # Skip if already processed and not forcing regeneration
        if os.path.exists(output_path) and not force:
            logger.info(f"Image {filename} with style {style} already exists, skipping...")
            return output_path, False
        
        try:
            logger.info(f"======= STARTING DIFFUSION FOR {filename} WITH STYLE '{style}' =======")
            logger.info(f"Starting to process {filename} with style '{style}'")
            
            # Load and resize original image
            logger.info(f"Loading and preparing original image: {filename}")
            load_start = time.time()
            original_image = Image.open(image_path).convert("RGB")
            target_size = tuple(self.config["target_size"])
            original_image = original_image.resize(target_size)
            logger.info(f"Image loaded and resized to {target_size} in {time.time() - load_start:.2f}s")
            
            # Check if we're using FLUX models
            using_flux = self.config.get("model_type", "").lower() == "flux"
            
            if using_flux:
                # For FLUX models, we prepare control images differently
                control_image = None
                
                for controlnet_type in self.controlnet_types:
                    logger.info(f"Generating {controlnet_type} control image for FLUX")
                    control_start = time.time()
                    
                    try:
                        if controlnet_type == "canny" and hasattr(self, "canny_processor") and self.canny_processor is not None:
                            control_image = self.canny_processor(
                                original_image,
                                low_threshold=50,
                                high_threshold=200,
                                detect_resolution=1024,
                                image_resolution=1024
                            )
                            logger.info(f"Generated canny control image in {time.time() - control_start:.2f}s")
                            break  # FLUX only uses one control image, so we break after first success
                        elif controlnet_type == "depth" and hasattr(self, "depth_processor") and self.depth_processor is not None:
                            control_image = self.depth_processor(original_image)[0].convert("RGB")
                            logger.info(f"Generated depth control image in {time.time() - control_start:.2f}s")
                            break  # FLUX only uses one control image, so we break after first success
                        else:
                            logger.warning(f"Skipping {controlnet_type} control image - processor not available")
                            continue
                    except Exception as e:
                        logger.warning(f"Error generating {controlnet_type} control image: {e}")
                        logger.warning(f"Will continue without this control type")
                        continue
                
                # Use our improved process_image method which handles device mismatches
                logger.info(f"Running FLUX diffusion with prompt: '{style_config['prompt']}'")
                
                try:
                    # Call our new process_image method with proper error handling
                    result = self.process_image(
                        prompt=style_config["prompt"],
                        negative_prompt=style_config.get("negative_prompt", ""),
                        control_image=control_image,
                        seed=self.config["seed"],
                        steps=self.config["num_inference_steps"]
                    )
                except Exception as e:
                    logger.error(f"Error during FLUX diffusion: {e}")
                    import traceback
                    logger.error(f"Traceback: {traceback.format_exc()}")
                    return None, False
            
            else:
                # Regular stable diffusion processing (existing code)
                # This part would implement the stable diffusion logic...
                logger.error("Regular stable diffusion processing not implemented")
                return None, False
            
            # Save the result
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            result.save(output_path)
            logger.info(f"Successfully saved augmented image for {filename} with style {style}")
            
            return output_path, True
            
        except Exception as e:
            logger.error(f"Error processing {filename} with style {style}: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return None, False
    
    def update_geojson(self, geojson_data: Dict[str, Any], augmented_images: Dict[str, List[str]]):
        """Update GeoJSON with augmentation information"""
        if not geojson_data or "features" not in geojson_data:
            debug_log("No valid GeoJSON data provided for update", level="WARNING")
            return
            
        try:
            for style, image_paths in augmented_images.items():
                # Get all filenames without full paths
                image_filenames = [os.path.basename(path) for path in image_paths]
                
                # Remove style prefix from filenames if present
                original_filenames = []
                for filename in image_filenames:
                    # If filename starts with style name plus underscore, remove it
                    if filename.startswith(f"{style}_"):
                        original_filenames.append(filename[len(style)+1:])
                    else:
                        original_filenames.append(filename)
                
                debug_log(f"Updating GeoJSON for style {style} with {len(original_filenames)} images")
                
                # Create a copy of the GeoJSON for this style
                style_geojson = json.loads(json.dumps(geojson_data))
                
                # Filter features to only include those matching the augmented images
                updated_features = []
                for feature in style_geojson.get("features", []):
                    properties = feature.get("properties", {})
                    image_id = properties.get("image_id")
                    
                    # Skip features without image_id or not in our augmented set
                    if not image_id or image_id not in original_filenames:
                        continue
                        
                    # Update properties to indicate this is an augmented feature
                    properties["augmented"] = True
                    properties["augmentation_style"] = style
                    updated_features.append(feature)
                
                if not updated_features:
                    debug_log(f"No features found for augmented images with style {style}", level="WARNING")
                    continue
                    
                style_geojson["features"] = updated_features
                
                # Save updated GeoJSON
                output_dir = os.path.join(self.config["output_dir"], style)
                updated_geojson_path = os.path.join(output_dir, f"{style}_annotations.geojson")
                
                with open(updated_geojson_path, "w") as f:
                    json.dump(style_geojson, f)
                    
                debug_log(f"Saved updated GeoJSON for {style} to {updated_geojson_path}")
        except Exception as e:
            debug_log(f"Error updating GeoJSON: {e}", level="ERROR")
    
    def run(self, styles: Optional[List[str]] = None, force: bool = False):
        """Run the augmentation pipeline"""
        debug_log("Initializing augmentation pipeline")
        
        # Log configuration in a more concise way
        config_summary = {
            "seed": self.config.get("seed", 42),
            "base_model": self.config.get("base_model_id", ""),
            "target_size": self.config.get("target_size", []),
            "strength": self.config.get("strength", 0.5),
            "guidance_scale": self.config.get("guidance_scale", 10.0),
            "num_inference_steps": self.config.get("num_inference_steps", 100),
            "images_dir": self.config.get("images_dir", ""),
            "output_dir": self.config.get("output_dir", ""),
            "active_controlnets": [cn["type"] for cn in self.config.get("controlnets", []) if cn.get("enabled", True)],
            "active_styles": list(self.config["augmentation_styles"].keys()),
            "selected_images": self.config.get("selected_images", [])
        }
        debug_log(f"Configuration summary: {json.dumps(config_summary, indent=2)}")
        debug_log(f"Force overwrite is {'ENABLED' if force else 'DISABLED'}")
        
        # Set up random seed
        seed = self.config.get("seed", 42)
        debug_log(f"Setting random seed to {seed}")
        self.set_seed(seed)
        
        # Prepare directories
        os.makedirs(self.config["output_dir"], exist_ok=True)
        
        # Determine styles to process - only use styles from the config
        if not styles:
            # Only process styles explicitly in the configuration
            styles = list(self.config["augmentation_styles"].keys())
        else:
            # Filter provided styles by those in the config
            styles = [s for s in styles if s in self.config["augmentation_styles"]]
        
        debug_log(f"Processing styles: {', '.join(styles)}")
        
        # Load GeoJSON data
        geojson_data = None
        geojson_path = self.config.get("geojson_path")
        if geojson_path and os.path.exists(geojson_path):
            try:
                with open(geojson_path, "r") as f:
                    geojson_data = json.load(f)
                debug_log(f"Loaded GeoJSON from {geojson_path}")
            except Exception as e:
                debug_log(f"Error loading GeoJSON: {e}", level="ERROR")
        
        # Find all image files
        images_dir = self.config["images_dir"]
        image_files = []
        for ext in [".png", ".jpg", ".tif", ".jpeg"]:
            image_files.extend(list(Path(images_dir).glob(f"*{ext}")))
        
        # Filter by selected images if specified
        selected_images = self.config.get("selected_images", [])
        if selected_images:
            debug_log(f"Filtering to {len(selected_images)} selected images: {', '.join(selected_images)}")
            image_files = [img for img in image_files if os.path.basename(str(img)) in selected_images]
            debug_log(f"Found {len(image_files)} matching selected images")
        
        if not image_files:
            debug_log("No images found to process", level="WARNING")
            return
            
        debug_log(f"Found {len(image_files)} images to process")
        
        # Process images with each style
        augmented_images = {}
        total_styles = len(styles)
        total_images = len(image_files)
        total_tasks = total_styles * total_images
        completed_tasks = 0
        
        for style_idx, style in enumerate(styles):
            # Calculate overall progress
            style_progress = (style_idx / total_styles) * 100 if total_styles > 0 else 0
            debug_log(f"Processing style: {style} - {style_idx+1}/{total_styles}", progress=style_progress)
            
            style_dir = os.path.join(self.config["output_dir"], style)
            os.makedirs(style_dir, exist_ok=True)
            
            style_config = self.config["augmentation_styles"].get(style, {})
            prompt = style_config.get("prompt", "")
            debug_log(f"Starting generation for style '{style}' with prompt: {prompt}")
            
            if not image_files:
                debug_log("No images to process. Skipping style.")
                continue
                
            for img_idx, image_path in enumerate(image_files):
                # Calculate overall progress percentage
                completed_tasks = (style_idx * total_images) + img_idx
                overall_progress = (completed_tasks / total_tasks) * 100 if total_tasks > 0 else 0
                image_id = os.path.basename(str(image_path))
                
                debug_log(f"Processing image [{img_idx+1}/{total_images}] {image_id}", progress=overall_progress)
                
                # Process the image
                start_time = time.time()
                try:
                    output_path, success = self.process_satellite_image(str(image_path), style, force=force)
                    elapsed_time = time.time() - start_time
                    
                    if success:
                        debug_log(f"======= SUCCESSFULLY COMPLETED DIFFUSION FOR {image_id} WITH STYLE '{style}' ({elapsed_time:.2f}s) =======")
                        debug_log(f"Generated {image_id} with {style} style after {elapsed_time:.2f}s", progress=overall_progress+100/total_tasks)
                        if style not in augmented_images:
                            augmented_images[style] = []
                        augmented_images[style].append(output_path)
                    else:
                        debug_log(f"======= FAILED DIFFUSION FOR {image_id} WITH STYLE '{style}' ({elapsed_time:.2f}s) =======", level="ERROR")
                        debug_log(f"Failed to generate {image_id} with {style} style after {elapsed_time:.2f}s", level="ERROR")
                except Exception as e:
                    elapsed_time = time.time() - start_time
                    debug_log(f"======= EXCEPTION IN DIFFUSION FOR {image_id} WITH STYLE '{style}' ({elapsed_time:.2f}s) =======", level="ERROR")
                    debug_log(f"Exception while processing {image_id} with {style} style: {e} (after {elapsed_time:.2f}s)", level="ERROR")
        
        # Update GeoJSON if available
        if geojson_data and augmented_images:
            debug_log("Updating GeoJSON with augmentation information")
            self.update_geojson(geojson_data, augmented_images)
            debug_log("GeoJSON update successful")
        
        # Log summary
        total_augmented = sum(len(imgs) for imgs in augmented_images.values())
        debug_log("Augmentation pipeline completed")
        debug_log(f"Successfully generated {total_augmented} augmented images across {len(augmented_images)} styles")
        for style, images in augmented_images.items():
            debug_log(f"- {style}: {len(images)} images")
        
        # Return the map of augmented images
        return augmented_images

    def _setup_adapters(self):
        """Re-activate FLUX adapters for controlnet inferencing"""
        if not hasattr(self, 'pipe') or not hasattr(self.pipe, 'set_adapters'):
            logger.warning("Cannot setup adapters - pipe does not support adapters")
            return False
            
        try:
            # Collect all adapter information
            enabled_adapters = {}
            for controlnet_config in self.config.get("controlnets", []):
                if controlnet_config.get("enabled", True):
                    adapter_name = controlnet_config.get("adapter_name")
                    adapter_weight = controlnet_config.get("adapter_weight", 0.85)
                    
                    if adapter_name:
                        enabled_adapters[adapter_name] = adapter_weight
            
            # Set adapter weights
            if enabled_adapters:
                logger.info(f"Setting adapter weights: {enabled_adapters}")
                self.pipe.set_adapters(enabled_adapters)
                return True
            else:
                logger.warning("No enabled adapters found in configuration")
                return False
                
        except Exception as e:
            logger.error(f"Error setting up adapters: {e}")
            return False


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file or use defaults"""
    config = DEFAULT_CONFIG.copy()
    
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                user_config = yaml.safe_load(f)
                
            # Special handling for augmentation_styles - completely replace instead of merge
            if "augmentation_styles" in user_config:
                config["augmentation_styles"] = user_config.pop("augmentation_styles")
            
            # Merge the rest of the user config with defaults
            for key, value in user_config.items():
                if key in config and isinstance(config[key], dict) and isinstance(value, dict):
                    config[key].update(value)
                else:
                    config[key] = value
            
            logger.info(f"Loaded configuration from {config_path}")
            logger.info(f"Enabled styles: {list(config['augmentation_styles'].keys())}")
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
    parser.add_argument("--target-size", type=str, help="Target image size (e.g., 512x512)")
    parser.add_argument("--strength", type=float, help="Guidance strength")
    parser.add_argument("--steps", type=int, help="Number of inference steps")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--force", action="store_true", help="Force regeneration of images")
    parser.add_argument("--multi-gpu", action="store_true", help="Enable multi-GPU processing if available")
    parser.add_argument("--single-gpu", action="store_true", help="Disable multi-GPU processing even if multiple GPUs are available")
    args = parser.parse_args()
    return args


def main():
    """Main entry point"""
    args = parse_arguments()
    
    # Load configuration
    config = load_config(args.config)
    
    if args.target_size:
        width, height = map(int, args.target_size.split('x'))
        config["target_size"] = [width, height]
        
    if args.strength is not None:
        config["strength"] = args.strength
        
    if args.steps is not None:
        config["num_inference_steps"] = args.steps
        
    if args.seed is not None:
        config["seed"] = args.seed
        
    if args.save_control_images:
        config["save_control_images"] = True
        
    if args.output:
        config["output_dir"] = args.output
    
    # Handle GPU configuration
    if args.multi_gpu:
        config["multi_gpu"] = True
    elif args.single_gpu:
        config["multi_gpu"] = False
        
    # Initialize and run augmenter
    augmenter = SatelliteAugmenter(config)
    augmenter.run(styles=args.styles, force=args.force)


if __name__ == "__main__":
    main()