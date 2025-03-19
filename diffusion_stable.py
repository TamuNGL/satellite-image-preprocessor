import os
import json
import torch
import numpy as np
import cv2
from PIL import Image, ImageFilter
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionControlNetImg2ImgPipeline,
    ControlNetModel,
    FluxPipeline,
    FluxControlPipeline,
    FluxTransformer2DModel,
    StableDiffusionImg2ImgPipeline
)
from diffusers.utils import load_image
from controlnet_aux import CannyDetector
from image_gen_aux import DepthPreprocessor
from transformers import pipeline
import random
import argparse
from tqdm import tqdm
import logging
from pathlib import Path
import yaml
from typing import List, Dict, Any, Tuple, Optional, Union, Callable
import time
import sys
from datetime import datetime
import gc

# Try to import accelerate for advanced device mapping
try:
    from accelerate import init_empty_weights
    from accelerate.utils import infer_auto_device_map
    HAS_ACCELERATE = True
except ImportError:
    HAS_ACCELERATE = False

# Set up logging with immediate flushing for real-time visibility
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(stream=sys.stdout),  # Output to stdout for immediate visibility
    ]
)
logger = logging.getLogger('satellite_augmentation')

# Ensure logs are immediately visible
for handler in logger.handlers:
    if hasattr(handler, 'flush'):
        handler.flush = lambda: sys.stdout.flush()

def debug_log(message, level="INFO", flush=False):
    """Standardized logging function for consistent log format."""
    if level.upper() == "INFO":
        logger.info(message, flush=flush)
    elif level.upper() == "WARNING":
        logger.warning(message, flush=flush)
    elif level.upper() == "ERROR":
        logger.error(message, flush=flush)
    elif level.upper() == "DEBUG":
        logger.debug(message, flush=flush)
    else:
        logger.info(message, flush=flush)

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
                gpu_names = [torch.cuda.get_device_name(i) for i in range(num_gpus)]
                logger.info(f"Multi-GPU setup enabled with {num_gpus} GPUs: {', '.join(gpu_names)}")
            else:
                self.device = "cuda"
                self.devices = ["cuda:0"]
                logger.info(f"Using single GPU: {torch.cuda.get_device_name(0)}")
        # Check for MPS (Apple Silicon)
        elif torch.backends.mps.is_available():
            self.device = "mps"
            self.devices = ["mps"]
            logger.info("Using Apple MPS device")
        # Fall back to CPU
        else:
            self.device = "cpu"
            self.devices = ["cpu"]
            logger.info("No GPU detected, using CPU")
        
        # Depth estimator device setting
        self.depth_device = 0 if self.device in ["cuda", "mps"] else -1
        
    def load_models(self):
        """Load all the model components needed for diffusion."""
        import gc
        import torch
        from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
        from diffusers.utils import make_image_grid
        
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.cuda.empty_cache()
            gc.collect()
            
            # Check if we have multiple GPUs
            num_gpus = torch.cuda.device_count()
            self.has_multiple_gpus = num_gpus > 1
            debug_log(f"Available CUDA Devices: {num_gpus}")
            
            if self.has_multiple_gpus:
                gpu_names = [torch.cuda.get_device_name(i) for i in range(num_gpus)]
                debug_log(f"Multi-GPU setup enabled with {num_gpus} GPUs: {', '.join(gpu_names)}")
                device_map = "balanced"  # Better than "auto" for most setups
                debug_log(f"Using device_map='{device_map}' for multi-GPU model distribution")
                debug_log(f"CPU offloading is disabled when using device map for multi-GPU setup")
            else:
                device_map = None
                debug_log(f"Loading base model on {self.device}")
            
            # Initialize the FLUX module components
            if self.config.get("use_flux", True):
                try:
                    debug_log("Initializing FLUX processors...")
                    from diffusers import FluxPipeline, FluxControlNetModel, FluxControlNetPipeline
                    
                    # Load the base model pipe
                    if self.has_multiple_gpus:
                        debug_log(f"Loading FLUX model with device_map={device_map}")
                        # Use our optimized pipeline loading function
                        self.pipe_img2img = self._load_flux_pipeline(device_map=device_map)
                    else:
                        debug_log(f"Loading base model on {self.device}")
                        self.pipe_img2img = self._load_flux_pipeline(target_device=self.device)
                    
                    # Set up the FLUX controlnet with our new method
                    if self.config.get("use_controlnet", True):
                        controlnet_setup_success = self.setup_flux_controlnet()
                        if controlnet_setup_success:
                            debug_log("Successfully loaded FLUX pipeline")
                        else:
                            debug_log("FLUX controlnet setup had issues - falling back to base model only", level="WARNING")
                    
                    # Set up weights_only if needed
                    if self.config.get("weights_only", False):
                        debug_log("Enabling weights_only mode")
                        if hasattr(self.pipe_img2img, "enable_weights_only"):
                            self.pipe_img2img.enable_weights_only()
                except Exception as e:
                    debug_log(f"Error initializing FLUX model: {e}", level="ERROR")
                    self.pipe_img2img = None
            
            # Load ControlNet models based on configuration
            self.controlnets = []
            self.controlnet_types = []
            
            for i, controlnet_config in enumerate(self.config.get("controlnets", [])):
                if not controlnet_config.get("enabled", True):
                    continue
                    
                controlnet_type = controlnet_config.get("type")
                
                if self.config.get("use_flux", True):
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
                            "torch_dtype": torch.float16 if self.device != "cpu" else torch.float32,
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
                if self.config.get("use_flux", True):
                    # Load FLUX model with proper device mapping
                    logger.info(f"Loading FLUX model with device_map={device_map}")
                    base_pipe = FluxPipeline.from_pretrained(
                        "black-forest-labs/FLUX.1-schnell",
                        torch_dtype=torch.bfloat16,
                        use_safetensors=True,
                        low_cpu_mem_usage=True,
                        device_map=device_map  # This will distribute the model across GPUs if set
                    )
                    
                    # Create FLUX ControlNet pipeline with the same device mapping
                    logger.info(f"Creating FLUX ControlNet pipeline with device_map={device_map}")
                    
                    # Force more tensors to be on GPU by modifying device map settings
                    if device_map in ["balanced", "auto"] and HAS_ACCELERATE:
                        # Force first layers to be on GPU
                        try:
                            logger.info("Creating optimized device map for ControlNet pipeline")
                            # Create standard pipeline with a first GPU preference
                            self.pipe = FluxControlPipeline.from_pretrained(
                                base_pipe.name_or_path,
                                torch_dtype=torch.bfloat16,
                                device_map=device_map,
                                low_cpu_mem_usage=True,
                            )
                            
                            # Ensure critical components are on GPU
                            if hasattr(self.pipe, "to"):
                                for key_model in ["text_encoder", "controlnet"]:
                                    if hasattr(self.pipe, key_model):
                                        component = getattr(self.pipe, key_model)
                                        if hasattr(component, "to"):
                                            try:
                                                component.to(self.devices[0])
                                                logger.info(f"Moved {key_model} to {self.devices[0]}")
                                            except Exception as e:
                                                logger.warning(f"Failed to move {key_model} to GPU: {e}")
                        except Exception as e:
                            logger.warning(f"Failed to create optimized device map: {e}")
                            # Fall back to standard approach
                            self.pipe = FluxControlPipeline.from_pretrained(
                                base_pipe.name_or_path,
                                torch_dtype=torch.bfloat16,
                                device_map=device_map,
                                low_cpu_mem_usage=True,
                            )
                    else:
                        # Standard approach
                        self.pipe = FluxControlPipeline.from_pretrained(
                            base_pipe.name_or_path,
                            torch_dtype=torch.bfloat16,
                            device_map=device_map,
                            low_cpu_mem_usage=True,
                        )
                    
                    # Log model device allocation if using multi-GPU
                    if device_map:
                        try:
                            # Check if model has a hf_device_map attribute
                            if hasattr(self.pipe, 'hf_device_map'):
                                devices_used = set(self.pipe.hf_device_map.values())
                                logger.info(f"Model distributed across devices: {devices_used}")
                                # Check if meta device is being used (CPU offloading)
                                if 'meta' in devices_used:
                                    logger.warning("Some parameters are on 'meta' device (CPU offloaded) despite multi-GPU setup")
                                    logger.warning("This might indicate insufficient GPU memory or suboptimal distribution")
                        except Exception as e:
                            logger.warning(f"Error checking device allocation: {e}")
                    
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
                        torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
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
                    if not device_map and self.multi_gpu and hasattr(self.pipe, "enable_model_cpu_offload"):
                        logger.info("Enabling CPU offloading for memory optimization")
                        self.pipe.enable_model_cpu_offload()
                        if hasattr(self.pipe_img2img, "enable_model_cpu_offload"):
                            self.pipe_img2img.enable_model_cpu_offload()
                        logger.info("Enabled model CPU offloading")
                
                logger.info(f"Successfully loaded {'FLUX' if self.config.get('use_flux', True) else 'Stable Diffusion'} pipeline")
                
            except Exception as e:
                logger.error(f"Error loading models: {e}")
                raise
            
            # Load depth estimator if a depth controlnet is configured
            if "depth" in self.controlnet_types:
                logger.info("Loading depth estimator...")
                self.depth_estimator = pipeline("depth-estimation", model="Intel/dpt-hybrid-midas", device=self.depth_device)
            
            logger.info(f"Loaded {len(self.controlnets)} controlnets: {', '.join(self.controlnet_types)}")
            logger.info("All models loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
        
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
    
    def process_image(self, image_path: str, style: str, force: bool = False) -> Tuple[str, bool]:
        """Process a single image with the specified augmentation style"""
        filename = os.path.basename(image_path)
        
        # Verify style exists in configuration
        if style not in self.config.get("augmentation_styles", {}):
            debug_log(f"Style '{style}' not found in configuration. Available styles: {list(self.config.get('augmentation_styles', {}).keys())}", level="ERROR")
            return None, False
            
        style_config = self.config["augmentation_styles"][style]
        output_path = os.path.join(self.config["output_dir"], style, f"{style}_{filename}")
        
        # Skip if already processed and not forcing regeneration
        if os.path.exists(output_path) and not force:
            debug_log(f"Image {filename} with style {style} already exists, skipping...")
            return output_path, False
        
        try:
            debug_log(f"======= STARTING DIFFUSION FOR {filename} WITH STYLE '{style}' =======")
            debug_log(f"Starting to process {filename} with style '{style}'")
            
            # Load and resize original image
            debug_log(f"Loading and preparing original image: {filename}")
            load_start = time.time()
            original_image = Image.open(image_path).convert("RGB")
            target_size = tuple(self.config["target_size"])
            original_image = original_image.resize(target_size)
            debug_log(f"Image loaded and resized to {target_size} in {time.time() - load_start:.2f}s")
            
            # Check if we're using FLUX models
            using_flux = self.config.get("use_flux", True)
            
            if using_flux:
                # For FLUX models, we prepare control images differently
                control_images = []
                for controlnet_type in self.controlnet_types:
                    debug_log(f"Generating {controlnet_type} control image for FLUX")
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
                            control_images.append(control_image)
                            debug_log(f"Generated canny control image in {time.time() - control_start:.2f}s")
                        elif controlnet_type == "depth" and hasattr(self, "depth_processor") and self.depth_processor is not None:
                            control_image = self.depth_processor(original_image)[0].convert("RGB")
                            control_images.append(control_image)
                            debug_log(f"Generated depth control image in {time.time() - control_start:.2f}s")
                        else:
                            debug_log(f"Skipping {controlnet_type} control image - processor not available", level="WARNING")
                            continue
                        
                        # Save control images if configured
                        if self.config["save_control_images"]:
                            control_dir = os.path.join(self.config["output_dir"], "control_images")
                            os.makedirs(control_dir, exist_ok=True)
                            control_image.save(os.path.join(control_dir, f"{controlnet_type}_{filename}"))
                            debug_log(f"Saved {controlnet_type} control image")
                    except Exception as e:
                        debug_log(f"Error generating {controlnet_type} control image: {e}", level="WARNING")
                        debug_log(f"Will continue without this control type")
                        continue
                
                # Run FLUX diffusion
                debug_log(f"Running FLUX diffusion with prompt: '{style_config['prompt']}'")
                
                try:
                    # Set up generator for reproducibility
                    generator = torch.Generator("cpu").manual_seed(self.config["seed"])
                    
                    # Memory optimization for FLUX inference
                    gc.collect()
                    torch.cuda.empty_cache()  # Clear GPU cache before running inference
                    
                    # Verify adapter state if we're using controlnet
                    if hasattr(self.pipe, "get_active_adapters") and len(self.controlnet_types) > 0:
                        try:
                            active_adapters = self.pipe.get_active_adapters()
                            debug_log(f"Active FLUX adapters before inference: {active_adapters}")
                            
                            # Re-activate adapters if needed
                            if not active_adapters:
                                adapter_types = self.controlnet_types
                                adapter_weights = {adapter_type: 0.85 for adapter_type in adapter_types}
                                try:
                                    self.pipe.set_adapters(adapter_weights)
                                    debug_log(f"Re-activated adapters: {adapter_weights}")
                                except Exception as e:
                                    debug_log(f"Failed to re-activate adapters: {e}", level="WARNING")
                        except Exception as e:
                            debug_log(f"Error checking adapter state: {e}", level="WARNING")
                    
                    # Helper function to ensure consistent inference parameters
                    def run_flux_inference(self, pipeline, use_controlnet=False, control_image=None, style_config=None, filename=None, style=None, generator=None, target_size=(512, 512)):
                        """Run inference with FLUX pipeline with enhanced error handling."""
                        import torch
                        import gc
                        
                        if style_config is None:
                            style_config = {}
                        
                        # Common parameters for both pipeline types
                        kwargs = {
                            "prompt": style_config.get("prompt", ""),
                            "height": target_size[1],
                            "width": target_size[0],
                            "num_inference_steps": self.config.get("num_inference_steps", 50),
                            "guidance_scale": self.config.get("guidance_scale", 7.5),
                            "max_sequence_length": self.config.get("max_sequence_length", 256),
                            "generator": generator,
                        }
                        
                        # Add callback if filename is provided
                        if filename and style:
                            kwargs["callback_on_step_end"] = lambda pipe, step_index, timestep, callback_kwargs: self._log_progress(
                                step_index,
                                timestep,
                                None,
                                {"filename": filename, "style": style}
                            )
                        
                        # Add negative_prompt only if it exists in style_config
                        if style_config.get("negative_prompt"):
                            kwargs["negative_prompt"] = style_config.get("negative_prompt", "")
                        
                        # Add control image if using controlnet
                        if use_controlnet and control_image is not None:
                            kwargs["control_image"] = control_image
                        
                        # Run inference in inference mode for better memory efficiency
                        with torch.inference_mode():
                            try:
                                debug_log(f"Running inference with {'controlnet' if use_controlnet else 'base'} pipeline")
                                result = pipeline(**kwargs).images[0]
                            except RuntimeError as e:
                                error_str = str(e)
                                debug_log(f"RuntimeError during inference: {error_str}", level="WARNING")
                                
                                # Check for device mismatch errors (multiple variants)
                                device_mismatch = any([
                                    "Expected all tensors to be on the same device" in error_str,
                                    "Tensor on device meta" in error_str,
                                    "not on the expected device" in error_str,
                                    "expected device" in error_str and "but got" in error_str
                                ])
                                
                                if device_mismatch and use_controlnet:
                                    debug_log("Device mismatch detected between model components", level="WARNING")
                                    debug_log("Falling back to base model without controlnet", level="WARNING")
                                    
                                    # Try to use the base model without control image
                                    try:
                                        # Clone kwargs to avoid modifying the original
                                        base_kwargs = kwargs.copy()
                                        
                                        # Remove control image parameter
                                        if "control_image" in base_kwargs:
                                            base_kwargs.pop("control_image")
                                        
                                        debug_log("Running inference with base model", level="WARNING")
                                        # Use self.pipe_img2img instead of a local variable
                                        result = self.pipe_img2img(**base_kwargs).images[0]
                                    except Exception as fallback_error:
                                        debug_log(f"Fallback also failed: {fallback_error}", level="ERROR")
                                        raise RuntimeError(f"Both controlnet and fallback attempts failed: {error_str}")
                                else:
                                    # Re-raise other errors
                                    raise
                        
                        # Clean up memory
                        gc.collect()
                        torch.cuda.empty_cache()
                        
                        return result
                    
                    # Check if we have any control images - if not, proceed without control
                    if not control_images:
                        debug_log(f"No valid control images could be generated for {filename} using FLUX without controlnet", level="WARNING")
                        control_image_arg = None
                        
                        # Use base FLUX model without control
                        debug_log(f"Using base FLUX model without control images")
                        result = self.run_flux_inference(
                            self.pipe_img2img, 
                            use_controlnet=False,
                            style_config=style_config,
                            filename=filename,
                            style=style,
                            generator=generator,
                            target_size=target_size
                        )
                    else:
                        control_image_arg = control_images[0]  # FLUX only supports one control image at a time
                        
                        try:
                            # Run the FLUX controlnet pipeline
                            result = self.run_flux_inference(
                                self.pipe, 
                                use_controlnet=True, 
                                control_image=control_image_arg,
                                style_config=style_config,
                                filename=filename,
                                style=style,
                                generator=generator,
                                target_size=target_size
                            )
                        except Exception as control_error:
                            debug_log(f"Error with FLUX controlnet pipeline: {control_error}", level="WARNING")
                            debug_log(f"Falling back to base FLUX model without control", level="WARNING")
                            
                            # Fallback to base FLUX model
                            result = self.run_flux_inference(
                                self.pipe_img2img, 
                                use_controlnet=False,
                                style_config=style_config,
                                filename=filename,
                                style=style,
                                generator=generator,
                                target_size=target_size
                            )
                    
                except Exception as e:
                    debug_log(f"Error during FLUX diffusion: {e}", level="ERROR")
                    import traceback
                    debug_log(f"Traceback: {traceback.format_exc()}", level="ERROR")
                    return None, False
            
            else:
                # Generate control images for standard Stable Diffusion
                control_images = []
                for controlnet_type in self.controlnet_types:
                    debug_log(f"Generating {controlnet_type} control image")
                    control_start = time.time()
                    control_image = self.generate_control_image(original_image, controlnet_type)
                    
                    if control_image is None:
                        debug_log(f"Failed to generate control image for {controlnet_type}, skipping this controlnet", level="WARNING")
                        continue
                        
                    control_images.append(control_image)
                    debug_log(f"Generated {controlnet_type} control image in {time.time() - control_start:.2f}s")
                    
                    # Save control images if configured
                    if self.config["save_control_images"]:
                        control_dir = os.path.join(self.config["output_dir"], "control_images")
                        os.makedirs(control_dir, exist_ok=True)
                        control_image.save(os.path.join(control_dir, f"{controlnet_type}_{filename}"))
                        debug_log(f"Saved {controlnet_type} control image")
                
                # Run standard Stable Diffusion
                debug_log(f"Running diffusion with prompt: '{style_config['prompt']}'")
                
                try:
                    # Check if we have any control images - if not, we can proceed with non-controlled diffusion
                    # instead of failing with an error
                    if not control_images:
                        debug_log(f"No valid control images could be generated for {filename}, falling back to regular diffusion", level="WARNING")
                        
                        # Execute standard StableDiffusionImg2ImgPipeline without controlnet
                        result = self.pipe_img2img(
                            prompt=style_config["prompt"],
                            negative_prompt=style_config.get("negative_prompt", ""),
                            image=original_image,
                            num_inference_steps=self.config["num_inference_steps"],
                            strength=self.config["strength"],
                            guidance_scale=self.config["guidance_scale"],
                            callback_on_step_end=lambda pipe, step_index, timestep, callback_kwargs: self._log_progress(
                                step_index,
                                timestep,
                                None,
                                {"filename": filename, "style": style}
                            )
                        ).images[0]
                    else:
                        # Get conditioning scale
                        conditioning_scale = style_config.get("controlnet_conditioning_scale", [0.6] * len(control_images))
                        if len(conditioning_scale) != len(control_images):
                            debug_log(f"Mismatch between conditioning_scale length ({len(conditioning_scale)}) and control_images length ({len(control_images)})", level="WARNING")
                            # Adjust conditioning_scale to match control_images length
                            if len(conditioning_scale) > len(control_images):
                                conditioning_scale = conditioning_scale[:len(control_images)]
                            else:
                                conditioning_scale.extend([0.6] * (len(control_images) - len(conditioning_scale)))
                            debug_log(f"Adjusted conditioning_scale to length {len(conditioning_scale)}")
                        
                        # Execute ControlNet diffusion
                        result = self.pipe(
                            prompt=style_config["prompt"],
                            negative_prompt=style_config.get("negative_prompt", ""),
                            image=original_image,
                            control_image=control_images,
                            num_inference_steps=self.config["num_inference_steps"],
                            strength=self.config["strength"],
                            guidance_scale=self.config["guidance_scale"],
                            controlnet_conditioning_scale=conditioning_scale,
                            callback_on_step_end=lambda pipe, step_index, timestep, callback_kwargs: self._log_progress(
                                step_index,
                                timestep,
                                None,
                                {"filename": filename, "style": style}
                            )
                        ).images[0]
                        
                except Exception as e:
                    debug_log(f"Error during standard diffusion: {e}", level="ERROR")
                    import traceback
                    debug_log(f"Traceback: {traceback.format_exc()}", level="ERROR")
                    return None, False
            
            # Save the result
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            result.save(output_path)
            debug_log(f"Successfully saved augmented image for {filename} with style {style}")
            
            return output_path, True
            
        except Exception as e:
            debug_log(f"Error processing {filename} with style {style}: {e}", level="ERROR")
            import traceback
            debug_log(f"Traceback: {traceback.format_exc()}", level="ERROR")
            return None, False
    
    def _log_progress(self, step: Any, timestep: Any, latents: Any, pipe_kwargs: Dict[str, Any] = None):
        """Log the progress of the diffusion process"""
        try:
            # Defensive coding to handle None values
            if pipe_kwargs is None:
                pipe_kwargs = {}
            
            # If any of the arguments is actually the pipeline object, just return
            if any(str(arg).startswith("StableDiffusionControlNetImg2ImgPipeline") for arg in [step, timestep, latents] if arg is not None):
                return
            
            # Extract filename and style from pipe_kwargs if available
            filename = pipe_kwargs.get('filename', 'unknown')
            style = pipe_kwargs.get('style', 'unknown')
            
            # Get total steps from config or default to 100
            total_steps = self.config.get("num_inference_steps", 100)
            
            # Ensure total_steps is not None and is a numeric type
            if total_steps is None or total_steps <= 0 or not isinstance(total_steps, (int, float)):
                debug_log(f"Invalid total_steps value: {total_steps}, using default of 100")
                total_steps = 100  # Use a safe default
            
            # Safely convert step to integer
            try:
                step_num = int(step)
            except (ValueError, TypeError):
                # If step is not convertible to int, it might be a pipeline object or another non-numeric value
                # Just use 0 as a fallback
                debug_log(f"Could not convert step value to integer: {type(step)}")
                step_num = 0
                
            # Calculate percentage - scale to full range (0-100)
            # In img2img pipeline, the diffusion process only reports progress up to about 50% of the real work
            # The second half is post-processing that doesn't report progress
            # So we scale the percentage to cover the full range
            raw_percentage = (step_num / total_steps) * 100
            scaled_percentage = min(raw_percentage * 2, 100)  # Double the percentage but cap at 100%
            
            # Force a progress output at step 0 to ensure we see progress from the beginning
            if step_num == 0:
                debug_log(f"Diffusion starting - Image: {filename}, Style: {style}", progress=0.0)
                
            # Log progress more frequently for a smoother progress bar
            # Report progress on more steps for a smoother UX
            log_interval = max(1, total_steps // 20)  # More frequent updates (20 updates throughout the process)
            if step_num % log_interval == 0 or step_num == total_steps - 1 or step_num == 0:
                # Use a consistent format that our regex can reliably match
                debug_log(f"Diffusion in progress - Image: {filename}, Style: {style} [{scaled_percentage:.1f}%]", progress=scaled_percentage)
                
            # Force a final progress update to ensure we reach 100%
            if step_num == total_steps - 1:
                debug_log(f"Diffusion completed - Image: {filename}, Style: {style} [100.0%]", progress=100.0)
                
            # Return an empty dict to ensure callback_outputs is never None
            return {}
            
        except Exception as e:
            # Log any errors but don't crash the callback
            debug_log(f"Error in progress logging: {e}", level="ERROR")
            # Return an empty dict to ensure callback_outputs is never None
            return {}
    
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
                    output_path, success = self.process_image(str(image_path), style, force=force)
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

    def _load_flux_pipeline(self, device_map=None, target_device=None):
        """Load the FLUX pipeline with optional device mapping."""
        
        from accelerate import init_empty_weights
        from accelerate.utils import infer_auto_device_map
        import gc
        
        is_multi_gpu = device_map is not None
        debug_log(f"Loading FLUX model with device_map={device_map}")
        
        try:
            with init_empty_weights():
                # Initialize model in meta device first for better memory management
                base_model = FluxPipeline.from_pretrained(
                    self.config["base_model"],
                    use_safetensors=True,
                    token=True,
                )
            
            # For multi-GPU setups, ensure key components stay on GPU
            if is_multi_gpu and device_map in ["balanced", "auto"]:
                debug_log(f"Creating FLUX pipeline with device_map={device_map}")
                
                # For better performance, ensure text encoder stays on the first GPU
                # This helps prevent device mismatch errors later
                pipe = FluxPipeline.from_pretrained(
                    self.config["base_model"],
                    use_safetensors=True,
                    device_map=device_map,
                    token=True,
                    offload_folder="offload",
                    torch_dtype=torch.float16 if self.multi_gpu else torch.float32,
                )
                
                # Force text encoder to first GPU to reduce cross-device operations
                debug_log("Moving text_encoder to cuda:0")
                try:
                    # This might raise a warning about moving a model with accelerate hooks
                    # but it helps prevent device mismatch errors
                    pipe.text_encoder = pipe.text_encoder.to("cuda:0")
                    debug_log("Successfully moved text_encoder to cuda:0")
                except Exception as e:
                    debug_log(f"Warning when moving text_encoder: {e}", level="WARNING")
                
                # Log which devices are used
                devices_used = set()
                for name, module in pipe.named_modules():
                    if hasattr(module, 'device'):
                        devices_used.add(module.device)
                debug_log(f"Model distributed across devices: {devices_used}")
                
            else:
                # For single GPU, just use the target device
                pipe = FluxPipeline.from_pretrained(
                    self.config["base_model"],
                    torch_dtype=torch.float16 if self.multi_gpu else torch.float32,
                    use_safetensors=True,
                    token=True,
                )
                
                if target_device:
                    pipe = pipe.to(target_device)
                    debug_log(f"Moved FLUX pipeline to {target_device}")
            
            # Set appropriate scheduler
            pipe.scheduler = self._get_scheduler()
            
            # Memory management
            gc.collect()
            torch.cuda.empty_cache()
            
            # Return the loaded pipeline
            return pipe
            
        except Exception as e:
            debug_log(f"Error loading FLUX model: {e}", level="ERROR")
            raise

    def setup_flux_controlnet(self):
        """Set up FLUX ControlNet pipeline components with better error handling."""
        import torch
        import gc
        from diffusers import FluxControlNetModel
        
        active_controlnets = self.config.get("active_controlnets", [])
        if not active_controlnets:
            debug_log("No active controlnets specified, skipping ControlNet setup")
            return None
        
        try:
            # Create the control model
            debug_log("Initializing FLUX ControlNet model", flush=True)
            
            # Initialize processors based on active controlnets
            self.control_image_processors = {}
            for controlnet_type in active_controlnets:
                if controlnet_type == "canny":
                    if not hasattr(self, "canny_processor"):
                        from diffusers.utils import load_image
                        debug_log("Initializing Canny processor")
                        try:
                            from controlnet_aux import CannyDetector
                            self.canny_processor = CannyDetector()
                        except ImportError:
                            debug_log("controlnet_aux not found, using basic OpenCV Canny", level="WARNING")
                            import cv2
                            import numpy as np
                            
                            def process_canny(image, low_threshold=100, high_threshold=200):
                                image = np.array(image)
                                image = cv2.Canny(image, low_threshold, high_threshold)
                                image = image[:, :, None]
                                image = np.concatenate([image, image, image], axis=2)
                                return Image.fromarray(image)
                            
                            self.canny_processor = lambda image, detect_resolution=512: {
                                "control_image": process_canny(image.resize((detect_resolution, detect_resolution)))
                            }
                    
                    self.control_image_processors["canny"] = self.canny_processor
                    
                elif controlnet_type == "depth":
                    if not hasattr(self, "depth_processor"):
                        debug_log("Initializing Depth processor")
                        try:
                            import torch
                            from diffusers import DiffusionPipeline
                            from transformers import pipeline
                            
                            # Try to load the depth model with proper error handling
                            try:
                                self.depth_processor = DiffusionPipeline.from_pretrained(
                                    "LiheYoung/depth-anything-large-hf", 
                                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                                )
                                # Move to the first GPU
                                if torch.cuda.is_available():
                                    self.depth_processor.to("cuda:0")
                            except Exception as e:
                                debug_log(f"Could not load depth-anything: {e}", level="WARNING")
                                debug_log("Falling back to simpler depth estimator")
                                self.depth_processor = pipeline("depth-estimation")
                        except ImportError:
                            debug_log("Failed to load depth processor", level="ERROR")
                            # Create a dummy processor that just returns the image
                            self.depth_processor = lambda image: {"control_image": image}
                    
                    self.control_image_processors["depth"] = self.depth_processor
            
            debug_log(f"Successfully loaded control image processors for FLUX")
            
            # Load the controlnet model with validation
            def load_flux_adapter(controlnet_type):
                """Load a FLUX adapter with proper error handling."""
                adapter_name = controlnet_type
                adapter_weight = 0.85  # Default weight
                
                # Map of default adapter settings for each controlnet type
                flux_adapter_defaults = {
                    "canny": "black-forest-labs/FLUX.1-Canny-dev-lora",
                    "depth": "black-forest-labs/FLUX.1-Depth-dev-lora",
                }
                
                if controlnet_type not in flux_adapter_defaults:
                    debug_log(f"Unsupported controlnet type: {controlnet_type}", level="ERROR")
                    return False
                
                try:
                    adapter_path = flux_adapter_defaults[controlnet_type]
                    debug_log(f"Loading FLUX adapter {controlnet_type} from {adapter_path}")
                    
                    # Load the adapter with the PEFT library
                    self.pipe_img2img.load_adapter(
                        adapter_path,
                        adapter_name=adapter_name,
                        weight=adapter_weight,
                    )
                    
                    # Record loaded adapter and weight
                    if not hasattr(self, "flux_adapters"):
                        self.flux_adapters = {}
                    self.flux_adapters[adapter_name] = adapter_weight
                    
                    debug_log(f"Successfully loaded FLUX adapter {controlnet_type} with weight {adapter_weight}")
                    return True
                
                except Exception as e:
                    debug_log(f"Error loading FLUX adapter {controlnet_type}: {e}", level="ERROR")
                    return False
            
            # Load adapters for all active controlnets
            success = True
            for controlnet_type in active_controlnets:
                result = load_flux_adapter(controlnet_type)
                if not result:
                    success = False
            
            # Set adapter weights if any were loaded
            if hasattr(self, "flux_adapters") and self.flux_adapters:
                debug_log(f"Set weights for {len(self.flux_adapters)} adapters: {self.flux_adapters}")
                self.pipe_img2img.set_adapters(self.flux_adapters)
            
            # Clean up memory
            torch.cuda.empty_cache()
            gc.collect()
            debug_log("Cleared memory cache after loading adapters")
            
            return success
        
        except Exception as e:
            debug_log(f"Error setting up FLUX ControlNet: {e}", level="ERROR")
            return False

    def _load_auxiliary_models(self):
        """Load any additional models needed for the diffusion process."""
        import torch
        import gc
        
        try:
            # Load depth estimator if needed
            if "depth" in self.config.get("active_controlnets", []):
                if not hasattr(self, "depth_processor") or self.depth_processor is None:
                    debug_log("Loading depth estimator...")
                    try:
                        from diffusers import DiffusionPipeline
                        
                        # Try to load with proper error handling
                        self.depth_processor = DiffusionPipeline.from_pretrained(
                            "LiheYoung/depth-anything-large-hf",
                            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                        )
                        
                        # Move to first GPU to ensure consistency
                        if torch.cuda.is_available():
                            debug_log("Moving depth processor to cuda:0")
                            self.depth_processor.to("cuda:0")
                            
                    except Exception as e:
                        debug_log(f"Error loading depth estimator: {e}", level="WARNING")
                        debug_log("Using fallback depth estimator")
                        
                        try:
                            from transformers import pipeline
                            self.depth_processor = pipeline("depth-estimation")
                        except Exception as e2:
                            debug_log(f"Fallback depth estimator also failed: {e2}", level="ERROR")
                            # Create a dummy depth estimator
                            self.depth_processor = None
            
            # Load Canny processor if needed
            if "canny" in self.config.get("active_controlnets", []):
                if not hasattr(self, "canny_processor") or self.canny_processor is None:
                    debug_log("Loading Canny processor...")
                    try:
                        from controlnet_aux import CannyDetector
                        self.canny_processor = CannyDetector()
                    except ImportError:
                        debug_log("controlnet_aux not found, using basic OpenCV Canny", level="WARNING")
                        import cv2
                        import numpy as np
                        from PIL import Image
                        
                        def process_canny(image, low_threshold=100, high_threshold=200):
                            image = np.array(image)
                            image = cv2.Canny(image, low_threshold, high_threshold)
                            image = image[:, :, None]
                            image = np.concatenate([image, image, image], axis=2)
                            return Image.fromarray(image)
                        
                        self.canny_processor = lambda image, detect_resolution=512: {
                            "control_image": process_canny(image.resize((detect_resolution, detect_resolution)))
                        }
                
            # Clean up memory after loading models
            gc.collect()
            torch.cuda.empty_cache()
        
        except Exception as e:
            debug_log(f"Error loading auxiliary models: {e}", level="ERROR")
            # Continue without the auxiliary models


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