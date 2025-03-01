import json
import torch
import argparse
import numpy as np
import warnings
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from diffusers import (
    StableDiffusionImg2ImgPipeline, 
    DDIMScheduler, 
    AutoencoderKL, 
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    StableDiffusionControlNetImg2ImgPipeline,
    MultiControlNetModel,
    DPMSolverMultistepScheduler
)
import rasterio
from rasterio.features import rasterize
from shapely.geometry import shape

# Suppress PyTorch model loading warning about weights_only
# This is needed because controlnet_aux uses torch.load without weights_only parameter
warnings.filterwarnings(
    "ignore", 
    message="You are using `torch.load` with `weights_only=False`", 
    category=FutureWarning
)

# Add custom collate function
def custom_collate_fn(batch):
    """Custom collate function that handles PIL Images."""
    elem = batch[0]
    
    if isinstance(elem, dict):
        return {key: custom_collate_fn([d[key] for d in batch]) for key in elem}
    elif isinstance(elem, (list, tuple)):
        return [custom_collate_fn([d[i] for d in batch]) for i in range(len(elem))]
    elif isinstance(elem, Image.Image):
        # For PIL Images, just return the list without trying to collate
        return batch
    else:
        # Use default_collate for everything else (tensors, numbers, etc.)
        try:
            return torch.utils.data._utils.collate.default_collate(batch)
        except TypeError:
            # If default_collate fails, just return the batch as is
            return batch

class SatelliteDataset(Dataset):
    """Dataset for satellite images with optional GeoJSON labels."""
    
    def __init__(self, image_dir, geojson_path=None, transform=None):
        """
        Args:
            image_dir (str): Directory with satellite images
            geojson_path (str, optional): Path to GeoJSON file
            transform: Optional transforms to apply on images
        """
        self.image_dir = Path(image_dir)
        self.image_paths = list(self.image_dir.glob("*.tif"))
        if not self.image_paths:
            self.image_paths = list(self.image_dir.glob("*.png"))
        if not self.image_paths:
            self.image_paths = list(self.image_dir.glob("*.jpg"))
            
        self.transform = transform
        self.geojson_data = None
        
        # Load GeoJSON if provided
        if geojson_path:
            try:
                with open(geojson_path, 'r') as f:
                    self.geojson_data = json.load(f)
                print(f"Loaded GeoJSON with {len(self.geojson_data['features'])} features")
            except Exception as e:
                print(f"Error loading GeoJSON: {e}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Load image using rasterio for proper georeferencing
        try:
            with rasterio.open(img_path) as src:
                # Read as RGB
                img_array = src.read([1, 2, 3])
                # Transpose from (C, H, W) to (H, W, C)
                img_array = np.transpose(img_array, (1, 2, 0))
                
                # Normalize to 0-255 range if needed
                if img_array.dtype != np.uint8:
                    img_array = (img_array / img_array.max() * 255).astype(np.uint8)
                
                # Convert to PIL
                image = Image.fromarray(img_array)
                
                # Get metadata
                metadata = {
                    'transform': src.transform,
                    'crs': src.crs,
                    'bounds': src.bounds,
                    'filename': img_path.name
                }
                
                # Create mask from GeoJSON if available
                mask = None
                if self.geojson_data:
                    # Filter features for this image if image_id is in properties
                    img_features = [f for f in self.geojson_data['features'] 
                                    if 'image_id' in f['properties'] and 
                                    f['properties']['image_id'] == img_path.stem + '.tif']
                    
                    if img_features:
                        # Convert features to shapes
                        geometries = [shape(feature['geometry']) for feature in img_features]
                        # Rasterize shapes to create mask
                        mask = rasterize(
                            geometries,
                            out_shape=(src.height, src.width),
                            transform=src.transform,
                            fill=0,
                            default_value=1,
                            dtype=np.uint8
                        )
                        mask = Image.fromarray(mask * 255)
        
        except Exception as e:
            # Fallback to PIL for simpler images
            print(f"Warning: Using fallback loader for {img_path}: {e}")
            image = Image.open(img_path).convert('RGB')
            metadata = {'filename': img_path.name}
            mask = None
        
        # Apply any transformations
        if self.transform:
            image = self.transform(image)
            
        return {
            'image': image,
            'mask': mask,
            'metadata': metadata,
            'path': str(img_path)
        }

class DiffusionAugmenter:
    """Class for satellite image augmentation using diffusion models."""
    
    def __init__(self, model_id="stabilityai/stable-diffusion-2-1-base", device=None):
        """
        Args:
            model_id (str): Hugging Face model ID
            device: Device to use for inference
        """
        self.model_id = model_id
        
        # Automatically detect and set appropriate device
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
                print("MPS (Metal Performance Shaders) is available! Using MPS backend.")
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        
        self.device = device
        print(f"Using device: {self.device}")
        
        # Set up proper dtype based on device
        if self.device == "mps":
            # MPS requires float32 for stability
            self.dtype = torch.float32
            print("Using float32 precision for MPS compatibility")
        else:
            # Use half precision for CUDA to save memory
            self.dtype = torch.float16 if "cuda" in self.device else torch.float32
        
        # Load vae for better quality
        try:
            vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=self.dtype)
        except Exception as e:
            print(f"Failed to load custom VAE: {e}")
            vae = None
        
        # Special handling for MPS: load model to CPU first, then transfer
        if self.device == "mps":
            print("Loading model to CPU first for MPS compatibility...")
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                vae=vae,
                safety_checker=None,
                torch_dtype=self.dtype,
                variant="fp16" if self.dtype == torch.float16 else None
            )
            # Move to MPS after loading
            self.pipe.to(self.device)
        else:
            # Standard loading for other devices
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                vae=vae,
                safety_checker=None,
                torch_dtype=self.dtype,
                variant="fp16" if self.dtype == torch.float16 else None
            ).to(self.device)
        
        # Use DPMSolverMultistepScheduler for better quality and faster sampling
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        
        # Optimization for CUDA
        if "cuda" in self.device:
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                print("Enabled xformers for memory-efficient attention")
            except ImportError:
                print("xformers not available, using attention slicing")
                self.pipe.enable_attention_slicing()
            
        # MPS-specific optimizations
        if self.device == "mps":
            # Set appropriate attention slice size for MPS
            self.pipe.enable_attention_slicing(slice_size="auto")
            print("Enabled attention slicing for MPS compatibility")
            
        # Condition templates for different augmentations
        self.condition_templates = {
            "snow": "Satellite image of {}, covered in snow, photo-realistic, detailed terrain",
            "rain": "Satellite image of {}, during heavy rainfall, wet surface, photo-realistic",
            "desert": "Satellite image of {}, desert-like conditions, dry terrain, arid landscape, photo-realistic",
            "autumn": "Satellite image of {}, autumn colors, fall foliage, photo-realistic, detailed terrain",
            "spring": "Satellite image of {}, spring season, fresh vegetation, blooming, photo-realistic",
            "summer": "Satellite image of {}, summer season, lush vegetation, photo-realistic, detailed terrain",
            "winter": "Satellite image of {}, winter season, barren trees, photo-realistic, detailed terrain",
            "night": "Satellite image of {}, night time, darkness, photo-realistic, detailed terrain",
            "flood": "Satellite image of {}, flooding, water covering ground, photo-realistic",
            "fire": "Satellite image of {}, wildfire damage, burnt areas, photo-realistic"
        }
        
        # Negative prompts to improve quality
        self.negative_prompt = "blurry, bad quality, distorted, unrealistic colors, text, watermark"
    
    def _get_terrain_type(self, image, geojson_data=None):
        """
        Attempt to determine terrain type from image or GeoJSON.
        Simple implementation - could be improved with a classifier.
        """
        # This is a placeholder - a real implementation would use a classifier
        # or extract information from GeoJSON features
        return "terrain"
        
    def generate_augmentation(self, 
                              image, 
                              augmentation_type, 
                              strength=0.75, 
                              guidance_scale=7.5, 
                              num_inference_steps=50,
                              seed=None):
        """
        Generate an augmented version of the input image.
        
        Args:
            image (PIL.Image): Input satellite image
            augmentation_type (str): Type of augmentation (snow, rain, etc.)
            strength (float): Strength of the augmentation (0-1)
            guidance_scale (float): Guidance scale for diffusion
            num_inference_steps (int): Number of diffusion steps
            seed (int): Random seed for reproducibility
            
        Returns:
            PIL.Image: Augmented image
        """
        # Resize image if needed
        width, height = image.size
        if width != height:
            # Determine target size
            target_size = min(512, max(width, height))
            # Resize maintaining aspect ratio
            image = image.resize((target_size, target_size), Image.LANCZOS)
        
        # Set random seed if provided
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            # Set device-specific seed for MPS/CUDA
            if "cuda" in self.device:
                torch.cuda.manual_seed(seed)
            elif self.device == "mps":
                # MPS doesn't have a specific seed function, but global seed should work
                pass
        
        # Determine terrain type for better prompting
        terrain_type = self._get_terrain_type(image)
        
        # Get prompt template and format it
        if augmentation_type not in self.condition_templates:
            raise ValueError(f"Unknown augmentation type: {augmentation_type}")
        
        prompt = self.condition_templates[augmentation_type].format(terrain_type)
        
        # MPS-specific handling
        if self.device == "mps":
            # For MPS, we'll use a more conservative approach with fewer steps
            mps_steps = min(num_inference_steps, 75)  # Limit steps for MPS
            print(f"Using {mps_steps} steps for MPS compatibility (requested: {num_inference_steps})")
            
            try:
                # Run inference with appropriate error handling for MPS
                with torch.no_grad():
                    output = self.pipe(
                        prompt=prompt,
                        image=image,
                        strength=strength,
                        guidance_scale=guidance_scale,
                        num_inference_steps=mps_steps,
                        negative_prompt=self.negative_prompt
                    )
            except RuntimeError as e:
                if "MPS" in str(e):
                    print(f"MPS error: {e}")
                    print("Falling back to CPU for this generation...")
                    # Temporarily move to CPU
                    self.pipe.to("cpu")
                    with torch.no_grad():
                        output = self.pipe(
                            prompt=prompt,
                            image=image,
                            strength=strength,
                            guidance_scale=guidance_scale,
                            num_inference_steps=mps_steps,
                            negative_prompt=self.negative_prompt
                        )
                    # Move back to MPS
                    self.pipe.to("mps")
                else:
                    raise e
        else:
            # Standard inference for other devices
            with torch.no_grad():
                output = self.pipe(
                    prompt=prompt,
                    image=image,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    num_inference_steps=num_inference_steps,
                    negative_prompt=self.negative_prompt
                )
        
        # Return generated image
        return output.images[0]
    
    def generate_multiple_augmentations(self, 
                                       image, 
                                       augmentation_types=None, 
                                       strength=0.75,
                                       guidance_scale=7.5,
                                       num_inference_steps=50,
                                       seed=None):
        """
        Generate multiple augmentations for a single image.
        
        Args:
            image (PIL.Image): Input satellite image
            augmentation_types (list): List of augmentation types
            strength (float): Strength of the augmentation
            guidance_scale (float): Guidance scale for diffusion
            num_inference_steps (int): Number of diffusion steps
            seed (int): Random seed for reproducibility
            
        Returns:
            dict: Dictionary mapping augmentation types to generated images
        """
        if augmentation_types is None:
            augmentation_types = list(self.condition_templates.keys())
            
        results = {}
        for aug_type in augmentation_types:
            results[aug_type] = self.generate_augmentation(
                image, 
                aug_type, 
                strength, 
                guidance_scale, 
                num_inference_steps,
                seed
            )
            
        return results
    
    def augment_dataset(self, 
                        dataset, 
                        output_dir, 
                        augmentation_types=None, 
                        strength=0.75,
                        guidance_scale=7.5,
                        num_inference_steps=50,
                        batch_size=1,
                        num_workers=4,
                        save_metadata=True,
                        seed=None):
        """
        Augment an entire dataset and save the results.
        
        Args:
            dataset (SatelliteDataset): Dataset to augment
            output_dir (str): Directory to save augmented images
            augmentation_types (list): List of augmentation types
            strength (float): Strength of the augmentation
            guidance_scale (float): Guidance scale for diffusion
            num_inference_steps (int): Number of diffusion steps
            batch_size (int): Batch size for data loading
            num_workers (int): Number of workers for data loading
            save_metadata (bool): Whether to save metadata
            seed (int): Random seed for reproducibility
        """
        if augmentation_types is None:
            augmentation_types = list(self.condition_templates.keys())
            
        # Create output directory
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # MPS-specific adjustments
        if self.device == "mps":
            # MPS works better with fewer workers
            num_workers = min(num_workers, 2)
            batch_size = 1  # Ensure batch size is 1 for MPS
            print(f"Adjusted for MPS: batch_size={batch_size}, num_workers={num_workers}")
        
        # Create dataloader with custom collate function to handle PIL images
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            collate_fn=custom_collate_fn  # Add custom collate function
        )
        
        # Process each image
        for batch in tqdm(dataloader, desc="Augmenting dataset"):
            images = batch['image']
            metadata = batch['metadata']
            paths = batch['path']
            
            for i, (image, meta, path) in enumerate(zip(images, metadata, paths)):
                # Create directory for this image
                image_name = Path(path).stem
                image_dir = output_dir / image_name
                image_dir.mkdir(exist_ok=True)
                
                # Save original image as TIFF
                original_path = image_dir / "original.tif"
                image.save(str(original_path), format='TIFF', compression='lzw')
                
                # Generate augmentations
                results = self.generate_multiple_augmentations(
                    image,
                    augmentation_types,
                    strength,
                    guidance_scale,
                    num_inference_steps,
                    seed
                )
                
                # Save augmented images as TIFF
                for aug_type, aug_image in results.items():
                    aug_path = image_dir / f"{aug_type}.tif"
                    aug_image.save(str(aug_path), format='TIFF', compression='lzw')
                
                # Save metadata if requested
                if save_metadata:
                    metadata_path = image_dir / "metadata.json"
                    with open(metadata_path, 'w') as f:
                        # Convert non-serializable items to strings
                        serializable_meta = {k: str(v) for k, v in meta.items()}
                        serializable_meta['augmentation_settings'] = {
                            'model': self.model_id,
                            'strength': strength,
                            'guidance_scale': guidance_scale,
                            'num_inference_steps': num_inference_steps,
                            'augmentation_types': augmentation_types,
                            'seed': seed
                        }
                        json.dump(serializable_meta, f, indent=2)

class ControlNetAugmenter(DiffusionAugmenter):
    """Augmenter using ControlNet to maintain spatial alignment."""
    
    def __init__(self, model_id="stabilityai/stable-diffusion-2-1-base", device=None):
        """
        Initialize ControlNet-based augmenter for better spatial alignment.
        Uses Hugging Face's ControlNetModel directly for better compatibility.
        """
        # Initialize parent class first
        super().__init__(model_id, device)
        
        # Store reference to the original img2img pipeline
        self.img2img_pipe = self.pipe
        
        # Check for MPS compatibility with ControlNet
        if self.device == "mps":
            print("Warning: ControlNet may have limited compatibility with MPS. Attempting to initialize...")
            
        # Identify the SD model version to use compatible ControlNet models
        self.is_sd_xl = "xl" in model_id.lower() or "sdxl" in model_id.lower()
        self.is_sd_2 = "2" in model_id.lower() and not self.is_sd_xl
        self.is_sd_1 = not (self.is_sd_2 or self.is_sd_xl)
        
        print(f"Detected model version: {'SDXL' if self.is_sd_xl else 'SD 2.x' if self.is_sd_2 else 'SD 1.x'}")
        
        # Select appropriate ControlNet models based on detected SD version
        if self.is_sd_xl:
            canny_model_id = "lllyasviel/sd-controlnet-canny"
            depth_model_id = "diffusers/controlnet-depth-sdxl-1.0"
        elif self.is_sd_2:
            # Use official diffusers ControlNet models for SD 2.1
            canny_model_id = "lllyasviel/sd-controlnet-canny"
            depth_model_id = "diffusers/controlnet-depth-sd21"
            
            # Fallback options if primary models fail
            self.fallback_canny_models = [
                "diffusers/controlnet-canny-sd21", 
                "diffusers/sd21-controlnet-canny",  # Alternative naming pattern
                "lllyasviel/sd-controlnet-canny"    # May work with some adaptation
            ]
            
            self.fallback_depth_models = [
                "diffusers/controlnet-depth-sd21",
                "diffusers/sd21-controlnet-depth",  # Alternative naming pattern
                "lllyasviel/sd-controlnet-depth"    # May work with some adaptation
            ]
        else:
            # Default to SD 1.5 models
            canny_model_id = "lllyasviel/sd-controlnet-canny"
            depth_model_id = "lllyasviel/sd-controlnet-depth"
            
        print(f"Using ControlNet models: \n- Canny: {canny_model_id}\n- Depth: {depth_model_id}")
        
        try:
            # Import CV2 for edge detection
            import cv2
            self.cv2 = cv2
            
            # Initialize multiple control models for better precision
            if self.device == "mps":
                # Try single control model first for better MPS compatibility
                try:
                    print("Initializing single ControlNet for MPS compatibility...")
                    controlnet = ControlNetModel.from_pretrained(
                        canny_model_id, torch_dtype=self.dtype
                    )
                    
                    # New pipeline on CPU first for MPS
                    self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                        model_id,
                        controlnet=controlnet,
                        safety_checker=None,
                        torch_dtype=self.dtype,
                        variant="fp16" if self.dtype == torch.float16 else None
                    )
                    
                    # Then move to MPS
                    self.pipe.to(self.device)
                    
                    # Store information about control type
                    self.is_multi_controlnet = False
                    self.use_controlnet = True
                    
                except Exception as e:
                    print(f"Single ControlNet initialization failed: {e}. Falling back to regular diffusion.")
                    self.is_multi_controlnet = False
                    self.use_controlnet = False
                    # Keep the original img2img pipeline
                    self.pipe = self.img2img_pipe
            else:
                # For other devices, try multi-control first
                try:
                    # Edge detection control
                    print(f"Loading canny ControlNet from {canny_model_id}")
                    controlnet_canny = ControlNetModel.from_pretrained(
                        canny_model_id, torch_dtype=self.dtype
                    ).to(self.device)
                    
                    # Try multi-ControlNet only if both models load successfully
                    try:
                        # Structure preservation control
                        print(f"Loading depth ControlNet from {depth_model_id}")
                        controlnet_depth = ControlNetModel.from_pretrained(
                            depth_model_id, torch_dtype=self.dtype
                        ).to(self.device)
                        
                        # Combine control models
                        controlnet = MultiControlNetModel([controlnet_canny, controlnet_depth])
                        
                        # Replace the pipeline with ControlNet pipeline
                        self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                            model_id,
                            controlnet=controlnet,
                            safety_checker=None,
                            torch_dtype=self.dtype,
                            variant="fp16" if self.dtype == torch.float16 else None
                        ).to(self.device)
                        
                        # Store information about control type
                        self.is_multi_controlnet = True
                        self.use_controlnet = True
                        
                    except Exception as e:
                        print(f"Multi-ControlNet initialization failed: {e}. Trying single ControlNet.")
                        # Fall back to just canny ControlNet which we already loaded successfully
                        self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                            model_id,
                            controlnet=controlnet_canny,
                            safety_checker=None,
                            torch_dtype=self.dtype,
                            variant="fp16" if self.dtype == torch.float16 else None
                        ).to(self.device)
                        
                        self.is_multi_controlnet = False
                        self.use_controlnet = True
                        
                except Exception as e:
                    print(f"ControlNet initialization failed: {e}. Falling back to regular diffusion.")
                    self.is_multi_controlnet = False
                    self.use_controlnet = False
                    # Keep the original img2img pipeline
                    self.pipe = self.img2img_pipe
            
            # Only continue with controlnet setup if we successfully initialized it
            if self.use_controlnet:
                # Use improved scheduler
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    self.pipe.scheduler.config, use_karras_sigmas=True
                )
                
                # Optimizations by device type
                if "cuda" in self.device:
                    try:
                        self.pipe.enable_xformers_memory_efficient_attention()
                    except Exception as e:
                        print(f"Couldn't enable xformers: {e}")
                        self.pipe.enable_attention_slicing()
                elif self.device == "mps":
                    self.pipe.enable_attention_slicing(slice_size="auto")
                
                print("ControlNet initialized successfully")
        except ImportError as e:
            print(f"ControlNet libraries not available: {e}. Using regular diffusion instead.")
            self.use_controlnet = False
            self.is_multi_controlnet = False
            # Make sure we're using the img2img pipeline
            self.pipe = self.img2img_pipe
        except Exception as e:
            print(f"Failed to initialize ControlNet: {e}. Using regular diffusion instead.")
            self.use_controlnet = False
            self.is_multi_controlnet = False
            # Make sure we're using the img2img pipeline
            self.pipe = self.img2img_pipe
    
    def _create_canny_control_image(self, image):
        """
        Create a Canny edge detection image for ControlNet input using OpenCV.
        Replaces controlnet_aux dependency with direct OpenCV usage.
        """
        # Convert PIL image to numpy array
        img_array = np.array(image)
        
        # Convert to grayscale
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            gray = self.cv2.cvtColor(img_array, self.cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        # Apply Canny edge detection
        edges = self.cv2.Canny(gray, 100, 200)
        
        # Convert back to RGB (ControlNet expects 3-channel images)
        edges_rgb = self.cv2.cvtColor(edges, self.cv2.COLOR_GRAY2RGB)
        
        # Convert to PIL
        return Image.fromarray(edges_rgb)
    
    def _create_depth_control_image(self, image):
        """
        Create a simple depth map for ControlNet input using OpenCV.
        Simplistic version replacing MidasDetector from controlnet_aux.
        """
        try:
            # Convert PIL image to numpy array
            img_array = np.array(image)
            
            # Convert to grayscale if needed
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                gray = self.cv2.cvtColor(img_array, self.cv2.COLOR_RGB2GRAY)
            else:
                gray = img_array
                
            # Simple gradient-based depth approximation
            # (this is a very simplistic approach - real depth estimation would use DNN models)
            sobelx = self.cv2.Sobel(gray, self.cv2.CV_64F, 1, 0, ksize=3)
            sobely = self.cv2.Sobel(gray, self.cv2.CV_64F, 0, 1, ksize=3)
            
            # Approximate depth as gradient magnitude
            magnitude = np.sqrt(sobelx**2 + sobely**2)
            
            # Normalize and invert (closer objects are brighter in depth maps)
            depth = 255 - np.uint8(255 * magnitude / np.max(magnitude))
            
            # Convert to RGB (ControlNet expects 3-channel images)
            depth_rgb = self.cv2.cvtColor(depth, self.cv2.COLOR_GRAY2RGB)
            
            # Convert to PIL
            return Image.fromarray(depth_rgb)
            
        except Exception as e:
            print(f"Depth estimation failed: {e}, using edge detection instead")
            return self._create_canny_control_image(image)
    
    def generate_augmentation(self, 
                             image, 
                             augmentation_type, 
                             strength=0.6,
                             guidance_scale=7.5, 
                             num_inference_steps=50,
                             seed=None):
        """
        Generate augmentation using ControlNet for better spatial alignment.
        """
        # If ControlNet initialization failed, use parent class's pipeline
        if not self.use_controlnet or not hasattr(self, 'cv2'):
            print("Using regular img2img diffusion (ControlNet not available)")
            # Make sure we're using the img2img pipeline
            self.pipe = self.img2img_pipe
            return super().generate_augmentation(
                image, augmentation_type, strength, guidance_scale, num_inference_steps, seed
            )
        
        # Resize image if needed
        width, height = image.size
        if width != height:
            # Determine target size
            target_size = min(512, max(width, height))
            # Resize maintaining aspect ratio
            image = image.resize((target_size, target_size), Image.LANCZOS)
        
        # Set random seed if provided
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device if self.device != "mps" else "cpu")
            generator.manual_seed(seed)
        
        # Determine terrain type for better prompting
        terrain_type = self._get_terrain_type(image)
        
        # Enhance prompts for better structure preservation
        enhanced_prompts = {
            "snow": "Satellite image of {}, with snow covering, preserve all structures and roads, maintain exact geographic layout",
            "rain": "Satellite image of {}, during rainfall, wet surfaces, preserve all structures and roads, maintain exact geographic layout",
            "desert": "Satellite image of {}, with desert-like conditions, preserve all structures and roads, maintain exact geographic layout",
            "autumn": "Satellite image of {}, autumn colors, preserve all structures and roads, maintain exact geographic layout",
            "spring": "Satellite image of {}, spring vegetation, preserve all structures and roads, maintain exact geographic layout",
            "summer": "Satellite image of {}, summer vegetation, preserve all structures and roads, maintain exact geographic layout",
            "winter": "Satellite image of {}, winter conditions, preserve all structures and roads, maintain exact geographic layout",
            "night": "Satellite image of {}, night time lighting, preserve all structures and roads, maintain exact geographic layout",
            "flood": "Satellite image of {}, with flooding, preserve all structures and roads, maintain exact geographic layout",
            "fire": "Satellite image of {}, with wildfire damage, preserve all structures and roads, maintain exact geographic layout"
        }
        
        # Use enhanced prompts if available
        if augmentation_type in enhanced_prompts:
            prompt = enhanced_prompts[augmentation_type].format(terrain_type)
        elif augmentation_type in self.condition_templates:
            prompt = self.condition_templates[augmentation_type].format(terrain_type)
        else:
            raise ValueError(f"Unknown augmentation type: {augmentation_type}")
        
        # Enhanced negative prompt for better precision
        enhanced_negative_prompt = "blurry, bad quality, distorted, unrealistic colors, text, watermark, changed layout, warped structures, distorted geography"
        
        # Generate control images using OpenCV instead of controlnet_aux
        try:
            # Create Canny edge control image
            control_image1 = self._create_canny_control_image(image)
            
            # Create depth control image if needed
            control_image2 = self._create_depth_control_image(image) if self.is_multi_controlnet else None
                
            # Adjust steps for MPS
            actual_steps = num_inference_steps if self.device != "mps" else min(num_inference_steps, 40)
            
            # Different handling based on multi vs single controlnet
            if self.is_multi_controlnet:
                # For MultiControlNet
                try:
                    print("Using MultiControlNet approach")
                    # Use a list of control images
                    control_images = [control_image1, control_image2]
                    controlnet_conditioning_scale = [0.8, 0.7]  # Edge gets higher weight
                    
                    with torch.inference_mode():
                        output = self.pipe(
                            prompt=prompt,
                            image=image,  # Original image as input
                            control_image=control_images,  # List of control images
                            controlnet_conditioning_scale=controlnet_conditioning_scale,
                            strength=strength,
                            guidance_scale=guidance_scale,
                            num_inference_steps=actual_steps,
                            negative_prompt=enhanced_negative_prompt,
                            generator=generator
                        )
                    
                    # Return the generated image
                    return output.images[0]
                    
                except Exception as e:
                    print(f"MultiControlNet approach failed: {e}")
                    # Try single ControlNet as fallback
                    print("Falling back to single ControlNet approach")
                    try:
                        # Set flag to use single ControlNet next time
                        self.is_multi_controlnet = False
                        
                        with torch.inference_mode():
                            output = self.pipe(
                                prompt=prompt,
                                image=image,
                                control_image=control_image1,
                                strength=strength,
                                guidance_scale=guidance_scale,
                                num_inference_steps=actual_steps,
                                negative_prompt=enhanced_negative_prompt,
                                generator=generator
                            )
                        return output.images[0]
                    except Exception as inner_e:
                        print(f"Single ControlNet fallback also failed: {inner_e}")
                        return self._fallback_to_img2img(
                            image, augmentation_type, strength, guidance_scale, num_inference_steps, seed
                        )
            else:
                # For single ControlNet
                try:
                    print("Using single ControlNet approach")
                    with torch.inference_mode():
                        output = self.pipe(
                            prompt=prompt,
                            image=image,  # Original image as input
                            control_image=control_image1,  # Canny edge map 
                            strength=strength,
                            guidance_scale=guidance_scale,
                            num_inference_steps=actual_steps,
                            negative_prompt=enhanced_negative_prompt,
                            generator=generator
                        )
                    
                    return output.images[0]
                    
                except Exception as e:
                    print(f"Single ControlNet approach failed: {e}")
                    # Fall back to standard img2img diffusion
                    return self._fallback_to_img2img(
                        image, augmentation_type, strength, guidance_scale, num_inference_steps, seed
                    )
                
        except Exception as e:
            print(f"Control image preparation failed: {e}")
            # Fall back to standard img2img diffusion
            return self._fallback_to_img2img(
                image, augmentation_type, strength, guidance_scale, num_inference_steps, seed
            )
    
    def _fallback_to_img2img(self, 
                            image, 
                            augmentation_type, 
                            strength, 
                            guidance_scale, 
                            num_inference_steps, 
                            seed):
        """
        Fallback to the standard img2img pipeline when ControlNet fails.
        This ensures we use the correct pipeline type.
        """
        print("Falling back to standard img2img pipeline")
        # Temporarily switch to img2img pipeline
        current_pipe = self.pipe
        self.pipe = self.img2img_pipe
        
        # Call the parent implementation
        result = DiffusionAugmenter.generate_augmentation(
            self,  # Use self instead of super() to call the method on this instance
            image, 
            augmentation_type, 
            strength, 
            guidance_scale, 
            num_inference_steps,
            seed
        )
        
        # Restore the original pipeline
        self.pipe = current_pipe
        
        return result
    
    def _align_images(self, original, augmented):
        """
        Align augmented image with the original using image registration.
        
        Args:
            original (PIL.Image): Original image
            augmented (PIL.Image): Augmented image
            
        Returns:
            PIL.Image: Aligned image
        """
        # Convert to numpy arrays
        orig_np = np.array(original)
        aug_np = np.array(augmented)
        
        try:
            # Try to use skimage for feature-based alignment if available
            from skimage.feature import ORB, match_descriptors
            from skimage.transform import ProjectiveTransform, warp
            from skimage.measure import ransac
            
            # Extract features
            detector = ORB(n_keypoints=200)
            detector.detect_and_extract(orig_np.mean(axis=2).astype(np.float64))
            keypoints1 = detector.keypoints
            descriptors1 = detector.descriptors
            
            detector.detect_and_extract(aug_np.mean(axis=2).astype(np.float64))
            keypoints2 = detector.keypoints
            descriptors2 = detector.descriptors
            
            # Match features
            matches = match_descriptors(descriptors1, descriptors2, cross_check=True)
            
            # Find transformation matrix using RANSAC
            src = keypoints2[matches[:, 1]]
            dst = keypoints1[matches[:, 0]]
            
            # Ensure we have enough matches
            if len(matches) > 10:
                model, inliers = ransac((src, dst), ProjectiveTransform, min_samples=4,
                                        residual_threshold=2, max_trials=100)
                
                # Warp the augmented image
                if model and inliers is not None and np.sum(inliers) >= 10:
                    warped = warp(aug_np/255.0, model.inverse, output_shape=orig_np.shape[:2])
                    warped = (warped * 255).astype(np.uint8)
                    
                    # Apply feature-preserving blend for important structures
                    blended = self._feature_preserving_blend(orig_np, warped)
                    return Image.fromarray(blended)
        
        except Exception as e:
            print(f"Advanced alignment failed: {e}, using simple blend")
        
        # If alignment fails or skimage is not available, fall back to simple blend
        blended = self._simple_blend(orig_np, aug_np)
        return Image.fromarray(blended)
    
    def _feature_preserving_blend(self, original, augmented, alpha=0.7):
        """
        Blend images while preserving important features from the original.
        
        Args:
            original (numpy.ndarray): Original image array
            augmented (numpy.ndarray): Augmented image array
            alpha (float): Blending factor (higher preserves more of augmented)
            
        Returns:
            numpy.ndarray: Blended image
        """
        try:
            # Try to use opencv for edge detection if available
            import cv2
            
            # Convert to grayscale for edge detection
            gray_orig = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            
            # Detect edges (important features)
            edges = cv2.Canny(gray_orig, 50, 150)
            
            # Dilate edges to create feature masks
            kernel = np.ones((3,3), np.uint8)
            feature_mask = cv2.dilate(edges, kernel, iterations=2).astype(float) / 255.0
            
            # Expand dimensions for broadcasting
            feature_mask = np.expand_dims(feature_mask, axis=2)
            
            # Feature-aware blending:
            # - Near edges (features): use more of the original (preserve structures)
            # - In uniform areas: use more of the augmented (allow texture changes)
            blend_factor = np.ones_like(feature_mask) * alpha
            blend_factor = np.clip(blend_factor - feature_mask * 0.5, 0.3, alpha)
            
            # Blend images
            blended = original * (1 - blend_factor) + augmented * blend_factor
            return blended.astype(np.uint8)
            
        except Exception as e:
            print(f"Feature preserving blend failed: {e}, using simple blend")
            return self._simple_blend(original, augmented, alpha)
    
    def _simple_blend(self, original, augmented, alpha=0.7):
        """Simple alpha blending as fallback."""
        return (original * (1 - alpha) + augmented * alpha).astype(np.uint8)


class PrecisionAugmenter:
    """
    A class focused on high-precision satellite image augmentation that
    preserves geographic features and spatial relationships.
    """
    
    def __init__(self, original_augmenter):
        """
        Initialize with an existing augmenter to wrap with precision enhancements.
        
        Args:
            original_augmenter: An existing DiffusionAugmenter or ControlNetAugmenter
        """
        self.augmenter = original_augmenter
        self.device = original_augmenter.device
        
        # Try to import CV libraries
        try:
            import cv2
            self.cv2 = cv2
            self.has_cv2 = True
        except ImportError:
            print("OpenCV not available, some precision features will be limited")
            self.has_cv2 = False
    
    def generate_augmentation(self, image, augmentation_type, **kwargs):
        """
        Generate a high-precision augmentation with geographic consistency.
        
        Args:
            image: Input satellite image
            augmentation_type: Type of augmentation
            **kwargs: Additional arguments for the base augmenter
        """
        # Set conservative defaults for precision
        default_args = {
            'strength': 0.45,  # Lower strength preserves more original content
            'guidance_scale': 8.5,  # Higher guidance for better prompt adherence
            'num_inference_steps': 50
        }
        
        # Update with user args but keep defaults if not specified
        for k, v in default_args.items():
            if k not in kwargs:
                kwargs[k] = v
        
        # Generate base augmentation
        augmented = self.augmenter.generate_augmentation(
            image, augmentation_type, **kwargs
        )
        
        # Apply precision post-processing
        return self._apply_precision_corrections(image, augmented, augmentation_type)
    
    def _apply_precision_corrections(self, original, augmented, augmentation_type):
        """
        Apply corrections to ensure geographic precision.
        
        Args:
            original: Original image
            augmented: Augmented image
            augmentation_type: Type of augmentation
        """
        # Convert to numpy arrays
        orig_np = np.array(original)
        aug_np = np.array(augmented)
        
        # Different blending strategies based on augmentation type
        if augmentation_type in ['snow', 'rain', 'flood']:
            # For additive effects, preserve structure more strongly
            precision_factor = 0.5
        elif augmentation_type in ['night']:
            # For lighting changes, allow more modification
            precision_factor = 0.7
        else:
            # Default precision factor
            precision_factor = 0.6
        
        # Apply structure-preserving corrections
        if self.has_cv2:
            return self._cv_based_correction(orig_np, aug_np, precision_factor)
        else:
            # Simple correction for when OpenCV is not available
            return self._simple_correction(orig_np, aug_np, precision_factor)
    
    def _cv_based_correction(self, original, augmented, precision_factor):
        """Advanced corrections using OpenCV."""
        # Convert to grayscale for feature extraction
        gray_orig = self.cv2.cvtColor(original, self.cv2.COLOR_RGB2GRAY)
        gray_aug = self.cv2.cvtColor(augmented, self.cv2.COLOR_RGB2GRAY)
        
        # Extract features
        orb = self.cv2.ORB_create(nfeatures=500)
        kp1, des1 = orb.detectAndCompute(gray_orig, None)
        kp2, des2 = orb.detectAndCompute(gray_aug, None)
        
        if des1 is not None and des2 is not None and len(kp1) > 10 and len(kp2) > 10:
            # Match features
            bf = self.cv2.BFMatcher(self.cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            
            # Sort matches by distance
            matches = sorted(matches, key=lambda x: x.distance)
            
            # Get matched keypoints
            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches[:30]]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches[:30]]).reshape(-1, 1, 2)
            
            # Find homography
            H, mask = self.cv2.findHomography(dst_pts, src_pts, self.cv2.RANSAC, 5.0)
            
            if H is not None:
                # Warp augmented to align with original
                h, w = original.shape[:2]
                aligned = self.cv2.warpPerspective(augmented, H, (w, h))
                
                # Create importance mask for structures
                structure_mask = self._create_structure_mask(original)
                
                # Blend with varying alpha based on structure importance
                alpha = np.ones((h, w)) * precision_factor
                alpha = np.minimum(alpha, 1 - structure_mask * 0.8)  # Preserve structures
                alpha = np.expand_dims(alpha, axis=2)
                
                blended = original * (1 - alpha) + aligned * alpha
                return Image.fromarray(blended.astype(np.uint8))
        
        # Fall back to simple correction if feature matching fails
        return self._simple_correction(original, augmented, precision_factor)
    
    def _create_structure_mask(self, image):
        """Create a mask highlighting important structures."""
        gray = self.cv2.cvtColor(image, self.cv2.COLOR_RGB2GRAY)
        
        # Edge detection
        edges = self.cv2.Canny(gray, 50, 150)
        
        # Dilate edges
        kernel = np.ones((3,3), np.uint8)
        dilated = self.cv2.dilate(edges, kernel, iterations=2)
        
        # Add intensity-based structures (buildings often have distinct brightness)
        _, bright = self.cv2.threshold(gray, 180, 255, self.cv2.THRESH_BINARY)
        _, dark = self.cv2.threshold(gray, 50, 255, self.cv2.THRESH_BINARY_INV)
        
        # Combine edge and intensity information
        combined = np.clip(dilated + bright + dark, 0, 255)
        
        # Smooth the mask
        mask = self.cv2.GaussianBlur(combined, (5, 5), 0) / 255.0
        
        return mask
    
    def _simple_correction(self, original, augmented, precision_factor):
        """Simple correction method as fallback."""
        # Calculate a basic edge map using Sobel
        gray = np.dot(original[...,:3], [0.2989, 0.5870, 0.1140])
        
        # Approximate edge detection
        sobel_h = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        sobel_v = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        
        # Apply convolution for edge detection
        from scipy.signal import convolve2d
        edges_h = convolve2d(gray, sobel_h, mode='same', boundary='symm')
        edges_v = convolve2d(gray, sobel_v, mode='same', boundary='symm')
        
        # Calculate edge magnitude
        edge_mag = np.sqrt(edges_h**2 + edges_v**2)
        
        # Normalize edge magnitude
        edge_mask = edge_mag / np.max(edge_mag)
        
        # Create blending mask
        blend_mask = np.clip(1 - edge_mask, 0.3, precision_factor)
        blend_mask = np.expand_dims(blend_mask, axis=2)
        
        # Blend images
        blended = original * (1 - blend_mask) + augmented * blend_mask
        return Image.fromarray(blended.astype(np.uint8))
    
    def augment_dataset(self, 
                        dataset, 
                        output_dir, 
                        augmentation_types=None, 
                        strength=0.75,
                        guidance_scale=7.5,
                        num_inference_steps=50,
                        batch_size=1,
                        num_workers=4,
                        save_metadata=True,
                        seed=None):
        """
        Augment an entire dataset and save the results.
        
        Args:
            dataset (SatelliteDataset): Dataset to augment
            output_dir (str): Directory to save augmented images
            augmentation_types (list): List of augmentation types
            strength (float): Strength of the augmentation
            guidance_scale (float): Guidance scale for diffusion
            num_inference_steps (int): Number of diffusion steps
            batch_size (int): Batch size for data loading
            num_workers (int): Number of workers for data loading
            save_metadata (bool): Whether to save metadata
            seed (int): Random seed for reproducibility
        """
        # Set default strength to lower value for better precision
        if not augmentation_types:
            augmentation_types = list(self.augmenter.condition_templates.keys())
        
        # Default to lower strength for precision if not explicitly overridden
        if strength == 0.75:  # If using the default from parent
            strength = 0.45   # Use precision-optimized default
            
        return self.augmenter.augment_dataset(
            dataset,
            output_dir,
            augmentation_types,
            strength,
            guidance_scale,
            num_inference_steps,
            batch_size,
            num_workers,
            save_metadata,
            seed
        )

# Update the main function to use the new precision augmenter
def main():
    parser = argparse.ArgumentParser(description="Satellite Image Augmentation with Diffusion Models")
    
    # Data paths
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing satellite images")
    parser.add_argument("--geojson_path", type=str, default=None, help="Path to GeoJSON file (optional)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save augmented images")
    
    # Model settings
    parser.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-2-1-base", 
                        help="Hugging Face model ID")
    parser.add_argument("--use_controlnet", action="store_true", help="Use ControlNet for better spatial alignment")
    parser.add_argument("--high_precision", action="store_true", help="Enable high precision mode")
    
    # Augmentation settings
    parser.add_argument("--augmentation_types", type=str, nargs="+", 
                        default=["snow", "rain", "desert", "autumn", "flood"],
                        help="Types of augmentation to generate")
    parser.add_argument("--strength", type=float, default=0.6, help="Strength of augmentation (0-1)")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Guidance scale for diffusion")
    parser.add_argument("--num_steps", type=int, default=50, help="Number of diffusion steps")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    
    # Execution settings
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for data loading")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for data loading")
    parser.add_argument("--device", type=str, default=None, 
                        help="Device to use (cuda, cuda:0, cpu, mps)")
    parser.add_argument("--save_metadata", action="store_true", help="Save metadata with augmented images")
    
    args = parser.parse_args()
    
    # Create dataset
    dataset = SatelliteDataset(args.image_dir, args.geojson_path)
    
    # Create base augmenter
    if args.use_controlnet:
        base_augmenter = ControlNetAugmenter(args.model_id, args.device)
    else:
        base_augmenter = DiffusionAugmenter(args.model_id, args.device)
    
    # Wrap with precision augmenter if requested
    if args.high_precision:
        augmenter = PrecisionAugmenter(base_augmenter)
        print("Using high precision augmentation mode")
    else:
        augmenter = base_augmenter
    
    # Process dataset
    augmenter.augment_dataset(
        dataset,
        args.output_dir,
        args.augmentation_types,
        args.strength,
        args.guidance_scale,
        args.num_steps,
        args.batch_size,
        args.num_workers,
        args.save_metadata,
        args.seed
    )

if __name__ == "__main__":
    main()