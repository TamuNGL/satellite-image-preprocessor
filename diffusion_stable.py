import os
import json
import torch
import numpy as np
import cv2
from PIL import Image, ImageFilter
from diffusers import StableDiffusionPipeline, StableDiffusionControlNetImg2ImgPipeline, ControlNetModel
from transformers import pipeline
import random

# Set a fixed seed for reproducibility (optional)
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# Set device to MPS (for macOS), CUDA or CPU fallback
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

# For transformers pipeline, set device index (CUDA/MPS: 0, CPU: -1)
depth_device = 0 if device in ["cuda", "mps"] else -1

# Load the advanced Canny ControlNet model (SD2.1–compatible)
controlnet_canny = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", 
    torch_dtype=torch.float16 if device != "cpu" else torch.float32  # use float32 for CPU
)

# Load the advanced Depth ControlNet model (SD2.1–compatible)
controlnet_depth = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-depth",
    torch_dtype=torch.float16 if device != "cpu" else torch.float32
)

# Load the base Stable Diffusion model (v2.1)
base_model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
base_pipe = StableDiffusionPipeline.from_pretrained(
    base_model_id, 
    torch_dtype=torch.float16 if device != "cpu" else torch.float32
)

# Create a ControlNet pipeline with multiple control models
pipe = StableDiffusionControlNetImg2ImgPipeline(
    vae=base_pipe.vae,
    text_encoder=base_pipe.text_encoder,
    tokenizer=base_pipe.tokenizer,
    unet=base_pipe.unet,
    scheduler=base_pipe.scheduler,
    safety_checker=base_pipe.safety_checker if hasattr(base_pipe, "safety_checker") else None,
    feature_extractor=base_pipe.feature_extractor if hasattr(base_pipe, "feature_extractor") else None,
    controlnet=[controlnet_canny, controlnet_depth]  # Using both Canny and Depth ControlNets
)

pipe.to(device)

# Enable memory efficient attention if available (especially for CUDA)
if device == "cuda" and hasattr(pipe, "enable_xformers_memory_efficient_attention"):
    pipe.enable_xformers_memory_efficient_attention()

# Initialize depth estimator with proper device setting
depth_estimator = pipeline("depth-estimation", model="Intel/dpt-hybrid-midas", device=depth_device)

# Augmentation prompts for improved quality
prompt = "Satellite image covered in snow, photo-realistic, detailed terrain"
negative_prompt = "low quality, blurry, distorted, noisy"

# Paths to your image dataset and GeoJSON metadata
images_dir = "images"  # e.g., images in .tif or .png format
geojson_path = "data/geojson_files/xView_train_sample_cropped.geojson"
output_dir = "augmented_images"
os.makedirs(output_dir, exist_ok=True)

# Load GeoJSON data
with open(geojson_path, "r") as f:
    geojson_data = json.load(f)

# Create a lookup dictionary for GeoJSON features keyed by image_id or filename
geojson_lookup = {}
for feature in geojson_data.get("features", []):
    image_id = feature["properties"].get("image_id")
    if image_id:
        geojson_lookup[image_id] = feature

def generate_control_image(pil_image, low_threshold=None, high_threshold=None):
    """
    Generate a control image using Canny edge detection.
    Applies a Gaussian blur to reduce noise, then uses dynamic thresholds if not provided.
    """
    image_np = np.array(pil_image)
    # Convert to grayscale
    image_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    
    # Apply Gaussian blur for noise reduction
    image_blurred = cv2.GaussianBlur(image_gray, (5, 5), 0)
    
    # Determine dynamic thresholds if not provided
    if low_threshold is None or high_threshold is None:
        median_val = np.median(image_blurred)
        low_threshold = int(max(0, 0.66 * median_val))
        high_threshold = int(min(255, 1.33 * median_val))
    
    edges = cv2.Canny(image_blurred, threshold1=low_threshold, threshold2=high_threshold)
    # Convert edges to a 3-channel PIL image
    control_image = Image.fromarray(edges).convert("RGB")
    return control_image

def generate_depth_map(pil_image):
    """
    Generate a depth map using the depth estimator.
    Uses percentile-based normalization to reduce outlier effects.
    """
    depth_result = depth_estimator(pil_image)
    depth_map = depth_result["depth"]
    
    # Convert to numpy array and use percentiles for normalization
    depth_map = np.array(depth_map)
    lower, upper = np.percentile(depth_map, 5), np.percentile(depth_map, 95)
    depth_map = np.clip(depth_map, lower, upper)
    depth_map = (depth_map - lower) / (upper - lower + 1e-8)
    depth_map = (depth_map * 255).astype(np.uint8)
    
    # Convert normalized depth map to a 3-channel image
    depth_map_rgb = Image.fromarray(depth_map).convert("RGB")
    return depth_map_rgb

# Iterate over images in the dataset and apply augmentation
for filename in os.listdir(images_dir):
    if filename.lower().endswith((".png", ".jpg", ".tif", ".jpeg")):
        image_path = os.path.join(images_dir, filename)
        try:
            original_image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            continue

        # Resize image if necessary (e.g., to 512x512)
        target_size = (512, 512)
        original_image = original_image.resize(target_size)
        
        # Generate control images: one using Canny edge detection and one for depth
        canny_control = generate_control_image(original_image)
        depth_control = generate_depth_map(original_image)
        
        # (Optional) Save control images for debugging
        # canny_control.save(os.path.join(output_dir, f"canny_{filename}"))
        # depth_control.save(os.path.join(output_dir, f"depth_{filename}"))

        try:
            # Generate augmented image using the ControlNet pipeline
            augmented = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=original_image,
                control_image=[canny_control, depth_control],  # Corresponds to the two ControlNet models
                strength=0.5,             # Reduced strength to better preserve original details
                guidance_scale=7.5,       # Guidance scale to enforce prompt adherence
                num_inference_steps=100,  # Increased steps for improved quality
                controlnet_conditioning_scale=[0.6, 0.8]  # Fine-tuned control strengths for each model
            ).images[0]
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue

        # Save augmented image
        output_path = os.path.join(output_dir, f"aug_{filename}")
        augmented.save(output_path)
        print(f"Saved augmented image to {output_path}")

        # (Optional) Update GeoJSON metadata for the image
        feature_key = filename  # Adjust key extraction if necessary
        if feature_key in geojson_lookup:
            geojson_lookup[feature_key]["properties"]["augmentation"] = "snow"
            geojson_lookup[feature_key]["properties"]["augmented_path"] = output_path

# Save updated GeoJSON metadata with augmentation info
updated_geojson_path = os.path.join(output_dir, "updated_metadata.geojson")
with open(updated_geojson_path, "w") as f:
    json.dump(geojson_data, f, indent=2)
print(f"Saved updated GeoJSON metadata to {updated_geojson_path}")