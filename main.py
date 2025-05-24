# main.py

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Query, Body, Form, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os
from preprocessor import SatelliteImagePreprocessor, category_mapping
from image_transformations import RandomAffineFunctional, RandomResizedCropFunctional
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import uvicorn
import logging
from torchvision import transforms
import asyncio
import aiofiles
from PIL import Image
import json
import zipfile
import uuid
import yaml
from datetime import datetime
import re
from starlette.middleware.base import BaseHTTPMiddleware
import time

DATA_DIR = "data"
GEOJSON_DIR = os.path.join(DATA_DIR, "geojson_files")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
CROPPED_IMAGE_DIR = os.path.join(DATA_DIR, "preprocessed_images")
TRANSFORMED_IMAGE_DIR = os.path.join(DATA_DIR, "preprocessed_images")
STATIC_SAVE_DIR = os.path.join(DATA_DIR, "static/save")
AUGMENTED_IMAGES_DIR = os.path.join(DATA_DIR, "augmented_images")
TEMP_DIR = os.path.join(DATA_DIR, "temp_previews")  # New dedicated directory for temporary files

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Function to clean up old temporary files that are older than the specified max_age in seconds
def cleanup_temp_files(directory: str, max_age: int = 3600):  # Default is 1 hour
    """
    Clean up temporary files in the given directory that are older than max_age seconds.
    """
    now = time.time()
    count = 0
    try:
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if os.path.isfile(file_path):
                file_age = now - os.path.getmtime(file_path)
                if file_age > max_age:
                    os.remove(file_path)
                    count += 1
        logger.debug(f"Cleaned up {count} old temporary files from {directory}")
    except Exception as e:
        logger.error(f"Error cleaning up temporary files: {e}")

app = FastAPI(
    title="Satellite Image Preprocessor API",
    description="API for uploading and preprocessing satellite images.",
    version="1.0.0"
)

# Add a custom middleware class for CORS headers on static files
class CORSMiddlewareForStaticFiles(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        # Check if the request is for a static file (you can adjust this logic as needed)
        if "/static/" in request.url.path:
            response.headers["Access-Control-Allow-Origin"] = "*"  # Or restrict to specific origins
            response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "*"
        return response

# Configure CORS to allow requests from your frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add our custom middleware for static files
app.add_middleware(CORSMiddlewareForStaticFiles)

directories = [
    GEOJSON_DIR,
    IMAGE_DIR,
    CROPPED_IMAGE_DIR,
    TRANSFORMED_IMAGE_DIR,
    STATIC_SAVE_DIR,
    AUGMENTED_IMAGES_DIR,
    TEMP_DIR,  # Add TEMP_DIR to the directories to ensure it exists
    os.path.join(IMAGE_DIR, "thumbnails"),  # Add thumbnails directory for images
    os.path.join(TRANSFORMED_IMAGE_DIR, "thumbnails"),  # Add thumbnails directory for preprocessed images
]
for directory in directories:
    os.makedirs(directory, exist_ok=True)
    logger.info(f"Ensured directory exists: {directory}")

# Mount static directories
app.mount("/static/images", StaticFiles(directory=IMAGE_DIR), name="images")
app.mount("/static/images/thumbnails", StaticFiles(directory=os.path.join(IMAGE_DIR, "thumbnails")), name="thumbnails")
app.mount("/static/preprocessed-images/thumbnails", StaticFiles(directory=os.path.join(TRANSFORMED_IMAGE_DIR, "thumbnails")), name="thumbnails")
app.mount("/static/save", StaticFiles(directory="data/preprocessed_images"), name="save")
app.mount("/static/geojson", StaticFiles(directory=GEOJSON_DIR), name="geojson")
app.mount("/static/preprocessed-images", StaticFiles(directory=TRANSFORMED_IMAGE_DIR), name="preprocessed-images")
app.mount("/static/augmented-images", StaticFiles(directory=AUGMENTED_IMAGES_DIR), name="augmented-images")

# Lock for thread-safe preprocessor updates
# preprocessor_lock = threading.Lock()
preprocessor_lock = asyncio.Lock()

# In-memory status tracking for preprocessing
processing_status = {
    "status": "Idle",
    "progress": "0%"
}

# State for diffusion process
diffusion_status = {
    "status": "Idle",
    "progress": 0,
    "message": "No diffusion process running",
    "force": False
}
diffusion_log_messages = set()  # Track unique log messages
diffusion_log_history = []      # Log history for UI display
MAX_LOG_HISTORY = 1000          # Maximum number of log messages to keep

# Add the stop_requested flag after the diffusion_status definition
diffusion_status = {"status": "Idle", "progress": 0, "message": "Idle", "force": False}
diffusion_stop_requested = False  # Track if stop was requested

# Pydantic models for request bodies
class TransformationConfig(BaseModel):
    enabled: bool = Field(False, description="Whether the transformation is enabled")
    probability: float = Field(0.5, ge=0.0, le=1.0, description="Probability of applying the transformation")
    parameters: Optional[Dict[str, Any]] = Field(None, description="Additional parameters for the transformation")
    
    model_config = {"protected_namespaces": ()}


class Configuration(BaseModel):
    batch_size: int = Field(32, ge=1, example=32)
    enable_cropping: bool = Field(False, example=True)
    crop_size: int = Field(256, ge=1, example=256)
    enable_resize: bool = Field(False, example=True)
    resize_image_size: int = Field(256, ge=1, example=256)
    use_normalization: bool = Field(False, example=True)
    use_category_mapping: bool = Field(False, example=False, description="Whether to use category mapping to convert type_id to class_name")
    # Transformation configurations
    random_horizontal_flip: TransformationConfig = Field(default_factory=TransformationConfig)
    random_vertical_flip: TransformationConfig = Field(default_factory=TransformationConfig)
    color_jitter: TransformationConfig = Field(default_factory=TransformationConfig)
    random_rotation: TransformationConfig = Field(default_factory=TransformationConfig)
    random_resized_crop: TransformationConfig = Field(default_factory=TransformationConfig)
    random_affine: TransformationConfig = Field(default_factory=TransformationConfig)
    random_grayscale: TransformationConfig = Field(default_factory=TransformationConfig)
    gaussian_blur: TransformationConfig = Field(default_factory=TransformationConfig)
    geojson_filename: Optional[str] = Field(None, description="Name of the GeoJSON file to use")
    
    model_config = {"protected_namespaces": ()}

# Diffusion models
class ControlNetParameter(BaseModel):
    low_threshold: Optional[int] = None
    high_threshold: Optional[int] = None
    blur_size: Optional[List[int]] = None
    lower_percentile: Optional[int] = None
    upper_percentile: Optional[int] = None
    
    model_config = {"protected_namespaces": ()}

class ControlNet(BaseModel):
    type: str
    model_path: Optional[str] = None
    flux_model_path: Optional[str] = None
    adapter_name: Optional[str] = None
    adapter_weight: Optional[float] = None
    parameters: Optional[Dict[str, Any]] = None
    enabled: bool = True
    
    model_config = {"protected_namespaces": ()}

class AugmentationStyle(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = None
    controlnet_conditioning_scale: List[float] = [0.6, 0.8]
    enabled: bool = True
    
    model_config = {"protected_namespaces": ()}

class DiffusionConfig(BaseModel):
    seed: int = 42
    base_model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    model_type: str = "stable-diffusion"  # Can be 'stable-diffusion' or 'flux'
    target_size: List[int] = [512, 512]
    strength: float = 0.5
    guidance_scale: float = 10.0
    num_inference_steps: int = 100
    batch_size: int = 1
    max_sequence_length: Optional[int] = 256  # For FLUX models
    save_control_images: bool = False
    geojson_filename: Optional[str] = None
    selected_images: List[str] = []  # Add selected images field with empty list default
    multi_gpu: bool = True  # Enable multi-GPU support by default
    controlnets: List[ControlNet] = []
    augmentation_styles: Dict[str, AugmentationStyle] = {}
    
    model_config = {"protected_namespaces": ()}

# Initialize the preprocessor with default settings
preprocessor = SatelliteImagePreprocessor(
    geojson_path=None, 
    image_dir=IMAGE_DIR,
    category_mapping=category_mapping,
    transformations=None,
    crop_size=(256, 256),
    enable_cropping=False,
    crop_image_dir=CROPPED_IMAGE_DIR,
    save_dir=TRANSFORMED_IMAGE_DIR,
    batch_size=32,
    mean=None,
    std=None,
    use_normalization=False,
    use_category_mapping=False  # Default to not using category mapping
)


@app.get("/uploaded-images/", summary="Get list of uploaded images")
async def get_uploaded_images(
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None
):
    """
    Return a paginated list of uploaded images with additional image information.
    """
    try:
        image_dir = preprocessor.image_dir
        all_image_files = os.listdir(image_dir)
        # Filter out non-image files
        image_files = [f for f in all_image_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]
        if search:
            image_files = [f for f in image_files if search.lower() in f.lower()]
        # Implement pagination
        total_images = len(image_files)
        start = (page - 1) * page_size
        end = start + page_size
        paginated_images = image_files[start:end]
        images = []
        for filename in paginated_images:
            file_path = os.path.join(image_dir, filename)
            file_size = os.path.getsize(file_path)
            file_modified_time = os.path.getmtime(file_path)
            image_url = f"http://localhost:8000/static/images/{filename}"
            # Use jpg extension for thumbnails
            thumbnail_filename = f"{os.path.splitext(filename)[0]}.jpg"
            thumbnail_url = f"http://localhost:8000/static/images/thumbnails/{thumbnail_filename}"
            images.append({
                "filename": filename,
                "image_url": image_url,
                "thumbnail_url": thumbnail_url,
                "file_size": file_size,
                "file_modified_time": file_modified_time
            })
        return {
            "images": images,
            "total": total_images,
            "page": page,
            "page_size": page_size
        }
    except Exception as e:
        logger.error(f"Error retrieving uploaded images: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    

@app.delete("/delete-image/{image_name}", summary="Delete an uploaded image")
async def delete_image(image_name: str):
    """
    Delete an uploaded image by name.
    """
    try:
        image_path = os.path.join(IMAGE_DIR, image_name)
        preprocessed_image_path = os.path.join(TRANSFORMED_IMAGE_DIR, image_name)
        
        if os.path.exists(image_path):
            os.remove(image_path)
            logger.info(f"Image {image_name} deleted from {IMAGE_DIR}.")
            return {"message": f"Image {image_name} deleted successfully from {IMAGE_DIR}."}
        elif os.path.exists(preprocessed_image_path):
            os.remove(preprocessed_image_path)
            logger.info(f"Image {image_name} deleted from {TRANSFORMED_IMAGE_DIR}.")
            return {"message": f"Image {image_name} deleted successfully from {TRANSFORMED_IMAGE_DIR}."}
        else:
            raise HTTPException(status_code=404, detail="Image not found.")
    except Exception as e:
        logger.error(f"Error deleting image: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    

# Endpoint to configure the preprocessor
@app.post("/configure/", summary="Configure the preprocessor")
async def configure_preprocessor(config: Configuration):
    """
    Configure directories, batch size, and transformations for the preprocessor.
    """
    try:
        async with preprocessor_lock:
            preprocessor.batch_size = config.batch_size
            preprocessor.enable_cropping = config.enable_cropping
            preprocessor.crop_size = (config.crop_size, config.crop_size)
            preprocessor.use_normalization = config.use_normalization
            # Store whether to use category mapping
            preprocessor.use_category_mapping = config.use_category_mapping

            if config.geojson_filename:
                geojson_path = os.path.join(GEOJSON_DIR, config.geojson_filename)
                if not os.path.exists(geojson_path):
                    raise HTTPException(status_code=404, detail="GeoJSON file not found.")
                preprocessor.geojson_path = geojson_path

            # Build transformations
            transformations = build_transformations(config)
            preprocessor.transformations = transformations

            # Update directories
            os.makedirs(preprocessor.image_dir, exist_ok=True)
            os.makedirs(preprocessor.crop_image_dir, exist_ok=True)
            os.makedirs(preprocessor.save_dir, exist_ok=True)
            logger.info("Preprocessor directories and settings configured and ensured.")
        
        logger.info("Preprocessor configuration updated successfully.")
        return {"status": "Configuration updated successfully."}
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error configuring preprocessor: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to update configuration: {str(e)}")

# In-memory status tracking
processing_status = {
    "status": "Idle",
    "progress": "0%"
}



class TransformationProbability(BaseModel):
    p: float = Field(..., ge=0.0, le=1.0, example=0.5)
    
    model_config = {"protected_namespaces": ()}

# Helper function to build transformations based on configuration
def build_transformations(config: Configuration) -> Optional[transforms.Compose]:
    transform_list = []
    
    # Resize if enabled
    # Add resize at the beginning of the transform list so it's applied first
    # This means resize will be applied to cropped images when both are enabled
    if config.enable_resize:
        transform_list.append(
            transforms.Resize((config.resize_image_size, config.resize_image_size))
        )
    
    # Random Horizontal Flip
    if config.random_horizontal_flip.enabled:
        transform_list.append(
            transforms.RandomHorizontalFlip(p=config.random_horizontal_flip.probability)
        )
    
    # Random Vertical Flip
    if config.random_vertical_flip.enabled:
        transform_list.append(
            transforms.RandomVerticalFlip(p=config.random_vertical_flip.probability)
        )
    
    # Color Jitter
    if config.color_jitter.enabled:
        params = config.color_jitter.parameters or {}
        transform_list.append(
            transforms.ColorJitter(
                brightness=params.get("brightness", 0.2),
                contrast=params.get("contrast", 0.2),
                saturation=params.get("saturation", 0.2),
                hue=params.get("hue", 0.1)
            )
        )
    
    # Random Rotation with Probability
    if config.random_rotation.enabled:
        params = config.random_rotation.parameters or {}
        # degrees = params.get("degrees", 45)
        min_degree = params.get("min_degree", -45.0)
        max_degree = params.get("max_degree", 45.0)
        random_rotation = transforms.RandomRotation(degrees=(min_degree, max_degree))
        random_rotation.p = config.random_rotation.probability
        transform_list.append(random_rotation)
    
    # Random Resized Crop with Probability
    if config.random_resized_crop.enabled:
        params = config.random_resized_crop.parameters or {}
        # Note: The size parameter here is initial guidance, but actual resize will preserve original dimensions
        # The RandomResizedCropFunctional has been modified to maintain original image aspect ratio
        logger.info("Configuring RandomResizedCrop to preserve original image dimensions")
        
        # Get parameters from config
        base_size = params.get("size", config.resize_image_size)
        scale = params.get("scale", [0.08, 1.0])
        ratio = params.get("ratio", [3/4, 4/3])
        
        # Pass size to initialize the transformation (will be adjusted in the transform)
        random_resized_crop = RandomResizedCropFunctional(size=base_size, scale=scale, ratio=ratio)
        random_resized_crop.p = config.random_resized_crop.probability
        
        logger.info(f"RandomResizedCrop configured with base_size={base_size}, " +
                   f"scale={scale}, ratio={ratio}, probability={config.random_resized_crop.probability}")
        
        transform_list.append(random_resized_crop)
    
    # Random Affine with Probability
    if config.random_affine.enabled:
        params = config.random_affine.parameters or {}
        degrees = params.get("degrees", 30)
        translate = params.get("translate", [0.1, 0.1])  # Use lists instead of tuples
        scale = params.get("scale", [0.8, 1.2])  # Provide proper scale range instead of (1.0, 1.0)
        shear = params.get("shear", [0.0, 0.0])  # Add shear parameter support
        
        random_affine = RandomAffineFunctional(degrees=degrees, translate=translate, scale=scale, shear=shear)
        random_affine.p = config.random_affine.probability
        
        logger.info(f"RandomAffine configured with degrees={degrees}, translate={translate}, scale={scale}, shear={shear}, probability={config.random_affine.probability}")
        
        transform_list.append(random_affine)
    
    # Random Grayscale
    if config.random_grayscale.enabled:
        transform_list.append(
            transforms.RandomGrayscale(p=config.random_grayscale.probability)
        )
    
    # Gaussian Blur with Probability
    if config.gaussian_blur.enabled:
        params = config.gaussian_blur.parameters or {}
        kernel_size = params.get("kernel_size", 5)
        sigma = params.get("sigma", 2.0)  # Increased default from 0.5 to 2.0 for more visible blur
        
        # Ensure kernel_size is odd (required for Gaussian blur)
        if kernel_size % 2 == 0:
            kernel_size += 1
            logger.info(f"Adjusted Gaussian blur kernel_size to {kernel_size} (must be odd)")
        
        # Ensure minimum values for visible blur
        kernel_size = max(3, kernel_size)  # Minimum kernel size of 3
        sigma = max(0.5, sigma)  # Minimum sigma of 0.5
        
        logger.info(f"Configuring GaussianBlur with kernel_size={kernel_size}, sigma={sigma}, probability={config.gaussian_blur.probability}")
        
        random_gaussian_blur = transforms.GaussianBlur(kernel_size=kernel_size, sigma=sigma)
        random_gaussian_blur.p = config.gaussian_blur.probability
        transform_list.append(random_gaussian_blur)
    
    if transform_list:
        return transforms.Compose(transform_list)
    return None

# Endpoint to upload GeoJSON file
@app.post("/upload-geojson/", summary="Upload a GeoJSON file")
async def upload_geojson(file: UploadFile = File(...)):
    """
    Upload a GeoJSON file containing geographical data.
    """
    try:
        if not file.filename.endswith(".geojson"):
            logger.warning(f"Invalid file type uploaded: {file.filename}")
            raise HTTPException(
                status_code=400, detail="Invalid file type. Only .geojson files are allowed."
            )

        file_location = os.path.join(GEOJSON_DIR, file.filename)
        async with aiofiles.open(file_location, "wb") as file_object:
            while content := await file.read(1024):
                await file_object.write(content)

        logger.info(f"GeoJSON file uploaded and saved to {file_location}")
        return {"info": f"File '{file.filename}' successfully uploaded."}
    except Exception as e:
        logger.error(f"Error uploading GeoJSON: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to upload GeoJSON: {str(e)}")

@app.get("/uploaded-geojson/", summary="Get list of uploaded GeoJSON files")
async def get_uploaded_geojson(
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None
):
    """
    Return a paginated list of uploaded GeoJSON files.
    """
    try:
        all_files = os.listdir(GEOJSON_DIR)
        geojson_files = [f for f in all_files if f.endswith('.geojson')]
        if search:
            geojson_files = [f for f in geojson_files if search.lower() in f.lower()]
        total_files = len(geojson_files)
        start = (page - 1) * page_size
        end = start + page_size
        paginated_files = geojson_files[start:end]
        files_info = []
        for filename in paginated_files:
            file_path = os.path.join(GEOJSON_DIR, filename)
            file_size = os.path.getsize(file_path)
            file_modified_time = os.path.getmtime(file_path)
            files_info.append({
                "filename": filename,
                "file_size": file_size,
                "file_modified_time": file_modified_time
            })
        return {
            "files": files_info,
            "total": total_files,
            "page": page,
            "page_size": page_size
        }
    except Exception as e:
        logger.error(f"Error retrieving uploaded GeoJSON files: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/geojson-files/", summary="Get list of uploaded GeoJSON files")
async def get_geojson_files():
    """
    Return a list of uploaded GeoJSON files.
    """
    try:
        files = [
            f for f in os.listdir(GEOJSON_DIR)
            if os.path.isfile(os.path.join(GEOJSON_DIR, f)) and f.endswith('.geojson')
        ]
        return {"files": files}
    except Exception as e:
        logger.error(f"Error retrieving GeoJSON files: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    

@app.get("/geojson-files/{filename}", summary="Get GeoJSON file content")
async def get_geojson_file_content(filename: str):
    """
    Return the content of a specific GeoJSON file.
    """
    try:
        file_path = os.path.join(GEOJSON_DIR, filename)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found.")

        async with aiofiles.open(file_path, 'r') as f:
            content = await f.read()
        return JSONResponse(content=json.loads(content))
    except Exception as e:
        logger.error(f"Error retrieving GeoJSON file content: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/delete-geojson/{filename}", summary="Delete an uploaded GeoJSON file")
async def delete_geojson_file(filename: str):
    """
    Delete an uploaded GeoJSON file by name.
    """
    try:
        file_path = os.path.join(GEOJSON_DIR, filename)
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"GeoJSON file {filename} deleted.")
            return {"message": f"File '{filename}' successfully deleted."}
        else:
            raise HTTPException(status_code=404, detail="File not found.")
    except Exception as e:
        logger.error(f"Error deleting GeoJSON file: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    

class UploadImagesResponse(BaseModel):
    uploaded_files: List[str]
    
    model_config = {"protected_namespaces": ()}

@app.post("/upload-images/", response_model=UploadImagesResponse, summary="Upload satellite images")
async def upload_images(files: List[UploadFile] = File(...)):
    saved_files = []
    try:
        async with preprocessor_lock:
            # Ensure the image directory exists
            os.makedirs(preprocessor.image_dir, exist_ok=True)
            thumbnail_dir = os.path.join(preprocessor.image_dir, 'thumbnails')
            os.makedirs(thumbnail_dir, exist_ok=True)

            for file in files:
                if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                    logger.warning(f"Invalid file type for image upload: {file.filename}")
                    continue  # Skip invalid files

                file_location = os.path.join(preprocessor.image_dir, file.filename)

                # Save the original image
                async with aiofiles.open(file_location, "wb") as file_object:
                    while True:
                        chunk = await file.read(1024)
                        if not chunk:
                            break
                        await file_object.write(chunk)

                # Create a thumbnail in JPEG format
                image = Image.open(file_location)
                image.thumbnail((128, 128))
                # Generate thumbnail filename - keep the original name but change extension to jpg
                thumbnail_filename = os.path.splitext(file.filename)[0] + ".jpg"
                thumbnail_path = os.path.join(thumbnail_dir, thumbnail_filename)
                # Save as JPEG with good quality
                image.convert("RGB").save(thumbnail_path, "JPEG", quality=85)

                saved_files.append(file.filename)
                logger.info(f"Image {file.filename} uploaded and saved to {file_location}")

        logger.info("Images uploaded successfully, preparing response.")
        return {"uploaded_files": saved_files}
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error uploading images: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to upload images: {str(e)}")

# Endpoint to retrieve image data along with bounding boxes
@app.get("/get-image-data/{image_id}/", summary="Get image data and bounding boxes")
async def get_image_data(image_id: str, geojson_filename: str):
    """
    Retrieve the URL of the image and its associated bounding boxes.
    """
    try:
        async with preprocessor_lock:
            # Set the geojson_path based on the selected file
            geojson_path = os.path.join(GEOJSON_DIR, geojson_filename)
            if not os.path.exists(geojson_path):
                logger.warning(f"GeoJSON file not found: {geojson_filename}")
                raise HTTPException(status_code=404, detail="GeoJSON file not found.")
            
            # Check for image in original images directory
            image_path = os.path.join(preprocessor.image_dir, image_id)
            preprocessed_image_path = os.path.join(TRANSFORMED_IMAGE_DIR, image_id)
            
            # Determine if image exists and where
            if os.path.exists(image_path):
                # Original image exists
                image_url = f"http://localhost:8000/static/images/{image_id}"
            elif os.path.exists(preprocessed_image_path):
                # Preprocessed image exists
                image_url = f"http://localhost:8000/static/preprocessed-images/{image_id}"
            else:
                logger.warning(f"Image not found in either directory: {image_id}")
                raise HTTPException(status_code=404, detail="Image not found.")
            
            # Load and parse the GeoJSON file directly instead of using preprocessor
            try:
                with open(geojson_path, 'r') as f:
                    geojson_data = json.load(f)
                
                # Extract bounding boxes for the specified image
                bboxes = []
                for feature in geojson_data.get("features", []):
                    props = feature.get("properties", {})
                    if props.get("image_id") == image_id:
                        # Extract bounding box coordinates from bounds_imcoords
                        if "bounds_imcoords" in props:
                            bounds = props["bounds_imcoords"].split(",")
                            if len(bounds) == 4:
                                try:
                                    # Handle float values in bounds by converting to int
                                    xmin = int(float(bounds[0]))
                                    ymin = int(float(bounds[1]))
                                    xmax = int(float(bounds[2]))
                                    ymax = int(float(bounds[3]))
                                    
                                    # Add class name if available, otherwise use type_id
                                    class_name = props.get("class_name", str(props.get("type_id", "unknown")))
                                    
                                    # Add confidence if available
                                    confidence = props.get("confidence", None)
                                    
                                    # Create a bounding box with a unique ID
                                    bbox = {
                                        "xmin": xmin,
                                        "ymin": ymin, 
                                        "xmax": xmax,
                                        "ymax": ymax,
                                        "class_name": class_name,
                                        "id": str(uuid.uuid4())
                                    }
                                    
                                    if confidence is not None:
                                        bbox["confidence"] = confidence
                                        
                                    bboxes.append(bbox)
                                except ValueError as ve:
                                    logger.warning(f"Invalid bounding box coordinates: {bounds}, error: {ve}")
                            
            except Exception as e:
                logger.error(f"Error parsing GeoJSON file: {e}")
                raise HTTPException(status_code=500, detail=f"Error parsing GeoJSON file: {str(e)}")

        logger.info(f"Retrieved data for image: {image_id} with {len(bboxes)} bounding boxes")
        return {"image_url": image_url, "bboxes": bboxes}
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error retrieving image data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Endpoint to retrieve sample transformation data
@app.get("/get-transformations-data/", summary="Get sample transformed images data")
async def get_transformations_data():
    """
    Fetch a sample of transformed images along with their original counterparts.
    """
    try:
        async with preprocessor_lock:
            # Load dataset if not already loaded
            if preprocessor.gdf is None:
                preprocessor.load_dataset()
                logger.info("Dataset loaded.")

            # Filter transformed images
            transformed_gdf = preprocessor.gdf[preprocessor.gdf["image_id"].str.startswith("transformed_")]
            sample_size = min(5, len(transformed_gdf))
            sample = transformed_gdf.sample(n=sample_size) if sample_size > 0 else transformed_gdf

            data = []
            for _, row in sample.iterrows():
                original_image_id = row["image_id"].replace("transformed_", "")
                original_image_path = os.path.join(preprocessor.image_dir, original_image_id)
                transformed_image_path = os.path.join(preprocessor.save_dir, row["image_id"])

                if not os.path.exists(original_image_path) or not os.path.exists(transformed_image_path):
                    logger.warning(f"Missing original or transformed image for {row['image_id']}")
                    continue

                original_image_url = f"http://localhost:8000/static/images/{original_image_id}"
                transformed_image_url = f"http://localhost:8000/static/save/{row['image_id']}"

                data.append({
                    "original_image_url": original_image_url,
                    "transformed_image_url": transformed_image_url,
                })
        
        logger.info("Retrieved transformation data.")
        return data
    except Exception as e:
        logger.error(f"Error retrieving transformations data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Endpoint to get class distribution
@app.get("/get-class-distribution/", summary="Get class distribution of objects")
async def get_class_distribution():
    """
    Retrieve the distribution count of each class present in the dataset.
    """
    try:
        async with preprocessor_lock:
            if preprocessor.gdf is None:
                preprocessor.load_dataset()
                logger.info("Dataset loaded.")

            distribution = preprocessor.gdf["class_name"].value_counts().reset_index()
            distribution.columns = ["class_name", "count"]
            distribution_dict = distribution.to_dict(orient="records")
        
        logger.info("Retrieved class distribution.")
        return distribution_dict
    except Exception as e:
        logger.error(f"Error retrieving class distribution: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Endpoint to get geographical data for mapping
@app.get("/get-geo-data/", summary="Get geographical data for map visualization")
async def get_geo_data():
    """
    Retrieve geographical coordinates and class names for mapping.
    """
    try:
        async with preprocessor_lock:
            if preprocessor.gdf is None:
                preprocessor.load_dataset()
                logger.info("Dataset loaded.")

            geo_data = preprocessor.gdf[["latitude", "longitude", "class_name"]].dropna().to_dict(orient="records")
        
        logger.info("Retrieved geographical data.")
        return geo_data
    except Exception as e:
        logger.error(f"Error retrieving geographical data: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Background task for preprocessing
async def preprocess_images():
    """
    Function to perform the preprocessing steps. This runs in the background.
    """
    try:
        async with preprocessor_lock:
            processing_status["status"] = "Running"
            processing_status["progress"] = "0%"
            logger.info("Preprocessing started.")
            logger.info(f"Configuration: Cropping enabled: {preprocessor.enable_cropping}, Crop size: {preprocessor.crop_size}")
            
            # Check if resize is enabled by looking for a Resize transformation in the transformations list
            resize_enabled = False
            resize_size = None
            if preprocessor.transformations is not None and hasattr(preprocessor.transformations, 'transforms'):
                for t in preprocessor.transformations.transforms:
                    if isinstance(t, transforms.Resize):
                        resize_enabled = True
                        resize_size = t.size
                        break
            logger.info(f"Configuration: Resize enabled: {resize_enabled}, Resize size: {resize_size}")
            
            # Step 1: Load dataset
            preprocessor.load_dataset()
            processing_status["progress"] = "10%"
            # logger.info("Dataset loaded.")

            # Step 2: Clean data
            preprocessor.clean_data()
            processing_status["progress"] = "30%"
            # logger.info("Data cleaned.")

            # Step 3: Extract bounding boxes
            preprocessor.extract_bounding_boxes()
            processing_status["progress"] = "50%"
            # logger.info("Bounding boxes extracted.")

            # Step 4: Categorize objects
            preprocessor.categorize_objects(use_mapping=preprocessor.use_category_mapping)
            processing_status["progress"] = "60%"
            # logger.info("Objects categorized.")

            # Step 5: Crop and update (if enabled)
            if preprocessor.enable_cropping:
                preprocessor.crop_and_update()
                processing_status["progress"] = "70%"
                # logger.info("Images cropped and GeoDataFrame updated.")
            # else:
                # logger.info("Cropping is disabled. Skipping cropping step.")

            # Step 6: Prepare dataset
            preprocessor.prepare_dataset()
            processing_status["progress"] = "80%"
            # logger.info("Dataset prepared.")

            # Step 7: Create DataLoader
            preprocessor.create_dataloader()
            processing_status["progress"] = "85%"
            # logger.info("DataLoader created.")

            # Step 8: Save transformed data (if enabled)
            if preprocessor.transformations:
                preprocessor.save_preprocessed_images()
                preprocessor.save_transformed_data()
            processing_status["progress"] = "95%"
            # logger.info("Transformed data saved.")

            # Delete old thumbnails
            thumbnail_dir = os.path.join(TRANSFORMED_IMAGE_DIR, "thumbnails")
            if os.path.exists(thumbnail_dir):
                for thumbnail in os.listdir(thumbnail_dir):
                    thumbnail_path = os.path.join(thumbnail_dir, thumbnail)
                    if os.path.isfile(thumbnail_path):
                        os.remove(thumbnail_path)
            else:
                os.makedirs(thumbnail_dir)

            # Generate new thumbnails for preprocessed images in JPEG format
            for image_name in os.listdir(TRANSFORMED_IMAGE_DIR):
                image_path = os.path.join(TRANSFORMED_IMAGE_DIR, image_name)
                if os.path.isfile(image_path):
                    try:
                        with Image.open(image_path) as img:
                            img.thumbnail((128, 128))
                            # Generate thumbnail filename with jpg extension
                            thumbnail_filename = os.path.splitext(image_name)[0] + ".jpg"
                            thumbnail_path = os.path.join(thumbnail_dir, thumbnail_filename)
                            # Save as JPEG with good quality
                            img.convert("RGB").save(thumbnail_path, "JPEG", quality=85)
                            logger.info(f"Thumbnail created for {image_name}")
                    except Exception as e:
                        logger.error(f"Failed to create thumbnail for {image_name}: {e}")

            # Final Step: Update status
            processing_status["status"] = "Completed"
            processing_status["progress"] = "100%"
            logger.info("Preprocessing completed successfully.")
            await notify_completion()  # Notify frontend after completion

    except Exception as e:
        async with preprocessor_lock:
            processing_status["status"] = "Failed"
            processing_status["progress"] = "Error"
        logger.error(f"Preprocessing failed: {e}")

# Endpoint to run preprocessing (as a background task)
@app.post("/run-preprocessing/", summary="Run the preprocessing pipeline")
async def run_preprocessing(background_tasks: BackgroundTasks):
    """
    Trigger the preprocessing pipeline. Runs as a background task.
    """
    try:
        async with preprocessor_lock:
            if processing_status["status"] == "Running":
                logger.warning("Preprocessing is already running.")
                raise HTTPException(status_code=400, detail="Preprocessing is already running.")
            
            # Check if there are any uploaded images
            if not os.listdir(IMAGE_DIR):
                raise HTTPException(status_code=400, detail="No images uploaded. Please upload images before running the pipeline.")
        
        background_tasks.add_task(preprocess_images)
        logger.info("Preprocessing task has been started in the background.")
        return {"status": "Preprocessing started."}
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error starting preprocessing: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start preprocessing: {str(e)}")


@app.delete("/delete-all-images/", summary="Delete all uploaded images")
async def delete_all_images():
    """
    Delete all uploaded images.
    """
    try:
        for filename in os.listdir(IMAGE_DIR):
            file_path = os.path.join(IMAGE_DIR, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
        logger.info("All images deleted from %s.", IMAGE_DIR)
        return {"message": "All images deleted successfully."}
    except Exception as e:
        logger.error(f"Error deleting all images: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete-all-geojson/", summary="Delete all uploaded GeoJSON files")
async def delete_all_geojson():
    """
    Delete all uploaded GeoJSON files.
    """
    try:
        for filename in os.listdir(GEOJSON_DIR):
            file_path = os.path.join(GEOJSON_DIR, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
        logger.info("All GeoJSON files deleted from %s.", GEOJSON_DIR)
        return {"message": "All GeoJSON files deleted successfully."}
    except Exception as e:
        logger.error(f"Error deleting all GeoJSON files: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete-all-preprocessed-images/", summary="Delete all preprocessed images")
async def delete_all_preprocessed_images():
    """
    Delete all preprocessed images.
    """
    try:
        for filename in os.listdir(TRANSFORMED_IMAGE_DIR):
            file_path = os.path.join(TRANSFORMED_IMAGE_DIR, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
        logger.info("All preprocessed images deleted from %s.", TRANSFORMED_IMAGE_DIR)
        return {"message": "All preprocessed images deleted successfully."}
    except Exception as e:
        logger.error(f"Error deleting all preprocessed images: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Endpoint to get current status
@app.get("/status/", summary="Get current processing status")
async def get_status():
    """
    Retrieve the current status and progress of the preprocessing pipeline.
    """
    try:
        logger.info("Status requested.")
        return processing_status
    except Exception as e:
        logger.error(f"Error retrieving status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Endpoint to get list of preprocessed images
@app.get("/preprocessed-images/", summary="Get list of preprocessed images")
async def get_preprocessed_images(
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None
):
    """
    Return a paginated list of preprocessed images.
    """
    files = []
    unique_image_ids = set()  # Track unique image IDs to avoid duplicates
    
    # Count all image files in the directory
    image_files = [f for f in os.listdir(TRANSFORMED_IMAGE_DIR) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]
    
    logger.info(f"Found {len(image_files)} preprocessed image files in {TRANSFORMED_IMAGE_DIR}")
    
    for filename in image_files:
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            # Filter by search term if provided
            if search and search.lower() not in filename.lower():
                continue
                
            # Extract the base image ID to avoid counting variants of the same image
            image_id = filename.split('preprocessed_')[-1] if 'preprocessed_' in filename else filename
            unique_image_ids.add(image_id)
            
            file_path = os.path.join(TRANSFORMED_IMAGE_DIR, filename)
            stat = os.stat(file_path)
            # Use jpg extension for thumbnails
            thumbnail_filename = f"{os.path.splitext(filename)[0]}.jpg"
            thumbnail_url = f"http://localhost:8000/static/preprocessed-images/thumbnails/{thumbnail_filename}"
            files.append({
                "filename": filename,
                "image_url": f"http://localhost:8000/static/preprocessed-images/{filename}", # Full URL instead of relative path
                "thumbnail_url": thumbnail_url,
                "file_size": stat.st_size,
                "file_modified_time": int(stat.st_mtime)
            })
    
    # Sort files by modified time (newest first)
    files.sort(key=lambda x: x["file_modified_time"], reverse=True)
    
    total = len(files)
    logger.info(f"Returning {total} preprocessed images, representing {len(unique_image_ids)} unique base images")
    
    # Apply pagination
    start = (page - 1) * page_size
    end = start + page_size
    paginated_files = files[start:end]
    
    return {"images": paginated_files, "total": total}

@app.get("/download-all-images/", summary="Download all uploaded images")
async def download_all_images():
    """
    Download all uploaded images as a zip file.
    """
    try:
        zip_path = os.path.join(DATA_DIR, "all_images.zip")
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for root, _, files in os.walk(IMAGE_DIR):
                for file in files:
                    zipf.write(os.path.join(root, file), os.path.relpath(os.path.join(root, file), IMAGE_DIR))
        return FileResponse(zip_path, filename="all_images.zip")
    except Exception as e:
        logger.error(f"Error downloading all images: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download-all-geojson/", summary="Download all uploaded GeoJSON files")
async def download_all_geojson():
    """
    Download all uploaded GeoJSON files as a zip file.
    """
    try:
        zip_path = os.path.join(DATA_DIR, "all_geojson.zip")
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for root, _, files in os.walk(GEOJSON_DIR):
                for file in files:
                    zipf.write(os.path.join(root, file), os.path.relpath(os.path.join(root, file), GEOJSON_DIR))
        return FileResponse(zip_path, filename="all_geojson.zip")
    except Exception as e:
        logger.error(f"Error downloading all GeoJSON files: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download-all-preprocessed-images/", summary="Download all preprocessed images")
async def download_all_preprocessed_images():
    """
    Download all preprocessed images as a zip file.
    """
    try:
        zip_path = os.path.join(DATA_DIR, "all_preprocessed_images.zip")
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for root, _, files in os.walk(TRANSFORMED_IMAGE_DIR):
                for file in files:
                    zipf.write(os.path.join(root, file), os.path.relpath(os.path.join(root, file), TRANSFORMED_IMAGE_DIR))
        return FileResponse(zip_path, filename="all_preprocessed_images.zip")
    except Exception as e:
        logger.error(f"Error downloading all preprocessed images: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download-image/{image_name}", summary="Download a specific image")
async def download_image(image_name: str):
    """
    Download a specific uploaded image by name.
    """
    try:
        file_path = os.path.join(IMAGE_DIR, image_name)
        if os.path.exists(file_path):
            return FileResponse(file_path, filename=image_name)
        else:
            raise HTTPException(status_code=404, detail="Image not found.")
    except Exception as e:
        logger.error(f"Error downloading image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download-geojson/{filename}", summary="Download a specific GeoJSON file")
async def download_geojson(filename: str):
    """
    Download a specific uploaded GeoJSON file by name.
    """
    try:
        file_path = os.path.join(GEOJSON_DIR, filename)
        if os.path.exists(file_path):
            return FileResponse(file_path, filename=filename)
        else:
            raise HTTPException(status_code=404, detail="File not found.")
    except Exception as e:
        logger.error(f"Error downloading GeoJSON file: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download-preprocessed-image/{image_name}", summary="Download a specific preprocessed image")
async def download_preprocessed_image(image_name: str):
    """
    Download a specific preprocessed image by name.
    """
    try:
        file_path = os.path.join(TRANSFORMED_IMAGE_DIR, image_name)
        if os.path.exists(file_path):
            return FileResponse(file_path, filename=image_name)
        else:
            raise HTTPException(status_code=404, detail="Preprocessed image not found.")
    except Exception as e:
        logger.error(f"Error downloading preprocessed image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Diffusion API endpoints
@app.post("/configure-diffusion/", summary="Configure the diffusion process")
async def configure_diffusion(config: DiffusionConfig):
    """
    Configure the diffusion process with the provided settings.
    """
    try:
        config_dict = config.dict()
        
        # Filter enabled controlnets only
        filtered_controlnets = []
        for controlnet in config_dict["controlnets"]:
            if controlnet.get("enabled", True):
                # If using FLUX model, ensure model_path has a value even if it's just a default
                if config_dict["model_type"] == "flux" and not controlnet.get("model_path"):
                    controlnet["model_path"] = "black-forest-labs/FLUX.1-schnell"
                # For stable diffusion, model_path is required
                elif config_dict["model_type"] == "stable-diffusion" and not controlnet.get("model_path"):
                    raise HTTPException(status_code=422, detail=f"model_path is required for stable-diffusion controlnet: {controlnet}")
                filtered_controlnets.append(controlnet)
                
        config_dict["controlnets"] = filtered_controlnets
        
        # Keep ONLY enabled styles - frontend has already filtered these
        enabled_styles = config_dict["augmentation_styles"]
        logger.info(f"Enabled styles from frontend: {list(enabled_styles.keys())}")
        
        # Force all included styles to have enabled=True
        for style_name in enabled_styles:
            enabled_styles[style_name]["enabled"] = True
        
        # Set the correct geojson path
        if config_dict["geojson_filename"]:
            geojson_path = os.path.join(GEOJSON_DIR, config_dict["geojson_filename"])
            config_dict["geojson_path"] = geojson_path
            
        # Set the correct output directory
        config_dict["output_dir"] = AUGMENTED_IMAGES_DIR
        config_dict["images_dir"] = TRANSFORMED_IMAGE_DIR
        
        # Save configuration to YAML file
        config_path = os.path.join("config", "diffusion_config.yaml")
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
        
        logger.info(f"Diffusion configuration saved to {config_path} with styles: {list(enabled_styles.keys())}")
        return {"status": "Configuration saved successfully"}
    except Exception as e:
        logger.error(f"Error configuring diffusion: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class ForceParameter(BaseModel):
    force: bool = False

@app.post("/run-diffusion/", summary="Run the diffusion process")
async def run_diffusion(background_tasks: BackgroundTasks, params: ForceParameter = Body(default=None)):
    """
    Run the diffusion process as a background task.
    """
    global diffusion_status
    
    # Check if a diffusion process is already running
    if diffusion_status["status"] == "Running":
        raise HTTPException(status_code=400, detail="Diffusion process already running")
    
    # Reset the status for a new run
    diffusion_status = {
        "status": "Initializing",
        "progress": 0,
        "message": "Initializing diffusion process",
        "force": params.force if params else False
    }
    
    background_tasks.add_task(run_diffusion_task)
    
    return {"status": "started"}

async def run_diffusion_task():
    """
    Run the model_augmentation.py script as a subprocess.
    """
    try:
        # Clear previous logs when starting a new run
        global diffusion_log_messages, diffusion_log_history, diffusion_stop_requested
        diffusion_log_messages = set()
        diffusion_log_history = []
        diffusion_stop_requested = False  # Reset stop flag when starting
        
        # Set up the config file first
        config_path = os.path.join("config", "diffusion_config.yaml")
        
        # Check if the config file exists
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        # Build the command to run the diffusion script and ensure output is not buffered
        script_path = os.path.join(os.getcwd(), "model_augmentation.py")
        command = [
            "python", 
            "-u",  # Force unbuffered output for immediate display
            script_path, 
            "--config", config_path
        ]
        
        # Add force flag if requested
        if diffusion_status.get("force", False):
            command.append("--force")
            logger.info(f"Adding --force flag to the command")
        
        # Check for multi-GPU flag in config
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                if config and config.get('multi_gpu', True):
                    command.append("--multi-gpu")
                    logger.info("Adding --multi-gpu flag to the command")
                elif config and not config.get('multi_gpu', True):
                    command.append("--single-gpu")
                    logger.info("Adding --single-gpu flag to the command")
        except Exception as e:
            logger.error(f"Error reading config for GPU mode: {e}")
            # Default to multi-GPU if error occurs
            command.append("--multi-gpu")
            logger.info("Adding default --multi-gpu flag to the command")
        
        logger.info(f"Running diffusion pipeline")
        
        # Initial log entry
        initial_message = "Starting diffusion process"
        
        # Add to unique log set and history
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        diffusion_log_messages.add(initial_message)
        diffusion_log_history.append({
            "type": "info",
            "message": initial_message,
            "timestamp": current_time
        })
        
        # Set initial status
        diffusion_status.update({
            "status": "Running",
            "message": initial_message,
            "logs": diffusion_log_history.copy()
        })
        
        # Run the process and capture output with immediate flushing
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"  # Force Python to run in unbuffered mode
        
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,  # Pass environment with unbuffered setting
        )
        
        # Process output while the subprocess runs
        progress_pattern = r'\[\s*(\d+(?:\.\d+)?)%\]'  # Pattern to match progress indicators like [50%] or [50.5%]
        task_progress_pattern = r'Processing image \[(\d+)/(\d+)\].*?(?:progress=|(?:\[(\d+(?:\.\d+)?)%\]))'  # Pattern to match task progress with percentages
        style_progress_pattern = r'Processing style: .+ - (\d+)/(\d+)'  # Pattern to match style progress
        overall_progress_pattern = r'progress=(\d+(?:\.\d+)?)'  # Pattern to match explicit overall progress
        # Updated pattern to match both old and new log formats
        diffusion_progress_pattern = r'Diffusion (?:in progress|starting|completed) - Image: ([^,]+), Style: ([^,\[]+)(?:.*?\[(\d+(?:\.\d+)?)%\])?'
        
        last_progress = 0
        total_styles = 1  # Default in case we can't determine actual count
        total_images = 1  # Default in case we can't determine actual count
        current_style = 1  # Starting with first style
        current_image = 1  # Starting with first image
        current_diffusion_progress = 0  # Progress of current image diffusion
        completed_tasks_counter = 0  # Counter for completed tasks
        
        # Read config to get enabled styles and selected images
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                if config:
                    # Count total styles
                    total_styles = sum(1 for _, style in config.get('augmentation_styles', {}).items() 
                                    if style.get('enabled', True))
                    # Count total images
                    total_images = len(config.get('selected_images', []))
                    
                    logger.info(f"Config loaded: {total_images} images, {total_styles} styles")
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            # Fall back to defaults
            total_styles = 1  
            total_images = 1
        
        # Calculate total tasks
        total_tasks = total_styles * total_images
        logger.info(f"Total tasks to process: {total_tasks}")
        
        while True:
            # Read a line from stdout or stderr
            line = await process.stdout.readline()
            if not line:
                err_line = await process.stderr.readline()
                if not err_line:
                    break
                line = err_line
                
            # Convert line to string and clean it
            text = line.decode('utf-8').strip()
            
            # Skip empty lines and progress bars from tqdm
            if not text or '%|' in text or 'it/s]' in text:
                continue
                
            # Skip redundant timestamps if present in log messages
            if text.startswith("20"):  
                text = ' '.join(text.split(' ')[2:])
            
            # Debug log the raw text to help diagnose regex issues
            logger.debug(f"Processing output line: {text}")
            
            # Extract progress information:
            # First try to get explicit overall progress
            overall_match = re.search(overall_progress_pattern, text)
            if overall_match:
                progress = float(overall_match.group(1))
                diffusion_status["progress"] = int(progress)
                logger.debug(f"Matched overall_progress_pattern: {progress}%")
            
            # Look for diffusion progress for a specific image/style combination
            diffusion_match = re.search(diffusion_progress_pattern, text)
            if diffusion_match:
                image_name = diffusion_match.group(1)
                style_name = diffusion_match.group(2)
                # Group 3 might not exist in all patterns
                diffusion_progress = 0.0
                if len(diffusion_match.groups()) >= 3 and diffusion_match.group(3):
                    diffusion_progress = float(diffusion_match.group(3))
                elif "starting" in text:
                    diffusion_progress = 0.0
                elif "completed" in text:
                    diffusion_progress = 100.0
                    
                current_diffusion_progress = diffusion_progress
                
                # Calculate which task we're on (0-indexed)
                current_task_index = (current_image - 1) * total_styles + (current_style - 1)
                
                # Each task represents (1/total_tasks) of the total progress
                task_weight = 100.0 / total_tasks if total_tasks > 0 else 100.0
                
                # The progress contribution of the current task is (task_progress * task_weight / 100)
                current_task_contribution = (diffusion_progress * task_weight) / 100.0
                
                # The progress contribution of completed tasks comes from our counter
                completed_tasks_contribution = completed_tasks_counter * task_weight
                
                # Total progress is the sum of these two contributions, capped appropriately
                if total_tasks > 0:
                    overall_progress = completed_tasks_contribution + current_task_contribution
                    capped_progress = min(overall_progress, 99.0) if overall_progress < 100.0 else overall_progress
                    diffusion_status["progress"] = int(capped_progress)
                    
                    logger.debug(f"Calculated progress from diffusion: {capped_progress:.1f}% " +
                                f"(Task {current_task_index+1}/{total_tasks}, Progress: {diffusion_progress:.1f}%, " +
                                f"Weight: {task_weight:.1f}%, Contribution: {current_task_contribution:.1f}%, " +
                                f"Completed: {completed_tasks_counter}, Completed contrib: {completed_tasks_contribution:.1f}%)")
                
                # Update the message to include clear progress information
                diffusion_status["message"] = f"Processing image [{current_image}/{total_images}] {image_name} with style '{style_name}' - [{diffusion_progress:.1f}%]"
                
            # Then check for style count information
            style_match = re.search(style_progress_pattern, text)
            if style_match:
                current_style = int(style_match.group(1))
                total_styles = int(style_match.group(2))
                # Reset diffusion progress when starting a new style
                current_diffusion_progress = 0
            
            # Then check for image count information to calculate overall progress
            image_match = re.search(task_progress_pattern, text)
            if image_match:
                current_image = int(image_match.group(1))
                total_images = int(image_match.group(2))
                
                # Reset diffusion progress when starting a new image
                if "Diffusion in progress" not in text:
                    current_diffusion_progress = 0
                
                # Recalculate overall progress with the same formula as above
                current_task_index = (current_image - 1) * total_styles + (current_style - 1)
                total_tasks = total_styles * total_images
                task_weight = 100.0 / total_tasks if total_tasks > 0 else 100.0
                
                current_task_contribution = (current_diffusion_progress * task_weight) / 100.0
                completed_tasks_contribution = completed_tasks_counter * task_weight
                
                if total_tasks > 0:
                    overall_progress = completed_tasks_contribution + current_task_contribution
                    capped_progress = min(overall_progress, 99.0) if overall_progress < 100.0 else overall_progress
                    diffusion_status["progress"] = int(capped_progress)
                    
                    logger.debug(f"Task progress - Image {current_image}/{total_images}, " +
                                f"Style {current_style}/{total_styles}, Progress: {capped_progress:.1f}%")
            
            # Handle SUCCESSFULLY COMPLETED message to update progress correctly
            if "SUCCESSFULLY COMPLETED DIFFUSION" in text:
                # Extract the image name and style from the success message
                success_match = re.search(r"SUCCESSFULLY COMPLETED DIFFUSION FOR ([^ ]+) WITH STYLE '([^']+)'", text)
                if success_match:
                    completed_image = success_match.group(1)
                    completed_style = success_match.group(2)
                    logger.debug(f"Completed task for image {completed_image} with style {completed_style}")
                    
                    # Increment our counter for completed tasks
                    completed_tasks_counter += 1
                    logger.info(f"Task completed! Total completed tasks: {completed_tasks_counter}/{total_tasks}")
                    
                    # Calculate progress based on completed tasks
                    if total_tasks > 0:
                        task_weight = 100.0 / total_tasks
                        # The completed tasks contribute their full weight to the progress
                        completed_progress = completed_tasks_counter * task_weight
                        # Cap at 100% if all tasks are done
                        if completed_tasks_counter >= total_tasks:
                            completed_progress = 100.0
                            
                        diffusion_status["progress"] = int(completed_progress)
                        logger.info(f"Task {completed_tasks_counter}/{total_tasks} completed - Progress: {completed_progress:.1f}%")
            
            # Extract progress from standard progress pattern as fallback
            progress_match = re.search(progress_pattern, text)
            if progress_match and not overall_match and not diffusion_match and not image_match:
                progress = float(progress_match.group(1))
                
                # Only use this progress if it's for a single image and we don't have better progress info
                if "[" + str(progress) + "%]" in text or f"[{progress:.1f}%]" in text:
                    # Update the current diffusion progress
                    current_diffusion_progress = progress
                    
                    # Calculate overall progress with the same formula as above
                    # Make sure we're using the correct task index for the current task
                    current_task_index = (current_image - 1) * total_styles + (current_style - 1)
                    total_tasks = total_styles * total_images
                    
                    if total_tasks > 0:
                        task_weight = 100.0 / total_tasks
                        
                        # Calculate the contribution of the current task based on its progress
                        current_task_contribution = (progress * task_weight) / 100.0
                        
                        # Use our counter for completed tasks contribution
                        completed_tasks_contribution = completed_tasks_counter * task_weight
                        
                        overall_progress = completed_tasks_contribution + current_task_contribution
                        
                        # Cap progress at 99% until fully completed
                        capped_progress = min(overall_progress, 99.0) if overall_progress < 100.0 else overall_progress
                        diffusion_status["progress"] = int(capped_progress)
                        
                        logger.debug(f"Progress from pattern: {progress:.1f}% → Overall: {capped_progress:.1f}% " +
                                    f"(Task {current_task_index+1}/{total_tasks}, " +
                                    f"Task weight: {task_weight:.1f}%, " +
                                    f"Completed tasks contrib: {completed_tasks_contribution:.1f}%, " +
                                    f"Current task contrib: {current_task_contribution:.1f}%)")
            
            # Skip duplicate progress-only messages (like raw "Diffusion in progress: 50%")
            if text.startswith("Diffusion in progress:") and "Image:" not in text:
                continue
                
            # Add to unique log set and history
            if text not in diffusion_log_messages:
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                diffusion_log_messages.add(text)
                
                # Determine log type based on content
                log_type = "error" if ("error" in text.lower() or "exception" in text.lower()) else "info"
                
                # Add to history with limit
                diffusion_log_history.append({
                    "type": log_type,
                    "message": text,
                    "timestamp": current_time
                })
                
                # Trim history if too long
                if len(diffusion_log_history) > MAX_LOG_HISTORY:
                    diffusion_log_history = diffusion_log_history[-MAX_LOG_HISTORY:]
                
                # Update status message
                diffusion_status["message"] = text
                diffusion_status["logs"] = diffusion_log_history.copy()
                
                # Log to server logs as well
                if log_type == "error":
                    logger.error(f"Diffusion: {text}")
                else:
                    logger.info(f"Diffusion: {text}")

            # Check if stop was requested
            if diffusion_stop_requested:
                logger.info("Stopping diffusion process as requested by user")
                
                # Add message to logs
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                stop_message = "Stopping diffusion process as requested by user"
                diffusion_log_messages.add(stop_message)
                diffusion_log_history.append({
                    "type": "info",
                    "message": stop_message,
                    "timestamp": current_time
                })
                
                # Terminate the process
                try:
                    process.terminate()
                    # Wait briefly for graceful termination
                    try:
                        await asyncio.wait_for(process.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        logger.warning("Process did not terminate gracefully, killing it")
                        process.kill()
                except Exception as e:
                    logger.error(f"Error terminating process: {e}")
                
                # Update status to stopped
                diffusion_status.update({
                    "status": "Stopped",
                    "message": "Diffusion process stopped by user",
                    "stopped": True
                })
                
                # Reset the stop flag
                diffusion_stop_requested = False
                
                return  # Exit the function

        # After the process completes, add this check before the final status update
        # Check if it was stopped by user
        if diffusion_stop_requested:
            diffusion_status.update({
                "status": "Stopped",
                "message": "Diffusion process stopped by user",
                "stopped": True
            })
            diffusion_stop_requested = False  # Reset the flag
            logger.info("Diffusion process was stopped by user")
            return

        # Wait for the process to finish
        await process.wait()
        
        # Final status update
        if process.returncode == 0:
            # Successful completion
            diffusion_status.update({
                "status": "Completed",
                "message": "Diffusion process completed successfully",
                "progress": 100
            })
            logger.info("Diffusion process completed successfully")
        else:
            # Error occurred
            diffusion_status.update({
                "status": "Failed",
                "message": "Diffusion process failed"
            })
            logger.error(f"Diffusion process failed with return code {process.returncode}")
    except Exception as e:
        logger.exception(f"Error in diffusion task: {e}")
        diffusion_status["status"] = "Failed"
        diffusion_status["message"] = str(e)
        diffusion_status["logs"].append({
            "type": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        })

@app.get("/diffusion-status/", summary="Get the status of the diffusion process")
async def get_diffusion_status():
    """
    Get the current status of the diffusion process.
    """
    # Get a stable copy of the current status
    current_status = diffusion_status.copy()
    
    # Make sure progress is present and is a number
    if "progress" not in current_status or current_status["progress"] is None:
        current_status["progress"] = 0
    
    # Ensure progress is an integer
    try:
        current_status["progress"] = int(current_status["progress"])
    except (ValueError, TypeError):
        current_status["progress"] = 0
    
    # Add a server timestamp to help track request timing
    current_status["timestamp"] = time.time()
    
    # Add logs to the response
    current_status["logs"] = diffusion_log_history[-100:] if diffusion_log_history else []
    
    # Add status info to logs to make sure it's surfaced in the UI
    status_message = f"Progress: {current_status['progress']}%, Status: {current_status.get('status', 'Unknown')}"
    logger.debug(f"Returning diffusion status: {status_message}")
    
    # Set response headers to prevent caching
    response = JSONResponse(content=current_status)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    
    return response

@app.get("/augmented-images/", summary="Get list of augmented images")
async def get_augmented_images(
    page: int = 1,
    page_size: int = 20,
    style: Optional[str] = None,
    request: Request = None  # Add request parameter to get base URL
):
    """
    Return a paginated list of augmented images.
    """
    try:
        # Get base URL for links
        base_url = str(request.base_url).rstrip('/')
        
        # Create thumbnail directory if it doesn't exist
        thumbnail_dir = os.path.join(AUGMENTED_IMAGES_DIR, "thumbnails")
        os.makedirs(thumbnail_dir, exist_ok=True)
        
        # Get all image files
        all_files = []
        for style_dir in os.listdir(AUGMENTED_IMAGES_DIR):
            style_path = os.path.join(AUGMENTED_IMAGES_DIR, style_dir)
            if os.path.isdir(style_path) and style_dir != "thumbnails" and (not style or style_dir == style):
                for filename in os.listdir(style_path):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                        file_path = os.path.join(style_path, filename)
                        if os.path.isfile(file_path):
                            # Create thumbnail if needed - use JPEG format for all thumbnails
                            # Generate a consistent thumbnail filename with .jpg extension
                            base_filename = os.path.splitext(filename)[0]
                            thumbnail_filename = f"{style_dir}_{base_filename}.jpg"
                            thumbnail_path = os.path.join(thumbnail_dir, thumbnail_filename)
                            if not os.path.exists(thumbnail_path):
                                try:
                                    with Image.open(file_path) as img:
                                        img.thumbnail((128, 128))
                                        # Save as JPEG with good quality
                                        img.convert("RGB").save(thumbnail_path, "JPEG", quality=85)
                                except Exception as e:
                                    logger.error(f"Error creating thumbnail for {filename}: {e}")
                            
                            all_files.append({
                                "style": style_dir,
                                "filename": filename,
                                "image_url": f"{base_url}/api/augmented-images/{style_dir}/{filename}",
                                "thumbnail_url": f"{base_url}/api/augmented-images/thumbnails/{thumbnail_filename}",
                                "file_size": os.path.getsize(file_path),
                                "file_modified_time": int(os.path.getmtime(file_path))
                            })
        
        # Sort by modified time
        all_files.sort(key=lambda x: x["file_modified_time"], reverse=True)
        
        # Calculate pagination
        total = len(all_files)
        start = (page - 1) * page_size
        end = start + page_size
        
        return {
            "images": all_files[start:end],
            "total": total,
            "page": page,
            "page_size": page_size
        }
    except Exception as e:
        logger.error(f"Error getting augmented images: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete-augmented-image/{style}/{filename}", summary="Delete an augmented image")
async def delete_augmented_image(style: str, filename: str):
    """
    Delete an augmented image.
    """
    try:
        file_path = os.path.join(AUGMENTED_IMAGES_DIR, style, filename)
        thumbnail_path = os.path.join(AUGMENTED_IMAGES_DIR, "thumbnails", f"{style}_{filename}")
        
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Deleted augmented image: {file_path}")
        
        if os.path.exists(thumbnail_path):
            os.remove(thumbnail_path)
            logger.info(f"Deleted thumbnail: {thumbnail_path}")
        
        return {"status": "Image deleted successfully"}
    except Exception as e:
        logger.error(f"Error deleting augmented image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download-augmented-images/", summary="Download all augmented images")
async def download_augmented_images():
    """
    Download all augmented images as a zip file.
    """
    try:
        zip_path = os.path.join(DATA_DIR, "all_augmented_images.zip")
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for style_dir in os.listdir(AUGMENTED_IMAGES_DIR):
                style_path = os.path.join(AUGMENTED_IMAGES_DIR, style_dir)
                if os.path.isdir(style_path) and style_dir != "thumbnails":
                    for filename in os.listdir(style_path):
                        file_path = os.path.join(style_path, filename)
                        if os.path.isfile(file_path):
                            zipf.write(file_path, arcname=os.path.join(style_dir, filename))
        
        return FileResponse(zip_path, filename="all_augmented_images.zip")
    except Exception as e:
        logger.error(f"Error downloading augmented images: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/download-selected-augmented-images/", summary="Download selected augmented images as a ZIP file")
async def download_selected_augmented_images(image_ids: List[str] = Form(...)):
    """
    Download selected augmented images as a ZIP file.
    The image_ids parameter should be a list of strings in the format "style/filename"
    """
    try:
        logger.info(f"Request to download {len(image_ids)} selected augmented images")
        zip_path = os.path.join(DATA_DIR, "selected_augmented_images.zip")
        
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for image_id in image_ids:
                try:
                    style, filename = image_id.split('/', 1)
                    file_path = os.path.join(AUGMENTED_IMAGES_DIR, style, filename)
                    
                    if os.path.isfile(file_path):
                        zipf.write(file_path, arcname=os.path.join(style, filename))
                        logger.info(f"Added {file_path} to ZIP")
                    else:
                        logger.warning(f"File not found: {file_path}")
                except Exception as e:
                    logger.error(f"Error processing image ID {image_id}: {e}")
        
        return FileResponse(zip_path, filename="selected_augmented_images.zip")
    except Exception as e:
        logger.error(f"Error creating ZIP for selected augmented images: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download-augmented-images-by-style/{style}", summary="Download augmented images by style")
async def download_augmented_images_by_style(style: str):
    """
    Download all augmented images for a specific style as a ZIP file.
    """
    try:
        style_dir = os.path.join(AUGMENTED_IMAGES_DIR, style)
        
        # Check if style directory exists
        if not os.path.isdir(style_dir):
            raise HTTPException(status_code=404, detail=f"Style directory not found: {style}")
            
        # Count number of images
        image_count = sum(1 for f in os.listdir(style_dir) 
                         if os.path.isfile(os.path.join(style_dir, f)) and 
                         f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')))
                         
        if image_count == 0:
            raise HTTPException(status_code=404, detail=f"No images found for style: {style}")
            
        logger.info(f"Preparing ZIP download for {image_count} images in style: {style}")
        
        zip_path = os.path.join(DATA_DIR, f"{style}_augmented_images.zip")
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for filename in os.listdir(style_dir):
                file_path = os.path.join(style_dir, filename)
                if os.path.isfile(file_path) and filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                    zipf.write(file_path, arcname=filename)
                    
        return FileResponse(zip_path, filename=f"{style}_augmented_images.zip")
    except HTTPException:
        raise  # Re-raise HTTP exceptions
    except Exception as e:
        logger.error(f"Error creating ZIP for style {style}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download-augmented-image/{style}/{filename}", summary="Download a specific augmented image")
async def download_augmented_image(style: str, filename: str, include_metadata: bool = False):
    """
    Download a specific augmented image by style and filename.
    Optionally include metadata about the image.
    """
    try:
        file_path = os.path.join(AUGMENTED_IMAGES_DIR, style, filename)
        
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail=f"Augmented image not found: {style}/{filename}")
            
        if not include_metadata:
            return FileResponse(file_path, filename=filename)
        
        # If metadata is requested, create a ZIP with the image and its metadata
        zip_path = os.path.join(DATA_DIR, f"{filename}_with_metadata.zip")
        
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            # Add the image
            zipf.write(file_path, arcname=filename)
            
            # Create and add metadata file
            metadata = {
                "style": style,
                "filename": filename,
                "original_filename": filename,  # This could be enhanced to track the original source
                "created_date": datetime.fromtimestamp(os.path.getctime(file_path)).isoformat(),
                "file_size": os.path.getsize(file_path),
                "diffusion_info": {
                    # Add diffusion parameters from the config if available
                    "model": "stable-diffusion-v1-5",  # Default value
                }
            }
            
            # Try to get style information from the configuration
            try:
                with open(os.path.join("config", "diffusion_config.yaml"), 'r') as f:
                    config = yaml.safe_load(f)
                    if config and "augmentation_styles" in config and style in config["augmentation_styles"]:
                        style_info = config["augmentation_styles"][style]
                        metadata["diffusion_info"]["prompt"] = style_info.get("prompt", "")
                        metadata["diffusion_info"]["negative_prompt"] = style_info.get("negative_prompt", "")
                        metadata["diffusion_info"]["controlnet_conditioning_scale"] = style_info.get("controlnet_conditioning_scale", [])
                    if config:
                        metadata["diffusion_info"]["base_model_id"] = config.get("base_model_id", "stable-diffusion-v1-5")
                        metadata["diffusion_info"]["strength"] = config.get("strength", 0.5)
                        metadata["diffusion_info"]["guidance_scale"] = config.get("guidance_scale", 10.0)
                        metadata["diffusion_info"]["steps"] = config.get("num_inference_steps", 100)
            except Exception as e:
                logger.warning(f"Error loading diffusion config for metadata: {e}")
            
            # Write metadata to a JSON file in the ZIP
            metadata_content = json.dumps(metadata, indent=2)
            zipf.writestr(f"{filename}_metadata.json", metadata_content)
            
        return FileResponse(zip_path, filename=f"{filename}_with_metadata.zip")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading augmented image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/augmented-images/{style}/{filename}", summary="Get an augmented image file with proper CORS headers")
async def get_augmented_image(style: str, filename: str):
    """
    Serve augmented image files with proper CORS headers.
    This endpoint is specifically for direct downloads from the frontend.
    """
    try:
        file_path = os.path.join(AUGMENTED_IMAGES_DIR, style, filename)
        
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail=f"Augmented image not found: {style}/{filename}")
            
        return FileResponse(
            file_path, 
            filename=filename,
            headers={
                "Access-Control-Allow-Origin": "*",  # Or your specific frontend origin
                "Content-Disposition": f"attachment; filename={filename}"
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving augmented image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/augmented-images/thumbnails/{thumbnail_name}", summary="Get an augmented image thumbnail with proper CORS headers")
async def get_augmented_image_thumbnail(thumbnail_name: str):
    """
    Serve augmented image thumbnails with proper CORS headers.
    This endpoint is specifically for browser display from the frontend.
    """
    try:
        # Ensure the thumbnail name has the .jpg extension
        if not thumbnail_name.lower().endswith('.jpg'):
            thumbnail_name = os.path.splitext(thumbnail_name)[0] + '.jpg'
            
        thumbnail_path = os.path.join(AUGMENTED_IMAGES_DIR, "thumbnails", thumbnail_name)
        
        if not os.path.exists(thumbnail_path):
            raise HTTPException(status_code=404, detail=f"Thumbnail not found: {thumbnail_name}")
            
        return FileResponse(
            thumbnail_path,
            headers={
                "Access-Control-Allow-Origin": "*",  # Or your specific frontend origin
                "Cache-Control": "public, max-age=3600"  # Cache thumbnails for an hour
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving thumbnail: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Root endpoint
@app.get("/", summary="API Root")
def read_root():
    """
    Root endpoint providing basic information about the API.
    """
    return {"message": "Welcome to the Satellite Image Preprocessor API"}

@app.post("/notify-completion/", summary="Notify frontend of preprocessing completion")
async def notify_completion():
    """
    Notify the frontend that preprocessing is completed.
    """
    try:
        # Return a response that includes a custom header to inform frontend
        # that preprocessing has been completed
        logger.info("Frontend notified of preprocessing completion.")
        response = JSONResponse(
            content={"status": "Preprocessing completed successfully."},
            headers={
                "X-Preprocessing-Complete": "true",
                "Access-Control-Expose-Headers": "X-Preprocessing-Complete"
            }
        )
        return response
    except Exception as e:
        logger.error(f"Error notifying frontend: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to send notification: {str(e)}")

@app.get("/preview-image/{filename}", summary="Get JPEG preview version of an image")
async def get_preview_image(filename: str, source: str = Query("original"), style: Optional[str] = None):
    """
    Serve a JPEG preview of any image, converting from TIFF if necessary.
    This is for browser display purposes where TIFF images can't be shown directly.
    The source parameter can be 'original', 'preprocessed', or 'augmented'.
    When source is 'augmented', the style parameter is required.
    """
    try:
        # Clean up old temporary files first (files older than 1 hour)
        cleanup_temp_files(TEMP_DIR)
        
        # Determine source directory based on parameter
        if source == "preprocessed":
            source_dir = TRANSFORMED_IMAGE_DIR
        elif source == "augmented":
            if not style:
                raise HTTPException(status_code=400, detail="Style parameter is required for augmented images")
            source_dir = os.path.join(AUGMENTED_IMAGES_DIR, style)
        else:
            source_dir = IMAGE_DIR
            
        file_path = os.path.join(source_dir, filename)
        
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail=f"Image not found: {filename}")
        
        # If it's already a JPEG or PNG, just serve it directly
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            return FileResponse(
                file_path,
                headers={"Access-Control-Allow-Origin": "*"}
            )
        
        # For TIFF or other formats, convert to JPEG
        try:
            with Image.open(file_path) as img:
                # Create a unique filename to prevent conflicts
                unique_id = int(time.time() * 1000)  # Milliseconds timestamp
                temp_filename = f"{os.path.splitext(filename)[0]}_{unique_id}.jpg"
                temp_jpg_path = os.path.join(TEMP_DIR, temp_filename)
                
                # Save as JPEG with good quality
                img.convert("RGB").save(temp_jpg_path, "JPEG", quality=90)
                
                # Return the temporary file
                return FileResponse(
                    temp_jpg_path,
                    headers={
                        "Access-Control-Allow-Origin": "*",
                        "Content-Disposition": f"inline; filename={os.path.splitext(filename)[0]}.jpg",
                        "Cache-Control": "max-age=3600"  # Cache for up to an hour
                    }
                )
        except Exception as e:
            logger.error(f"Error converting image to JPEG: {e}")
            raise HTTPException(status_code=500, detail=f"Error converting image: {str(e)}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving preview image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Add the stop diffusion endpoint after the run_diffusion endpoint
@app.post("/stop-diffusion/", summary="Stop the running diffusion process")
async def stop_diffusion():
    """
    Stop the currently running diffusion process.
    """
    global diffusion_stop_requested, diffusion_status
    
    # Check if a diffusion process is actually running
    if diffusion_status["status"] != "Running":
        return {"status": "not_running", "message": "No diffusion process is currently running"}
    
    # Set the stop flag
    diffusion_stop_requested = True
    
    # Update status to indicate stopping
    diffusion_status.update({
        "message": "Stopping diffusion process...",
        "stopping": True
    })
    
    # Add to log history
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    diffusion_log_history.append({
        "type": "info",
        "message": "User requested to stop the diffusion process",
        "timestamp": current_time
    })
    
    return {"status": "stopping", "message": "Stop request sent"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)