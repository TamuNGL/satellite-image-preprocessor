# Standard Library Imports
import os  # Operating system interface
import random  # Random operations
import logging  # Logging module
import shutil  # High-level file operations

# Third-Party Library Imports
import geopandas as gpd  # Geospatial data handling
import pandas as pd  # Data manipulation and analysis
import numpy as np  # Numerical operations
from PIL import Image, UnidentifiedImageError  # Image processing
import torch  # PyTorch library
from torch.utils.data import Dataset, DataLoader  # PyTorch Dataset and DataLoader classes
from torchvision import transforms  # Data transformations for deep learning
import torchvision.transforms.functional as F  # Functional interface for torchvision transforms
from torchvision.transforms import ToPILImage
import plotly.express as px  # Plotting library
import plotly.graph_objects as go  # Plotly graph objects for advanced plotting
from plotly.subplots import make_subplots  # Create subplot layouts in Plotly
import rasterio  # For working with geospatial rasters
from rasterio.transform import from_origin  # For creating geotransforms

# Custom Modules and Constants
from image_transformations import (
    RandomAffineFunctional,
    RandomResizedCropFunctional,
    adjust_bboxes,
    affine_bboxes,
    rotate_bboxes,
    resize_image_and_bboxes
)  # Custom image transformation functions
from constants import category_mapping  # Category mapping constants

# Configure logging for the application
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

class SatelliteImagePreprocessor:
    def __init__(
        self,
        geojson_path,
        image_dir,
        category_mapping,
        transformations,
        crop_size=None,
        enable_cropping=False,
        crop_image_dir=None,
        save_dir=None,
        batch_size=32,
        mean=None,
        std=None,
        use_normalization=False,
        use_category_mapping=False
    ):
        # Initialize the preprocessor with various settings and paths
        logging.info("Initializing SatelliteImagePreprocessor")
        
        # Dataset attributes
        self.geojson_path = geojson_path
        self.image_dir = image_dir
        self.gdf = None
        self.dataset = None
        self.dataloader = None
        self.category_mapping = category_mapping
        self.use_category_mapping = use_category_mapping
        
        # Transformation attributes
        self.transformations = transformations
        self.mean = mean
        self.std = std
        self.use_normalization = use_normalization
        
        # Cropping attributes
        self.enable_cropping = enable_cropping
        self.crop_size = crop_size or (512, 512)
        self.crop_image_dir = crop_image_dir or os.path.join(os.path.dirname(image_dir), "cropped")
        
        # Other attributes
        self.batch_size = batch_size
        self.save_dir = save_dir or os.path.join(os.path.dirname(image_dir), "transformed")
        self.image_crs = None
        self.image_transform = None
        
        logging.info("SatelliteImagePreprocessor initialized")

    def load_dataset(self):
        # Load the dataset from the geojson file
        logging.info("Loading dataset from %s", self.geojson_path)
        try:
            self.gdf = gpd.read_file(self.geojson_path)
            logging.info("Dataset loaded successfully with %d records", len(self.gdf))
        except Exception as e:
            logging.error("Error loading dataset: %s", e)
            raise
        return self

    def clean_data(self):
        # Clean the data by removing rows with missing values
        logging.info("Cleaning data, removing rows with missing values")
        initial_count = len(self.gdf)
        self.gdf = self.gdf.dropna(subset=["bounds_imcoords", "cat_id", "image_id"])
        self.gdf = self.gdf[(self.gdf.type_id != 75) & (self.gdf.type_id != 82)]

        logging.info(
            "Data cleaned, %d records remaining from %d", len(self.gdf), initial_count
        )
        return self

    def extract_bounding_boxes(self):
        # Extract bounding box coordinates from the 'bounds_imcoords' column
        logging.info("Extracting bounding boxes")

        def extract_bounding_box(bounds_imcoords):
            coords = list(map(float, bounds_imcoords.split(",")))
            return pd.Series(
                {
                    "xmin": coords[0],
                    "ymin": coords[1],
                    "xmax": coords[2],
                    "ymax": coords[3],
                }
            )

        self.gdf[["xmin", "ymin", "xmax", "ymax"]] = self.gdf["bounds_imcoords"].apply(
            extract_bounding_box
        )
        logging.info("Bounding boxes extracted")
        return self

    def categorize_objects(self, use_mapping=True):
        # Categorize objects based on the category mapping
        logging.info("Categorizing objects")
        # If use_mapping is True, map type_id to class_name using category_mapping
        # Otherwise, ensure class_name exists but don't override existing values
        if use_mapping:
            logging.info("Using category mapping to determine class names")
            self.gdf["class_name"] = self.gdf["type_id"].map(self.category_mapping)
        else:
            logging.info("Preserving original class names")
            # If class_name doesn't exist, create it from type_id as fallback
            if "class_name" not in self.gdf.columns:
                logging.info("class_name column not found, creating from type_id as fallback")
                self.gdf["class_name"] = self.gdf["type_id"].astype(str)
        
        logging.info("Objects categorized")
        return self

    def load_image(self, image_id, image_dir=None):
        logging.info("Loading image with ID %s", image_id)
        image_path = os.path.join(image_dir if image_dir else self.image_dir, f"{image_id}")
        try:
            # Try to open as a geospatial image with rasterio first to get CRS info
            try:
                with rasterio.open(image_path) as src:
                    self.image_crs = src.crs
                    self.image_transform = src.transform
                    image_array = src.read()
                    # Convert to PIL Image
                    if image_array.shape[0] == 1:  # Single band
                        image = Image.fromarray(image_array[0], mode='L')
                    else:  # RGB or other multi-band
                        # Rearrange from (bands, height, width) to (height, width, bands)
                        image_array = np.transpose(image_array, (1, 2, 0))
                        # Handle case where there are more than 3 bands
                        if image_array.shape[2] > 3:
                            image_array = image_array[:, :, :3]
                        image = Image.fromarray(image_array, mode='RGB')
            except rasterio.errors.RasterioIOError:
                # Fall back to PIL if not a georeferenced image
                image = Image.open(image_path)
                self.image_crs = None
                self.image_transform = None
                
            logging.info("Image %s loaded with size %s", image_id, image.size)
        except FileNotFoundError:
            logging.error("Image %s not found in directory %s", image_id, self.image_dir)
            raise
        except UnidentifiedImageError:
            logging.error("Image %s is not a valid image file", image_id)
            raise
        return image

    def plot_image_with_boxes(self, image, bboxes, image_id, figsize=(16, 16)):
        # Plot an image with its bounding boxes
        logging.info("Plotting image with bounding boxes")
        fig = px.imshow(image)

        shapes = []
        annotations = []

        for _, bbox in bboxes.iterrows():
            category = bbox["class_name"]
            shapes.append(
                dict(
                    type="rect",
                    x0=bbox["xmin"],
                    y0=bbox["ymin"],
                    x1=bbox["xmax"],
                    y1=bbox["ymax"],
                    line=dict(color="White", width=2),
                )
            )
            annotations.append(
                dict(
                    x=bbox["xmin"],
                    y=bbox["ymin"],
                    text=category,
                    showarrow=False,
                    font=dict(color="White"),
                    bgcolor="rgba(0, 0, 0, 0.4)",
                )
            )

        fig.update_layout(
            title=f"Image ID: {image_id}",
            margin=dict(l=0, r=0, t=40, b=0),
            width=1400,
            height=1400,
            template="plotly_dark",
        )

        fig.update_layout(shapes=shapes, annotations=annotations)

        # Add toggle button for bounding boxes and annotations
        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="right",
                    buttons=list(
                        [
                            dict(
                                args=[{"shapes": [], "annotations": []}],
                                label="Hide Bounding Boxes",
                                method="relayout",
                            ),
                            dict(
                                args=[{"shapes": shapes, "annotations": annotations}],
                                label="Show Bounding Boxes",
                                method="relayout",
                            ),
                        ]
                    ),
                    pad={"r": 10, "t": 10},
                    showactive=False,
                    x=0.4,
                    xanchor="left",
                    y=1.15,
                    yanchor="top",
                )
            ]
        )

        logging.info("Image plotted successfully")
        return fig

    def visualize_sample(self, sample_image_id):
        # Visualize a sample image with its bounding boxes
        logging.info("Visualizing sample image with ID %s", sample_image_id)
        try:
            sample_image = self.load_image(sample_image_id)
            sample_bboxes = self.gdf[self.gdf["image_id"] == sample_image_id]
            return self.plot_image_with_boxes(
                sample_image, sample_bboxes, sample_image_id
            )
        except Exception as e:
            logging.error("Error visualizing sample: %s", e)
            raise

    def crop_and_update(self):
        # Crop images and update the GeoDataFrame with new bounding boxes
        if not self.enable_cropping:
            logging.info("Cropping is disabled, skipping cropping process")
            return self

        logging.info(f"Starting image cropping process with crop size {self.crop_size}")
        new_records = []
        crop_width, crop_height = self.crop_size
        
        # Tracking stats for debugging
        total_possible_crops = 0
        total_crops_created = 0
        total_bboxes_original = 0
        total_bboxes_new = 0

        # Create the directory for cropped images if it doesn't exist
        os.makedirs(self.crop_image_dir, exist_ok=True)
        logging.info(f"Created/ensured crop image directory: {self.crop_image_dir}")

        # Group the dataframe by image_id
        grouped_gdf = self.gdf.groupby("image_id")
        logging.info(f"Processing {len(grouped_gdf)} unique images for cropping")

        for image_id, group in grouped_gdf:
            try:
                # Load image and get CRS info
                image = self.load_image(image_id)
                img_width, img_height = image.size
                original_crs = self.image_crs
                original_transform = self.image_transform
                
                # Count bounding boxes in the original image
                total_bboxes_original += len(group)
                
                # Calculate how many crops this image would produce in a grid
                num_crops_x = (img_width + crop_width - 1) // crop_width  # Ceiling division
                num_crops_y = (img_height + crop_height - 1) // crop_height  # Ceiling division
                total_possible_crops += num_crops_x * num_crops_y
                image_crops_created = 0
                
                logging.info(f"Image {image_id} ({img_width}x{img_height}) would create {num_crops_x}x{num_crops_y}={num_crops_x * num_crops_y} crops in a grid")

                for i in range(0, img_width, crop_width):
                    for j in range(0, img_height, crop_height):
                        crop_box = (
                            i,
                            j,
                            min(i + crop_width, img_width),
                            min(j + crop_height, img_height),
                        )
                        cropped_image = image.crop(crop_box)

                        # Check if this crop contains any objects
                        any_objects_in_crop = False
                        for idx, row in group.iterrows():
                            x_min = row["xmin"]
                            y_min = row["ymin"]
                            x_max = row["xmax"]
                            y_max = row["ymax"]
                            
                            # Check if the bounding box intersects with the crop box
                            if not (
                                x_max < crop_box[0]
                                or x_min > crop_box[2]
                                or y_max < crop_box[1]
                                or y_min > crop_box[3]
                            ):
                                any_objects_in_crop = True
                                break
                                
                        # Only create crops that contain objects
                        if any_objects_in_crop:
                            crop_image_id = f"{os.path.splitext(image_id)[0]}_crop_{i}_{j}.tif"
                            crop_image_path = os.path.join(
                                self.crop_image_dir, crop_image_id
                            )
                            
                            # Save with geospatial metadata if original had CRS
                            if original_crs and original_transform:
                                # Convert PIL image to numpy array
                                img_array = np.array(cropped_image)
                                
                                # Update transform for the cropped portion
                                # Calculate new geotransform based on the crop coordinates
                                if len(img_array.shape) == 2:  # Grayscale
                                    height, width = img_array.shape
                                    img_array = img_array.reshape(height, width, 1)
                                
                                # Convert to bands-first format for rasterio
                                img_array = np.transpose(img_array, (2, 0, 1))
                                
                                # Calculate new origin based on crop
                                new_transform = rasterio.Affine(
                                    original_transform.a,
                                    original_transform.b,
                                    original_transform.c + original_transform.a * i,
                                    original_transform.d,
                                    original_transform.e,
                                    original_transform.f + original_transform.e * j
                                )
                                
                                # Write as GeoTIFF with original CRS
                                with rasterio.open(
                                    crop_image_path,
                                    'w',
                                    driver='GTiff',
                                    height=cropped_image.height,
                                    width=cropped_image.width,
                                    count=img_array.shape[0],
                                    dtype=img_array.dtype,
                                    crs=original_crs,
                                    transform=new_transform,
                                ) as dst:
                                    dst.write(img_array)
                            else:
                                # Save as regular image if no CRS info available
                                cropped_image.save(crop_image_path)
                                
                            total_crops_created += 1
                            image_crops_created += 1

                            # Process the bounding boxes for this crop
                            for idx, row in group.iterrows():
                                x_min = row["xmin"]
                                y_min = row["ymin"]
                                x_max = row["xmax"]
                                y_max = row["ymax"]

                                # Check if the bounding box of the object intersects with the crop box
                                if not (
                                    x_max < crop_box[0]
                                    or x_min > crop_box[2]
                                    or y_max < crop_box[1]
                                    or y_min > crop_box[3]
                                ):
                                    new_x_min = max(x_min, crop_box[0]) - crop_box[0]
                                    new_y_min = max(y_min, crop_box[1]) - crop_box[1]
                                    new_x_max = min(x_max, crop_box[2]) - crop_box[0]
                                    new_y_max = min(y_max, crop_box[3]) - crop_box[1]

                                    new_bbox = {
                                        "type": "Feature",
                                        "properties": {
                                            "bounds_imcoords": ",".join(
                                                map(
                                                    str,
                                                    [
                                                        new_x_min,
                                                        new_y_min,
                                                        new_x_max,
                                                        new_y_max,
                                                    ],
                                                )
                                            ),
                                            "edited_by": row.get("edited_by", ""),
                                            "cat_id": row["cat_id"],
                                            "class_name": row["class_name"],
                                            "type_id": row["type_id"],
                                            "ingest_time": row.get("ingest_time", ""),
                                            "index_right": row.get("index_right", 0),
                                            "image_id": crop_image_id,
                                            "point_geom": row.get("point_geom", ""),
                                            "feature_id": row.get("feature_id", 0),
                                            "grid_file": row.get("grid_file", ""),
                                        },
                                        "geometry": row["geometry"].__geo_interface__,
                                    }
                                    new_records.append(new_bbox)
                                    total_bboxes_new += 1
                
                logging.info(f"Created {image_crops_created} crops for image {image_id} (out of {num_crops_x * num_crops_y} possible)")

            except Exception as e:
                logging.error("Error cropping image %s: %s", image_id, e)
                continue

        new_gdf = gpd.GeoDataFrame.from_features(new_records)
        logging.info(
            f"Cropping summary: Created {total_crops_created} crops out of {total_possible_crops} possible (Ratio: {total_crops_created/total_possible_crops:.2f})"
        )
        logging.info(
            f"Bounding boxes: Original: {total_bboxes_original}, New: {total_bboxes_new} (some objects may appear in multiple crops)"
        )
        logging.info(
            f"On average, each crop contains {total_bboxes_new/total_crops_created:.2f} objects"
        )

        base_name, ext = os.path.splitext(self.geojson_path)
        updated_geojson_path = f"{base_name}_cropped{ext}"
        
        # Preserve original CRS from self.gdf instead of hardcoding
        if self.gdf.crs:
            new_gdf = new_gdf.set_crs(self.gdf.crs)
        else:
            new_gdf = new_gdf.set_crs("urn:ogc:def:crs:OGC:1.3:CRS84")  # Default only if no CRS defined
            
        new_gdf.to_file(updated_geojson_path, driver="GeoJSON")
        logging.info("Updated GeoDataFrame saved to %s", updated_geojson_path)

        self.gdf = new_gdf
        
        return self

    def prepare_dataset(self):
        # Prepare the dataset for PyTorch DataLoader
        logging.info("Preparing dataset for PyTorch DataLoader")

        if self.gdf is None:
            logging.error("GeoDataFrame (self.gdf) is not loaded. Ensure that load_dataset() is called before prepare_dataset().")
            raise ValueError("GeoDataFrame (self.gdf) is not loaded. Call load_dataset() and other preprocessing methods before prepare_dataset().")

        # Ensure bounding box columns exist; if not, extract them.
        if not {'xmin', 'ymin', 'xmax', 'ymax'}.issubset(set(self.gdf.columns)):
            logging.info("Bounding box columns missing from GeoDataFrame. Extracting bounding boxes...")
            self.extract_bounding_boxes()

        class SatelliteDataset(Dataset):
            def __init__(
                self,
                gdf,
                image_dir,
                transformations=None,
                load_image_func=None,
                mean=None,
                std=None,
                use_normalization=False,
                save_dir=None,
                enable_cropping=self.enable_cropping,
                crop_image_dir=self.crop_image_dir,
            ):
                self.gdf = gdf
                self.image_dir = image_dir
                self.transformations = transformations
                self.load_image = load_image_func
                self.save_dir = save_dir
                self.to_tensor = transforms.ToTensor()
                self.mean = mean
                self.std = std
                self.enable_cropping = enable_cropping
                self.crop_image_dir = crop_image_dir

                self.use_normalization = use_normalization
                if self.use_normalization and mean and std:
                    self.normalize = transforms.Normalize(mean=self.mean, std=self.std)
                

            def compute_mean_std(self):
                logging.info("Calculating mean and standard deviation for normalization.")
                
                # Initialize accumulators for the sum and sum of squares of pixel values
                pixel_sum = torch.zeros(3)
                pixel_squared_sum = torch.zeros(3)
                num_pixels = 0
                
                for idx in range(len(self.gdf["image_id"].unique())):
                    image, _, _, _ = self.__getitem__(idx)
                    
                    # Get image as tensor (C, H, W)
                    if not isinstance(image, torch.Tensor):
                        image = self.to_tensor(image)
                    
                    # Accumulate sum of pixel values for each channel
                    pixel_sum += image.sum([1, 2])
                    pixel_squared_sum += (image ** 2).sum([1, 2])
                    num_pixels += image.shape[1] * image.shape[2]
                
                # Compute mean and standard deviation
                mean = pixel_sum / num_pixels
                std = torch.sqrt(pixel_squared_sum / num_pixels - mean ** 2)
                
                logging.info(f"Computed mean: {mean}, std: {std}")
                
                # Store computed mean and std for normalization
                self.mean = mean
                self.std = std
                return mean, std
    

            def __len__(self):
                return len(self.gdf["image_id"].unique())

            def __getitem__(self, idx):
                image_id = self.gdf["image_id"].unique()[idx]
                try:
                    # Log the source directory
                    source_dir = self.crop_image_dir if self.enable_cropping else self.image_dir
                    logging.info(f"Loading image {image_id} from {'cropped images' if self.enable_cropping else 'original images'} directory")
                    
                    image = self.load_image(image_id, source_dir)
                    image_id_gdf = self.gdf[self.gdf["image_id"] == image_id].copy()
                    bboxes = image_id_gdf[["xmin", "ymin", "xmax", "ymax"]].values
                    type_ids = image_id_gdf["type_id"].values

                    if self.transformations:
                        image, bboxes = self.apply_transforms(image, bboxes)
                    if not isinstance(image, torch.Tensor):
                        image = self.to_tensor(image)
                    
                    if self.use_normalization and self.mean is not None and self.std is not None:
                        image = transforms.Normalize(mean=self.mean, std=self.std)(image)

                    bboxes = torch.tensor(bboxes, dtype=torch.float32)
                    return image, bboxes, type_ids, image_id
                except FileNotFoundError:
                    logging.error("Image %s not found, skipping.", image_id)
                    return None
                except Exception as e:
                    logging.error("Error loading item at index %d: %s", idx, e)
                    return None

            def apply_transforms(self, image, bboxes):
                # Applying the same transformations to images and bounding boxes
                for t in self.transformations.transforms:
                    if isinstance(t, transforms.Resize):
                        logging.info(f"Applying resize transformation to image with original size {image.size} to target size {t.size}")
                        image, bboxes = resize_image_and_bboxes(image, bboxes, t.size)
                        to_pil = ToPILImage()
                        image = to_pil(image)
                        logging.info(f"Image resized to {image.size}")
                    elif isinstance(t, transforms.RandomHorizontalFlip):
                        if np.random.rand() < t.p: # Single probability check
                            image = F.hflip(image) # Apply functional flip to image
                            # Update bboxes based on image size (unchanged by hflip)
                            bboxes[:, [0, 2]] = image.size[0] - bboxes[:, [2, 0]]
                    elif isinstance(t, transforms.RandomVerticalFlip):
                        if np.random.rand() < t.p: # Single probability check
                            image = F.vflip(image) # Apply functional flip to image
                            # Update bboxes based on image size (unchanged by vflip)
                            bboxes[:, [1, 3]] = image.size[1] - bboxes[:, [3, 1]]
                    elif isinstance(t, transforms.ColorJitter):
                        if hasattr(t, 'p'):
                            if np.random.rand() < t.p:
                                image = t(image)
                        else:
                            image = t(image)
                    elif isinstance(t, transforms.RandomRotation):
                        # Don't generate a new random angle - get the exact angle that the transform would use
                        # This ensures consistency between image and bbox rotations
                        if isinstance(t.degrees, (list, tuple)):
                            # Get the degree range
                            degree_min, degree_max = t.degrees
                        else:
                            # Single degree value specifies the max range (-degrees, +degrees)
                            degree_min, degree_max = -t.degrees, t.degrees
                            
                        # Use the same seed for reproducibility
                        torch_rng_state = torch.get_rng_state()
                        np_rng_state = np.random.get_state()
                        random_rng_state = random.getstate()
                        
                        # Get the exact random angle that would be used
                        angle = float(torch.empty(1).uniform_(float(degree_min), float(degree_max)).item())
                        
                        # Log for debugging
                        logging.info(f"RandomRotation degrees range: {degree_min} to {degree_max}")
                        logging.info(f"Selected rotation angle: {angle:.2f} degrees")
                        logging.info(f"Image size before rotation: {image.size}")
                        
                        # Check if we should apply the transform based on probability
                        if hasattr(t, 'p'):
                            prob = np.random.rand()
                            apply_transform = prob < t.p
                            logging.info(f"Probability check: {prob:.4f} < {t.p:.4f} = {apply_transform}")
                        else:
                            apply_transform = True
                            logging.info("Applying rotation without probability check")
                        
                        if apply_transform:
                            # Get the exact same parameters the transform would use
                            interpolation = t.interpolation
                            expand = t.expand
                            center = t.center
                            fill = t.fill
                            
                            # Log original bounding boxes
                            for i, bbox in enumerate(bboxes):
                                logging.info(f"Original bbox {i}: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
                            
                            # Store original image size
                            original_size = image.size
                            
                            # Apply rotation with exactly the same parameters
                            image = F.rotate(
                                image, 
                                angle, 
                                interpolation=interpolation,
                                expand=expand,
                                center=center,
                                fill=fill
                            )
                            
                            logging.info(f"Image size after rotation: {image.size}")
                            
                            # Rotate bounding boxes with the exact same angle and parameters
                            bboxes = rotate_bboxes(
                                bboxes, 
                                angle, 
                                original_size, 
                                center=center, 
                                expand=expand
                            )
                            
                            # Log transformed bounding boxes
                            for i, bbox in enumerate(bboxes):
                                logging.info(f"Rotated bbox {i}: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
                            
                            # Restore RNG states to maintain consistency with other transforms
                            torch.set_rng_state(torch_rng_state)
                            np.random.set_state(np_rng_state)
                            random.setstate(random_rng_state)
                    elif isinstance(t, RandomResizedCropFunctional):
                        # Apply Random Resized Crop to crop and resize to configured size, updating bboxes
                        # Backup RNG states
                        torch_rng_state = torch.get_rng_state()
                        np_rng_state = np.random.get_state()
                        random_rng_state = random.getstate()
                        # Determine whether to apply based on probability
                        if hasattr(t, 'p'):
                            prob = np.random.rand()
                            apply_transform = (prob < t.p)
                            logging.info(f"RandomResizedCrop probability check: {prob:.4f} < {t.p} -> {apply_transform}")
                        else:
                            apply_transform = True
                        if apply_transform:
                            # Store original resolution
                            original_size = image.size  # (width, height)
                            # Perform crop and dynamic resize according to RandomResizedCropFunctional.__call__
                            image, i, j, h, w = t(image)
                            new_size = image.size  # dynamic (width, height)
                            logging.info(f"RandomResizedCrop applied: output size={new_size}, crop params top={i}, left={j}, height={h}, width={w}")
                            # Adjust bounding boxes to the resized output size
                            bboxes = adjust_bboxes(bboxes, i, j, h, w, new_size, original_size)
                        # Restore RNG states
                        torch.set_rng_state(torch_rng_state)
                        np.random.set_state(np_rng_state)
                        random.setstate(random_rng_state)
                    elif isinstance(t, RandomAffineFunctional):
                        # Backup RNG states for consistency
                        torch_rng_state = torch.get_rng_state()
                        np_rng_state = np.random.get_state()
                        random_rng_state = random.getstate()
                        
                        # Determine whether to apply based on probability
                        if hasattr(t, 'p'):
                            prob = np.random.rand()
                            apply_transform = (prob < t.p)
                            logging.info(f"RandomAffine probability check: {prob:.4f} < {t.p} -> {apply_transform}")
                        else:
                            apply_transform = True
                            logging.info("Applying RandomAffine without probability check")
                        
                        if apply_transform:
                            # Store original image size
                            original_size = image.size  # (width, height)
                            
                            # Get transformation parameters
                            params = t.get_params(image)
                            angle, translate, scale, shear = params
                            
                            logging.info(f"RandomAffine params: angle={angle:.2f}°, translate=({translate[0]:.1f}, {translate[1]:.1f}), scale={scale:.3f}, shear=({shear[0]:.2f}°, {shear[1]:.2f}°)")
                            logging.info(f"Image size before affine: {original_size}")
                            
                            # Log original bounding boxes
                            for i, bbox in enumerate(bboxes):
                                logging.info(f"Original bbox {i}: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
                            
                            # Apply affine transformation to image
                            image = F.affine(image, *params)
                            logging.info(f"Image size after affine: {image.size}")
                            
                            # Apply the same transformation to bounding boxes
                            bboxes = affine_bboxes(bboxes, params, original_size)
                            
                            # Log transformed bounding boxes
                            for i, bbox in enumerate(bboxes):
                                logging.info(f"Transformed bbox {i}: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
                        
                        # Restore RNG states
                        torch.set_rng_state(torch_rng_state)
                        np.random.set_state(np_rng_state)
                        random.setstate(random_rng_state)
                    elif isinstance(t, transforms.RandomGrayscale):
                        if np.random.rand() < t.p:
                            image = t(image)
                    elif isinstance(t, transforms.GaussianBlur):
                        if hasattr(t, 'p'):
                            prob = np.random.rand()
                            if prob < t.p:
                                logging.info(f"Applying GaussianBlur with kernel_size={t.kernel_size}, sigma={t.sigma}, probability={prob:.3f} < {t.p}")
                                image = t(image)
                            else:
                                logging.info(f"Skipping GaussianBlur (probability check failed: {prob:.3f} >= {t.p})")
                        else:
                            logging.info(f"Applying GaussianBlur with kernel_size={t.kernel_size}, sigma={t.sigma} (no probability check)")
                            image = t(image)

                return image, bboxes

            def visualize_transformations(self, num_images=5):
                """
                Visualize examples of transformations with original and transformed images side by side.

                Args:
                    num_images (int): Number of images to display.

                Returns:
                    fig: Plotly figure with original and transformed images.
                """
                num_rows = min(num_images, len(self))

                # Placeholder for subplot titles
                subplot_titles = []

                # Collect image IDs first to create titles
                image_ids = []
                for i in range(num_rows):
                    idx = np.random.randint(0, len(self.gdf["image_id"].unique()))
                    _, _, _, image_id = self.__getitem__(idx)
                    image_ids.append(image_id)
                    subplot_titles.extend(
                        [f"Original - {image_id}", f"Transformed - {image_id}"]
                    )

                fig = make_subplots(
                    rows=num_rows,
                    cols=2,
                    subplot_titles=subplot_titles,
                    horizontal_spacing=0.02,
                    vertical_spacing=0.04,
                )

                for i in range(num_rows):
                    idx = np.random.randint(0, len(self.gdf["image_id"].unique()))
                    image, bboxes, type_ids, image_id = self.__getitem__(idx)
                    original_image = self.load_image(image_id)

                    # Plot original image with bounding boxes
                    fig.add_trace(go.Image(z=original_image), row=i + 1, col=1)
                    original_bboxes = self.gdf[self.gdf["image_id"] == image_id][
                        ["xmin", "ymin", "xmax", "ymax", "class_name"]
                    ].values
                    for bbox in original_bboxes:
                        fig.add_shape(
                            type="rect",
                            x0=bbox[0],
                            y0=bbox[1],
                            x1=bbox[2],
                            y1=bbox[3],
                            line=dict(color="white"),
                            row=i + 1,
                            col=1,
                        )
                        fig.add_annotation(
                            x=bbox[0],
                            y=bbox[1],
                            text=bbox[4],
                            showarrow=False,
                            font=dict(color="white", size=10),
                            bgcolor="rgba(0, 0, 0, 0.4)",
                            row=i + 1,
                            col=1,
                        )

                    # Plot transformed image with bounding boxes
                    image_np = transforms.ToPILImage()(image)
                    fig.add_trace(go.Image(z=image_np), row=i + 1, col=2)
                    for bbox, type_id in zip(bboxes, type_ids):
                        fig.add_shape(
                            type="rect",
                            x0=bbox[0],
                            y0=bbox[1],
                            x1=bbox[2],
                            y1=bbox[3],
                            line=dict(color="white"),
                            row=i + 1,
                            col=2,
                        )
                        fig.add_annotation(
                            x=bbox[0],
                            y=bbox[1],
                            text=self.category_mapping.get(type_id, "Unknown"),
                            showarrow=False,
                            font=dict(color="white", size=10),
                            bgcolor="rgba(0, 0, 0, 0.4)",
                            row=i + 1,
                            col=2,
                        )

                # Add toggle button for bounding boxes and annotations
                fig.update_layout(
                    updatemenus=[
                        dict(
                            type="buttons",
                            direction="right",
                            buttons=list(
                                [
                                    dict(
                                        args=[{"shapes": [], "annotations": []}],
                                        label="Hide Bounding Boxes",
                                        method="relayout",
                                    ),
                                    dict(
                                        args=[
                                            {
                                                "shapes": fig.layout.shapes,
                                                "annotations": fig.layout.annotations,
                                            }
                                        ],
                                        label="Show Bounding Boxes",
                                        method="relayout",
                                    ),
                                ]
                            ),
                            pad={"r": 10, "t": 10},
                            showactive=False,
                            x=0.35,
                            xanchor="left",
                            y=1.05,
                            yanchor="top",
                        )
                    ]
                )

                fig.update_layout(
                    height=500 * num_rows,
                    width=1400,
                    title_text="Original and Transformed Images",
                    template="plotly_dark",
                )
                return fig

        
        self.dataset = SatelliteDataset(
            self.gdf,
            self.image_dir,
            self.transformations,
            self.load_image,
            self.mean, 
            self.std,   
            self.use_normalization,
            self.save_dir,
        )

        if self.use_normalization and (self.mean is None or self.std is None):
            # Calculate mean and std if not provided
            self.dataset.compute_mean_std()
            

        return self.dataset

    def save_preprocessed_images(self):
        logging.info("Saving preprocessed images to %s", self.save_dir)
        if not self.save_dir:
            logging.error("Save directory not specified.")
            return

        os.makedirs(self.save_dir, exist_ok=True)
        for idx in range(len(self.dataset)):
            try:
                result = self.dataset[idx]
                if result is None:
                    continue
                image, bboxes, type_ids, image_id = result
                
                # Convert PyTorch tensor to numpy array
                image_np = transforms.ToPILImage()(image)
                
                # Get original image to access CRS information
                try:
                    # Get the original image path
                    orig_image_dir = self.crop_image_dir if self.enable_cropping else self.image_dir
                    orig_image_path = os.path.join(orig_image_dir, image_id)
                    
                    # Try to get CRS information
                    with rasterio.open(orig_image_path) as src:
                        original_crs = src.crs
                        original_transform = src.transform
                        
                    # Save with geospatial metadata
                    image_path = os.path.join(self.save_dir, f"preprocessed_{image_id}")
                    img_array = np.array(image_np)
                    
                    # Handle different image formats
                    if len(img_array.shape) == 2:  # Grayscale
                        channels = 1
                        img_array = img_array.reshape(img_array.shape[0], img_array.shape[1], 1)
                    else:  # RGB or RGBA
                        channels = img_array.shape[2]
                    
                    # Convert to bands-first format for rasterio
                    img_array = np.transpose(img_array, (2, 0, 1))
                    
                    # Write as GeoTIFF with original CRS
                    with rasterio.open(
                        image_path,
                        'w',
                        driver='GTiff',
                        height=img_array.shape[1],
                        width=img_array.shape[2],
                        count=channels,
                        dtype=img_array.dtype,
                        crs=original_crs,
                        transform=original_transform,
                    ) as dst:
                        dst.write(img_array)
                    
                except Exception as e:
                    # If can't get CRS or save with rasterio, fall back to PIL
                    logging.warning(f"Could not preserve CRS for {image_id}: {e}. Falling back to regular image save.")
                    image_path = os.path.join(self.save_dir, f"preprocessed_{image_id}")
                    image_np.save(image_path)
                
                logging.info("Saved preprocessed image %s", image_path)
            except Exception as e:
                logging.error("Error saving preprocessed image: %s", e)

    def visualize_transformed_images(self, num_images=5):
        # Visualize a number of transformed images
        if not self.dataset:
            self.prepare_dataset()
        return self.dataset.visualize_transformations(num_images)

    def create_dataloader(self):
        # Create a DataLoader for the dataset using the instance's batch_size
        logging.info("Creating DataLoader with batch size %d", self.batch_size)
        if not self.dataset:
            self.prepare_dataset()
        self.dataloader = DataLoader(
            self.dataset, batch_size=self.batch_size, shuffle=True, collate_fn=self.collate_fn
        )
        logging.info("DataLoader created successfully")
        return self.dataloader

    def collate_fn(self, batch):
        """
        Custom collate function that resizes images and bounding boxes to the target size.

        Args:
            batch: The batch of images, bboxes, etc.

        Returns:
            resized_images (Tensor): Stacked batch of resized images.
            resized_bboxes (list): List of resized bounding boxes.
        """

        images, bboxes, type_ids, image_ids = zip(*batch)
        images = torch.stack(images, dim=0)
        return images, bboxes

    def save_transformed_data(self):
        logging.info("Saving transformed data to %s", self.save_dir)
        if not self.save_dir:
            logging.error("Save directory not specified.")
            return

        num_saved = 0
        num_skipped = 0
        removed_reason_counts = {
            "outside_image": 0,
            "invalid_dimensions": 0,
            "marked_by_transform": 0
        }
        transformed_bboxes = []
        
        # Dictionary to keep track of min/max bounds for each image
        image_dimensions = {}
        
        # First pass: find image dimensions
        for idx in range(len(self.dataset)):
            try:
                image, _, _, image_id = self.dataset[idx]
                # Convert to PIL and get dimensions
                image_np = transforms.ToPILImage()(image)
                image_dimensions[image_id] = image_np.size
                logging.info(f"Image {image_id} dimensions: {image_np.size}")
            except Exception as e:
                logging.error(f"Error getting dimensions for image {idx}: {e}")
                
        # Second pass: process bounding boxes with correct image dimensions
        for idx in range(len(self.dataset)):
            try:
                image, bboxes, type_ids, image_id = self.dataset[idx]
                records = self.gdf[self.gdf["image_id"] == image_id]
                
                if image_id not in image_dimensions:
                    logging.error(f"Missing dimensions for image {image_id}, skipping")
                    continue
                    
                image_width, image_height = image_dimensions[image_id]
                
                logging.info(f"Processing image {image_id} with size {image_width}x{image_height}")
                logging.info(f"Found {len(bboxes)} bboxes for {len(records)} records")
                
                # Check if we have mismatched counts
                if len(bboxes) != len(records):
                    logging.warning(f"Mismatch between records ({len(records)}) and transformed bboxes ({len(bboxes)})")
                
                image_boxes_saved = 0
                image_boxes_skipped = 0
                
                # Iterate together over records and transformed boxes
                for ((_, row), bbox, type_id) in zip(records.iterrows(), bboxes.numpy(), type_ids):
                    # Access original coordinates for logging
                    original_bbox_str = row.get("bounds_imcoords", "")
                    
                    # Validate bounding box is within image boundaries
                    x_min, y_min, x_max, y_max = bbox
                    
                    # Log the bbox before validation
                    logging.info(f"Original: {original_bbox_str}, Transformed before validation: {x_min:.1f},{y_min:.1f},{x_max:.1f},{y_max:.1f}")
                    
                    # Check for the special indicator from rotate_bboxes
                    if x_min == -1 and y_min == -1 and x_max == -1 and y_max == -1:
                        logging.warning(f"Bounding box marked for removal by rotate_bboxes, skipping.")
                        num_skipped += 1
                        image_boxes_skipped += 1
                        removed_reason_counts["marked_by_transform"] += 1
                        continue
                    
                    # Check if the bounding box is completely outside the image boundaries
                    if (x_max <= 0 or y_max <= 0 or x_min >= image_width or y_min >= image_height):
                        logging.warning(f"Bounding box completely outside image boundaries, skipping: {bbox} for image {image_id}")
                        num_skipped += 1
                        image_boxes_skipped += 1
                        removed_reason_counts["outside_image"] += 1
                        continue
                    
                    # Clip bounding box to image dimensions
                    x_min = max(0, min(x_min, image_width - 1))
                    y_min = max(0, min(y_min, image_height - 1))
                    x_max = max(0, min(x_max, image_width - 1))
                    y_max = max(0, min(y_max, image_height - 1))
                    
                    # Ensure box is valid (width and height > 0)
                    if x_min >= x_max or y_min >= y_max:
                        logging.warning(f"Invalid box dimensions after clipping: {[x_min, y_min, x_max, y_max]} for image {image_id}, skipping")
                        num_skipped += 1
                        image_boxes_skipped += 1
                        removed_reason_counts["invalid_dimensions"] += 1
                        continue
                    
                    # Create a valid bounding box and format as string
                    validated_bbox = [x_min, y_min, x_max, y_max]
                    transformed_bbox = ",".join(map(str, validated_bbox))
                    
                    # Log the final validated bbox
                    logging.info(f"Validated bbox for {row.get('class_name')}: {transformed_bbox}")
                    
                    transformed_bboxes.append(
                        {
                            "type": "Feature",
                            "properties": {
                                "bounds_imcoords": transformed_bbox,
                                "edited_by": row.get("edited_by", ""),
                                "cat_id": row["cat_id"],
                                "class_name": row["class_name"],  # Preserve original class name, don't use category mapping
                                "type_id": row["type_id"],  # Use original type_id instead of the transformed one
                                "ingest_time": row.get("ingest_time", ""),
                                "index_right": row.get("index_right", 0),
                                "image_id": "preprocessed_" + image_id,
                                "point_geom": row.get("point_geom", ""),
                                "feature_id": row.get("feature_id", 0),
                                "grid_file": row.get("grid_file", ""),
                                "was_transformed": True,  # Add a flag to mark transformed boxes
                                "original_bbox": original_bbox_str  # Keep the original for reference
                            },
                            "geometry": row["geometry"].__geo_interface__,
                        }
                    )
                    num_saved += 1
                    image_boxes_saved += 1
                
                logging.info(f"Saved {image_boxes_saved} boxes and skipped {image_boxes_skipped} boxes for image {image_id}")
                
            except Exception as e:
                logging.error("Error saving transformed data for image %s: %s", image_id, e)
                import traceback
                logging.error(traceback.format_exc())

        # Log summary information
        logging.info(f"Saved a total of {num_saved} bounding boxes and skipped {num_skipped} bounding boxes")
        logging.info(f"Skipped boxes breakdown: {removed_reason_counts}")

        transformed_gdf = gpd.GeoDataFrame.from_features(transformed_bboxes)

        base_name, ext = os.path.splitext(self.geojson_path)
        transformed_geojson_path = f"{base_name}_preprocessed{ext}"
        
        # Preserve original CRS from self.gdf instead of hardcoding
        if self.gdf.crs:
            transformed_gdf = transformed_gdf.set_crs(self.gdf.crs)
        else:
            transformed_gdf = transformed_gdf.set_crs("urn:ogc:def:crs:OGC:1.3:CRS84")  # Default only if no CRS defined
        
        logging.info(f"Saving {len(transformed_bboxes)} transformed bounding boxes to {transformed_geojson_path}")    
        transformed_gdf.to_file(transformed_geojson_path, driver="GeoJSON")
        logging.info("Transformed bounding boxes saved to %s", transformed_geojson_path)