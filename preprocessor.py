import geopandas as gpd  # Geospatial data handling
import pandas as pd  # Data manipulation and analysis
import os  # Operating system interface
from PIL import Image, UnidentifiedImageError  # Image processing
from torchvision import transforms  # Data transformations for deep learning
import torchvision.transforms.functional as F  # Functional interface for torchvision transforms
from torch.utils.data import Dataset, DataLoader  # Dataset and DataLoader classes for PyTorch
import torch  # PyTorch library
import logging  # Logging module
import plotly.express as px  # Plotting library
import numpy as np  # Numerical operations
import random  # Random operations
from image_augmentation import (
    RandomAffineFunctional,
    RandomResizedCropFunctional,
    adjust_bboxes,
    affine_bboxes,
    rotate_bboxes,
)  # Custom image augmentation functions
import plotly.graph_objects as go  # Plotly graph objects for advanced plotting
from plotly.subplots import make_subplots  # Create subplot layouts in Plotly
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
        augmentations,
        image_size=(256, 256),
        crop_size=None,
        enable_cropping=False,
        crop_image_dir=None,
        save_dir=None,
        save_augmented=False,
    ):
        # Initialize the preprocessor with various settings and paths
        self.geojson_path = geojson_path
        self.image_dir = image_dir
        self.crop_image_dir = crop_image_dir
        self.category_mapping = category_mapping
        self.augmentations = augmentations
        self.image_size = image_size
        self.crop_size = crop_size
        self.enable_cropping = enable_cropping
        self.save_dir = save_dir
        self.save_augmented = save_augmented
        self.gdf = None
        logging.info(
            "Initialized SatelliteImagePreprocessor with image size %s and crop size %s",
            image_size,
            crop_size,
        )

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

    def categorize_objects(self):
        # Categorize objects based on the category mapping
        logging.info("Categorizing objects based on category mapping")
        self.gdf["class_name"] = self.gdf["type_id"].map(self.category_mapping)
        logging.info("Objects categorized")
        return self

    def load_image(self, image_id):
        logging.info("Loading image with ID %s", image_id)
        image_path = os.path.join(self.image_dir, f"{image_id}")
        try:
            image = Image.open(image_path)
            logging.info("Image %s loaded and resized to %s", image_id, self.image_size)
        except FileNotFoundError:
            logging.error(
                "Image %s not found in directory %s", image_id, self.image_dir
            )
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

        logging.info("Cropping images and updating GeoDataFrame")
        new_records = []
        crop_width, crop_height = self.crop_size

        # Create the directory for cropped images if it doesn't exist
        os.makedirs(self.crop_image_dir, exist_ok=True)

        # Group the dataframe by image_id
        grouped_gdf = self.gdf.groupby("image_id")

        for image_id, group in grouped_gdf:
            try:
                image = self.load_image(image_id)
                img_width, img_height = image.size

                for i in range(0, img_width, crop_width):
                    for j in range(0, img_height, crop_height):
                        crop_box = (
                            i,
                            j,
                            min(i + crop_width, img_width),
                            min(j + crop_height, img_height),
                        )
                        cropped_image = image.crop(crop_box)

                        crop_image_id = f"{image_id[:-4]}_crop_{i}_{j}.tif"
                        crop_image_path = os.path.join(
                            self.crop_image_dir, crop_image_id
                        )
                        cropped_image.save(crop_image_path)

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
                                        "edited_by": row["edited_by"],
                                        "cat_id": row["cat_id"],
                                        "class_name": row["class_name"],
                                        "type_id": row["type_id"],
                                        "ingest_time": row["ingest_time"],
                                        "index_right": row["index_right"],
                                        "image_id": crop_image_id,
                                        "point_geom": row["point_geom"],
                                        "feature_id": row["feature_id"],
                                        "grid_file": row["grid_file"],
                                    },
                                    "geometry": row["geometry"].__geo_interface__,
                                }
                                new_records.append(new_bbox)

            except Exception as e:
                logging.error("Error cropping image %s: %s", image_id, e)
                continue

        new_gdf = gpd.GeoDataFrame.from_features(new_records)
        logging.info(
            "Cropping and updating completed with %d new records", len(new_gdf)
        )

        base_name, ext = os.path.splitext(self.geojson_path)
        updated_geojson_path = f"{base_name}_cropped{ext}"
        new_gdf = new_gdf.set_crs("urn:ogc:def:crs:OGC:1.3:CRS84")
        new_gdf.to_file(updated_geojson_path, driver="GeoJSON")
        logging.info("Updated GeoDataFrame saved to %s", updated_geojson_path)

        return self

    def prepare_dataset(self):
        # Prepare the dataset for PyTorch DataLoader
        logging.info("Preparing dataset for PyTorch DataLoader")

        class SatelliteDataset(Dataset):
            def __init__(
                self,
                gdf,
                image_dir,
                transform=None,
                load_image_func=None,
                save_dir=None,
                save_augmented=False,
            ):
                self.gdf = gdf
                self.image_dir = image_dir
                self.transform = transform
                self.load_image = load_image_func
                self.save_dir = save_dir
                self.save_augmented = save_augmented
                self.to_tensor = transforms.ToTensor()
                if self.save_augmented and self.save_dir:
                    os.makedirs(self.save_dir, exist_ok=True)

            def __len__(self):
                return len(self.gdf["image_id"].unique())

            def __getitem__(self, idx):
                image_id = self.gdf["image_id"].unique()[idx]
                try:
                    image = self.load_image(image_id)
                    image_id_gdf = self.gdf[self.gdf["image_id"] == image_id].copy()
                    bboxes = image_id_gdf[["xmin", "ymin", "xmax", "ymax"]].values
                    type_ids = image_id_gdf["type_id"].values

                    if self.transform:
                        image, bboxes = self.apply_transforms(image, bboxes)
                    image = self.to_tensor(image)

                    bboxes = torch.tensor(bboxes, dtype=torch.float32)

                    return image, bboxes, type_ids, image_id
                except Exception as e:
                    logging.error("Error loading item at index %d: %s", idx, e)
                    raise

            def apply_transforms(self, image, bboxes):
                # Applying the same transformations to images and bounding boxes
                for t in self.transform.transforms:
                    if (
                        isinstance(t, transforms.RandomHorizontalFlip)
                        and np.random.rand() < t.p
                    ):
                        t = transforms.RandomHorizontalFlip(p=1)
                        image = t(image)
                        bboxes[:, [0, 2]] = image.size[0] - bboxes[:, [2, 0]]
                    elif (
                        isinstance(t, transforms.RandomVerticalFlip)
                        and np.random.rand() < t.p
                    ):
                        t = transforms.RandomVerticalFlip(p=1)
                        image = t(image)
                        bboxes[:, [1, 3]] = image.size[1] - bboxes[:, [3, 1]]
                    elif isinstance(t, transforms.ColorJitter):
                        image = t(image)
                    elif isinstance(t, transforms.RandomRotation):
                        angle = random.uniform(t.degrees[0], t.degrees[1])
                        image = F.rotate(image, angle)
                        bboxes = rotate_bboxes(bboxes, angle, image.size)
                    elif isinstance(t, RandomResizedCropFunctional):
                        i, j, h, w = t.get_params(image, t.scale, t.ratio)
                        image = F.resized_crop(image, i, j, h, w, size=t.size)
                        bboxes = adjust_bboxes(bboxes, i, j, h, w, t.size, image.size)
                    elif isinstance(t, RandomAffineFunctional):
                        params = t.get_params(image)
                        image = F.affine(image, *params)
                        bboxes = affine_bboxes(bboxes, params, image.size)
                    elif (
                        isinstance(t, transforms.RandomGrayscale)
                        and np.random.rand() < t.p
                    ):
                        image = t(image)
                    elif isinstance(t, transforms.GaussianBlur):
                        image = t(image)
                return image, bboxes

            def visualize_augmentations(self, num_images=5):
                # Visualize examples of augmentations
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
                        [f"Original - {image_id}", f"Augmented - {image_id}"]
                    )

                fig = make_subplots(
                    rows=num_rows,
                    cols=2,
                    subplot_titles=subplot_titles,
                    horizontal_spacing=0.02,
                    vertical_spacing=0.04,
                )  # Adjusted spacing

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

                    # Plot augmented image with bounding boxes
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
                            text=category_mapping[type_id],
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
                    title_text="Original and Augmented Images",
                    template="plotly_dark",
                )
                return fig

        logging.info("Dataset prepared successfully")
        return SatelliteDataset(
            self.gdf,
            self.image_dir,
            self.augmentations,
            self.load_image,
            self.save_dir,
            self.save_augmented,
        )

    def visualize_augmented_images(self, num_images=5):
        # Visualize a number of augmented images
        dataset = self.prepare_dataset()
        return dataset.visualize_augmentations(num_images)

    def create_dataloader(self, batch_size):
        # Create a DataLoader for the dataset
        logging.info("Creating DataLoader with batch size %d", batch_size)
        dataset = self.prepare_dataset()
        dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, collate_fn=self.collate_fn
        )
        logging.info("DataLoader created successfully")
        return dataloader
    
    def collate_fn(self, batch):
        """
        Custom collate function that resizes images and bounding boxes to the target size.
        
        Args:
            batch: The batch of images, bboxes, etc.
            image_size (tuple): Target size (height, width) to resize images and bboxes.
        
        Returns:
            resized_images (Tensor): Stacked batch of resized images.
            resized_bboxes (list): List of resized bounding boxes.
        """

        def resize_image_and_bboxes(image, bboxes, target_size):
            """
            Resize image and adjust bounding boxes according to the new image size.
            
            Args:
                image (Tensor): The input image tensor (C, H, W).
                bboxes (list): The bounding boxes, format: (x_min, y_min, x_max, y_max).
                target_size (tuple): The target size (height, width) for resizing.
            
            Returns:
                resized_image (Tensor): The resized image.
                resized_bboxes (list): The resized bounding boxes.
            """
            _, orig_h, orig_w = image.shape
            target_h, target_w = target_size

            # Resize the image
            resize_transform = transforms.Resize((target_h, target_w))
            resized_image = resize_transform(image)
            
            # Scale the bounding boxes
            scale_x = target_w / orig_w
            scale_y = target_h / orig_h
            resized_bboxes = []
            for bbox in bboxes:
                x_min, y_min, x_max, y_max = bbox
                resized_bbox = [
                    x_min * scale_x,
                    y_min * scale_y,
                    x_max * scale_x,
                    y_max * scale_y,
                ]
                resized_bboxes.append(resized_bbox)
            
            return resized_image, resized_bboxes
        images, bboxes, type_ids, image_ids = zip(*batch)
        
        # Resize images and bounding boxes
        resized_images_and_bboxes = [
            resize_image_and_bboxes(img, bbox, self.image_size) for img, bbox in zip(images, bboxes)
        ]
        
        # Separate resized images and bounding boxes
        resized_images, resized_bboxes = zip(*resized_images_and_bboxes)
        
        # Stack the resized images
        resized_images = torch.stack(resized_images, dim=0)
        
        return resized_images, resized_bboxes

    def save_augmented_data(self, num_augmented_images=5):
        # Save a specified number of augmented images and their bounding boxes
        logging.info("Saving augmented data to %s", self.save_dir)
        if not self.save_dir:
            logging.error("Save directory not specified.")
            return

        dataset = self.prepare_dataset()

        num_saved = 0
        augmented_bboxes = []
        for idx in range(len(dataset)):
            if num_saved >= num_augmented_images:
                break
            try:
                image, bboxes, type_ids, image_id = dataset[idx]
                image_path = os.path.join(self.save_dir, f"augmented_{image_id}")
                transforms.ToPILImage()(image).save(image_path)
                logging.info("Saved augmented image %s", image_path)
                num_saved += 1
                for bbox, type_id in zip(bboxes.numpy(), type_ids):
                    original_record = (
                        self.gdf[self.gdf["image_id"] == image_id].iloc[0].to_dict()
                    )

                    augmented_bboxes.append(
                        {
                            "type": "Feature",
                            "properties": {
                                "bounds_imcoords": ",".join(map(str, bbox)),
                                "edited_by": original_record.get("edited_by", ""),
                                "cat_id": original_record["cat_id"],
                                "type_id": type_id,
                                "ingest_time": original_record.get("ingest_time", ""),
                                "index_right": original_record.get("index_right", 0),
                                "image_id": "augmented_" + image_id,
                                "point_geom": original_record.get("point_geom", ""),
                                "feature_id": original_record.get("feature_id", 0),
                                "grid_file": original_record.get("grid_file", ""),
                            },
                            "geometry": original_record["geometry"].__geo_interface__,
                        }
                    )
            except Exception as e:
                logging.error("Error saving augmented data: %s", e)

        augmented_gdf = gpd.GeoDataFrame.from_features(augmented_bboxes)

        base_name, ext = os.path.splitext(self.geojson_path)
        augmented_geojson_path = f"{base_name}_augmented{ext}"
        augmented_gdf = augmented_gdf.set_crs("urn:ogc:def:crs:OGC:1.3:CRS84")
        augmented_gdf.to_file(augmented_geojson_path, driver="GeoJSON")
        logging.info("Augmented bounding boxes saved to %s", augmented_geojson_path)
