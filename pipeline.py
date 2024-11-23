import os
import logging
import plotly.express as px
import geopandas as gpd
from torchvision import transforms
from image_transformations import RandomAffineFunctional, RandomResizedCropFunctional
from preprocessor_old import SatelliteImagePreprocessor
from constants import category_mapping
from utilities import parse_contents
import folium
import traceback


def run_pipeline(
    geojson_file,
    image_dir,
    crop_image_dir,
    save_dir,
    sample_image_contents,
    sample_image_filename,
    crop_size,
    batch_size,
    enable_cropping,
    visualize_image_sample,
    visualize_transformations,
    num_transformed_visualizations,
    save_transformed,
    num_transformed_images,
    visualize_class_distribution,
    visualize_map,
    enable_resize,
    resize_image_size,
    enable_horizontal_flip,
    horizontal_flip_probability,
    enable_vertical_flip,
    vertical_flip_probability,
    enable_color_jitter,
    color_jitter_probability,
    brightness,
    contrast,
    saturation,
    hue,
    enable_rotation,
    rotation_probability,
    rotation_degrees,
    enable_random_resized_crop,
    random_resized_crop_probability,
    resized_crop_scale_min,
    resized_crop_scale_max,
    enable_random_affine,
    random_affine_probability,
    affine_degrees,
    affine_translate,
    affine_scale,
    enable_random_grayscale,
    random_grayscale_probability,
    enable_gaussian_blur,
    gaussian_blur_probability,
    gaussian_blur_kernel,
    gaussian_blur_sigma,
):
    # Define the image transformations
    transformations = []

    if enable_resize:
        transformations.append(
            transforms.Resize((resize_image_size, resize_image_size))
        )

    if enable_horizontal_flip:
        transformations.append(
            transforms.RandomHorizontalFlip(p=horizontal_flip_probability)
        )

    if enable_vertical_flip:
        transformations.append(
            transforms.RandomVerticalFlip(p=vertical_flip_probability)
        )

    if enable_color_jitter:
        color_jitter = transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
        )
        # Set a custom 'p' attribute to handle probability in preprocessor.py
        color_jitter.p = color_jitter_probability
        transformations.append(color_jitter)

    if enable_rotation:
        random_rotation = transforms.RandomRotation(degrees=rotation_degrees)
        random_rotation.p = rotation_probability
        transformations.append(random_rotation)

    if enable_random_resized_crop:
        random_resized_crop = RandomResizedCropFunctional(
            (resize_image_size, resize_image_size),
            scale=(resized_crop_scale_min, resized_crop_scale_max),
        )
        random_resized_crop.p = random_resized_crop_probability
        transformations.append(random_resized_crop)

    if enable_random_affine:
        random_affine = RandomAffineFunctional(
            degrees=affine_degrees,
            translate=(affine_translate, affine_translate),
            scale=(affine_scale, 1.0 / affine_scale),
        )
        random_affine.p = random_affine_probability
        transformations.append(random_affine)

    if enable_random_grayscale:
        transformations.append(
            transforms.RandomGrayscale(p=random_grayscale_probability)
        )

    if enable_gaussian_blur:
        gaussian_blur = transforms.GaussianBlur(
            kernel_size=(gaussian_blur_kernel, gaussian_blur_kernel),
            sigma=(gaussian_blur_sigma, gaussian_blur_sigma),
        )
        gaussian_blur.p = gaussian_blur_probability
        transformations.append(gaussian_blur)

    transformations = transforms.Compose(transformations)

    # Ensure required inputs are provided
    if not geojson_file or not image_dir:
        return (
            "Error: GeoJSON file path and image directory are required.",
            {"display": "none"},
            {},
            {"display": "none"},
            {},
            {"display": "none"},
            {},
            "",
            {"display": "none"},
        )

    try:
        # Initialize and run the pipeline
        pipeline = SatelliteImagePreprocessor(
            geojson_file,
            image_dir,
            category_mapping,
            transformations,
            image_size=(resize_image_size, resize_image_size),
            crop_size=(crop_size, crop_size) if enable_cropping else None,
            enable_cropping=enable_cropping,
            crop_image_dir=crop_image_dir,
            save_dir=save_dir,
            save_transformed=save_transformed,
        )
        pipeline.load_dataset().clean_data().extract_bounding_boxes().categorize_objects().crop_and_update()

        # Create dataloader
        dataloader = pipeline.create_dataloader(batch_size=batch_size)
        images, bboxes = next(iter(dataloader))

        fig_image = None
        fig_transformed = None
        fig_class_distribution = None

        # Visualize sample image if requested
        if visualize_image_sample and sample_image_contents and sample_image_filename:
            sample_image_data = parse_contents(
                sample_image_contents, sample_image_filename
            )
            if sample_image_data:
                sample_image_path = os.path.join("/tmp", sample_image_filename)
                with open(sample_image_path, "wb") as f:
                    f.write(sample_image_data)
                fig_image = pipeline.visualize_sample(sample_image_filename)

        # Visualize transformations if requested
        if visualize_transformations:
            fig_transformed = pipeline.visualize_transformed_images(
                num_transformed_visualizations
            )
        if save_transformed:
            pipeline.save_transformed_data(num_transformed_images)

        if visualize_class_distribution:
            # Create the class distribution visualization
            class_counts = pipeline.gdf["class_name"].value_counts().reset_index()
            class_counts.columns = ["class_name", "count"]
            fig_class_distribution = px.bar(
                class_counts,
                x="class_name",
                y="count",
                title="Frequency of Each Class Name",
                labels={"count": "Frequency", "class_name": "Class Name"},
                height=600,
                width=1400,
                template="plotly_dark",
                text="count",
            )

            # Update bar color to white and remove legend
            fig_class_distribution.update_traces(marker_color="white")
            fig_class_distribution.update_layout(showlegend=False)

        folium_map_html = ""
        folium_map_row_style = {"display": "none"}

        # Visualize map if requested
        if visualize_map:
            # Folium map visualization
            grouped_gdf = (
                pipeline.gdf.groupby("image_id")
                .geometry.apply(lambda x: x.unary_union)
                .reset_index()
            )
            grouped_gdf = gpd.GeoDataFrame(grouped_gdf, geometry="geometry")
            center_coords = [
                grouped_gdf.geometry.centroid.y.mean(),
                grouped_gdf.geometry.centroid.x.mean(),
            ]
            m = folium.Map(location=center_coords, zoom_start=3)

            for _, row in grouped_gdf.iterrows():
                folium.Marker(
                    location=[row.geometry.centroid.y, row.geometry.centroid.x],
                    popup=f"Image ID: {row['image_id']}",
                ).add_to(m)

            folium_map_html = m._repr_html_()
            folium_map_row_style = {"display": "flex"}

        # Determine which graphs to display
        image_graph_style = {"display": "block"} if fig_image else {"display": "none"}
        transformation_graph_style = (
            {"display": "block"} if fig_transformed else {"display": "none"}
        )
        class_distribution_graph_style = (
            {"display": "block"} if fig_class_distribution else {"display": "none"}
        )

        return (
            f"Pipeline executed successfully. Image shape: {images.shape}",
            image_graph_style,
            fig_image or {},
            transformation_graph_style,
            fig_transformed or {},
            class_distribution_graph_style,
            fig_class_distribution or {},
            folium_map_html,
            folium_map_row_style,
        )

    except Exception as e:
        # Log and display errors
        error_message = f"Error running pipeline: {str(e)}"
        detailed_error = traceback.format_exc()
        logging.error("%s\n%s", error_message, detailed_error)
        return (
            f"{error_message}\nDetails: {detailed_error}",
            {"display": "none"},
            {},
            {"display": "none"},
            {},
            {"display": "none"},
            {},
            "",
            {"display": "none"},
        )