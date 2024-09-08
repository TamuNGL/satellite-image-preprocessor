import os
import traceback
import logging
from dash import Input, Output, State
import dash.exceptions
# from utilities import parse_contents
from pipeline import run_pipeline


def register_callbacks(app):

    # Callback to toggle visibility of the cropping inputs
    @app.callback(
        [
            Output("crop-image-dir-container", "style"),
            Output("crop-size-container", "style"),
        ],
        Input("enable-cropping", "value"),
    )
    def toggle_cropping_fields(enable_cropping):
        if enable_cropping:
            return {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}

    # Callback to toggle visibility of the save augmented images inputs
    @app.callback(
        [
            Output("save-dir-container", "style"),
            Output("num-augmented-images-container", "style"),
        ],
        Input("save-augmented", "value"),
    )
    def toggle_save_augmented_fields(save_augmented):
        if save_augmented:
            return {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}

    # Callback to toggle visibility of the resize input
    @app.callback(
        Output("resize-image-size-container", "style"),
        Input("enable-resize", "value"),
    )
    def toggle_resize_input(enable_resize):
        if enable_resize:
            return {"display": "flex"}
        else:
            return {"display": "none"}

    # Callback to toggle visibility of the ColorJitter inputs
    @app.callback(
        [
            Output("brightness-container", "style"),
            Output("contrast-container", "style"),
            Output("saturation-container", "style"),
            Output("hue-container", "style"),
        ],
        Input("enable-color-jitter", "value"),
    )
    def toggle_color_jitter_fields(enable_color_jitter):
        if enable_color_jitter:
            return [{"display": "flex"}] * 4
        else:
            return [{"display": "none"}] * 4

    # Callback to toggle visibility of the rotation input
    @app.callback(
        Output("rotation-degrees-container", "style"),
        Input("enable-rotation", "value"),
    )
    def toggle_rotation_input(enable_rotation):
        if enable_rotation:
            return {"display": "flex"}
        else:
            return {"display": "none"}

    # Callback to toggle visibility of the Random Resized Crop inputs
    @app.callback(
        [
            Output("resized-crop-scale-min-container", "style"),
            Output("resized-crop-scale-max-container", "style"),
        ],
        Input("enable-random-resized-crop", "value"),
    )
    def toggle_random_resized_crop_fields(enable_random_resized_crop):
        if enable_random_resized_crop:
            return {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}

    # Callback to toggle visibility of the affine transform inputs
    @app.callback(
        [
            Output("affine-degrees-container", "style"),
            Output("affine-translate-container", "style"),
            Output("affine-scale-container", "style"),
        ],
        Input("enable-random-affine", "value"),
    )
    def toggle_affine_fields(enable_random_affine):
        if enable_random_affine:
            return {"display": "flex"}, {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}, {"display": "none"}

    # Callback to toggle visibility of the Gaussian Blur inputs
    @app.callback(
        [
            Output("gaussian-blur-kernel-container", "style"),
            Output("gaussian-blur-sigma-container", "style"),
        ],
        Input("enable-gaussian-blur", "value"),
    )
    def toggle_gaussian_blur_fields(enable_gaussian_blur):
        if enable_gaussian_blur:
            return {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}

    # Callback to toggle visibility of the sample image upload fields
    @app.callback(
        [
            Output("sample-image-upload-container", "style"),
            Output("sample-image-display-container", "style"),
            Output("loading-image-sample-graph", "style"),
            Output("image-sample-graph-div", "style")
        ],
        Input("visualize-image-sample", "value"),
    )
    def toggle_sample_image_fields(visualize_image_sample):
        if visualize_image_sample:
            return {"display": "flex"}, {"display": "flex"}, {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}, {"display": "none"}, {"display": "none"}

    # Callback to toggle visibility of the augmented visualizations input
    @app.callback(
        [
            Output("num-augmented-visualizations-container", "style"),
            Output("loading-augmentation-graph", "style"),
            Output("augmented-images-graph-div", "style"),
        ],
        Input("visualize-augmentations", "value"),
    )
    def toggle_augmented_visualizations_field(visualize_augmentations):
        if visualize_augmentations:
            return {"display": "flex"}, {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}, {"display": "none"}

    @app.callback(
        [
            Output("loading-class-distribution-graph", "style"),
            Output("class_distribution-graph-div", "style"),
        ],
        Input("visualize-class-distribution", "value"),
    )
    def toggle_class_distribution_graph(visualize_class_distribution):
        if visualize_class_distribution:
            return {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}
        
    @app.callback(
        [
            Output("loading-folium-map", "style"),
            Output("folium-map", "style"),
        ],
        Input("visualize-map", "value"),
    )
    def toggle_folium_map(visualize_map):
        if visualize_map:
            return {"display": "flex"}, {"marginBottom": "50px", "marginTop": "0px", "paddingTop": "0px"},
        else:
            return {"display": "none"}, {"display": "None"}
        
    # Callback to display the selected sample image filename
    @app.callback(
        Output("sample-image-display", "children"),
        Input("upload-sample-image", "filename"),
    )
    def display_sample_image_filename(filename):
        if filename:
            return f"Selected file: {filename}"
        return "No file selected"

    # Callback to run the pipeline and update visualizations
    @app.callback(
        [
            Output("pipeline-output", "children"),
            Output("image-graph", "style"),
            Output("image-graph", "figure"),
            Output("augmentation-graph", "style"),
            Output("augmentation-graph", "figure"),
            Output("class-distribution-graph", "style"),
            Output("class-distribution-graph", "figure"),
            Output("folium-map", "srcDoc"),
            Output("folium-map-row", "style"),
        ],
        [Input("run-pipeline", "n_clicks")],
        [
            State("input-geojson-file", "value"),
            State("input-image-dir", "value"),
            State("input-crop-image-dir", "value"),
            State("input-save-dir", "value"),
            State("upload-sample-image", "contents"),
            State("upload-sample-image", "filename"),
            State("image-size", "value"),
            State("crop-size", "value"),
            State("batch-size", "value"),
            State("enable-cropping", "value"),
            State("visualize-image-sample", "value"),
            State("visualize-augmentations", "value"),
            State("num-augmented-visualizations", "value"),
            State("save-augmented", "value"),
            State("num-augmented-images", "value"),
            State("visualize-class-distribution", "value"),
            State("visualize-map", "value"),
            State("enable-resize", "value"),
            State("resize-image-size", "value"),
            State("enable-horizontal-flip", "value"),
            State("enable-vertical-flip", "value"),
            State("enable-color-jitter", "value"),
            State("brightness", "value"),
            State("contrast", "value"),
            State("saturation", "value"),
            State("hue", "value"),
            State("enable-rotation", "value"),
            State("rotation-degrees", "value"),
            State("enable-random-resized-crop", "value"),
            State("resized-crop-scale-min", "value"),
            State("resized-crop-scale-max", "value"),
            State("enable-random-affine", "value"),
            State("affine-degrees", "value"),
            State("affine-translate", "value"),
            State("affine-scale", "value"),
            State("enable-random-grayscale", "value"),
            State("enable-gaussian-blur", "value"),
            State("gaussian-blur-kernel", "value"),
            State("gaussian-blur-sigma", "value"),
        ],
    )
    def handle_run_pipeline(
        n_clicks,
        geojson_file,
        image_dir,
        crop_image_dir,
        save_dir,
        sample_image_contents,
        sample_image_filename,
        image_size,
        crop_size,
        batch_size,
        enable_cropping,
        visualize_image_sample,
        visualize_augmentations,
        num_augmented_visualizations,
        save_augmented,
        num_augmented_images,
        visualize_class_distribution,
        visualize_map,
        enable_resize,
        resize_image_size,
        enable_horizontal_flip,
        enable_vertical_flip,
        enable_color_jitter,
        brightness,
        contrast,
        saturation,
        hue,
        enable_rotation,
        rotation_degrees,
        enable_random_resized_crop,
        resized_crop_scale_min,
        resized_crop_scale_max,
        enable_random_affine,
        affine_degrees,
        affine_translate,
        affine_scale,
        enable_random_grayscale,
        enable_gaussian_blur,
        gaussian_blur_kernel,
        gaussian_blur_sigma,
    ):
        if n_clicks is None:
            raise dash.exceptions.PreventUpdate

        try:
            return run_pipeline(
                geojson_file, image_dir, crop_image_dir, save_dir, 
                sample_image_contents, sample_image_filename, image_size, 
                crop_size, batch_size, enable_cropping, visualize_image_sample,
                visualize_augmentations, num_augmented_visualizations, save_augmented,
                num_augmented_images, visualize_class_distribution, visualize_map,
                enable_resize, resize_image_size, enable_horizontal_flip,
                enable_vertical_flip, enable_color_jitter, brightness, contrast, 
                saturation, hue, enable_rotation, rotation_degrees, enable_random_resized_crop, 
                resized_crop_scale_min, resized_crop_scale_max, enable_random_affine,
                affine_degrees, affine_translate, affine_scale, enable_random_grayscale,
                enable_gaussian_blur, gaussian_blur_kernel, gaussian_blur_sigma
            )

        except Exception as e:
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