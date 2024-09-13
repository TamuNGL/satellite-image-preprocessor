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

    # Callback to toggle visibility of the save transformed images inputs
    @app.callback(
        [
            Output("save-dir-container", "style"),
            Output("num-transformed-images-container", "style"),
        ],
        Input("save-transformed", "value"),
    )
    def toggle_save_transformed_fields(save_transformed):
        if save_transformed:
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

    # Callback to toggle visibility of the Horizontal Flip probability input
    @app.callback(
        Output("horizontal-flip-probability-container", "style"),
        Input("enable-horizontal-flip", "value"),
    )
    def toggle_horizontal_flip_probability(enable_horizontal_flip):
        if enable_horizontal_flip:
            return {"display": "flex"}
        else:
            return {"display": "none"}

    # Callback to toggle visibility of the Vertical Flip probability input
    @app.callback(
        Output("vertical-flip-probability-container", "style"),
        Input("enable-vertical-flip", "value"),
    )
    def toggle_vertical_flip_probability(enable_vertical_flip):
        if enable_vertical_flip:
            return {"display": "flex"}
        else:
            return {"display": "none"}

    # Callback to toggle visibility of the ColorJitter inputs and probability
    @app.callback(
        [
            Output("color-jitter-probability-container", "style"),
            Output("brightness-container", "style"),
            Output("contrast-container", "style"),
            Output("saturation-container", "style"),
            Output("hue-container", "style"),
        ],
        Input("enable-color-jitter", "value"),
    )
    def toggle_color_jitter_fields(enable_color_jitter):
        if enable_color_jitter:
            return [{"display": "flex"}] * 5
        else:
            return [{"display": "none"}] * 5

    # Callback to toggle visibility of the rotation inputs and probability
    @app.callback(
        [
            Output("rotation-probability-container", "style"),
            Output("rotation-degrees-container", "style"),
        ],
        Input("enable-rotation", "value"),
    )
    def toggle_rotation_inputs(enable_rotation):
        if enable_rotation:
            return {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}

    # Callback to toggle visibility of the Random Resized Crop inputs and probability
    @app.callback(
        [
            Output("random-resized-crop-probability-container", "style"),
            Output("resized-crop-scale-min-container", "style"),
            Output("resized-crop-scale-max-container", "style"),
        ],
        Input("enable-random-resized-crop", "value"),
    )
    def toggle_random_resized_crop_fields(enable_random_resized_crop):
        if enable_random_resized_crop:
            return {"display": "flex"}, {"display": "flex"}, {"display": "flex"}
        else:
            return {"display": "none"}, {"display": "none"}, {"display": "none"}

    # Callback to toggle visibility of the affine transform inputs and probability
    @app.callback(
        [
            Output("random-affine-probability-container", "style"),
            Output("affine-degrees-container", "style"),
            Output("affine-translate-container", "style"),
            Output("affine-scale-container", "style"),
        ],
        Input("enable-random-affine", "value"),
    )
    def toggle_affine_fields(enable_random_affine):
        if enable_random_affine:
            return [{"display": "flex"}] * 4
        else:
            return [{"display": "none"}] * 4

    # Callback to toggle visibility of the Random Grayscale probability input
    @app.callback(
        Output("random-grayscale-probability-container", "style"),
        Input("enable-random-grayscale", "value"),
    )
    def toggle_random_grayscale_probability(enable_random_grayscale):
        if enable_random_grayscale:
            return {"display": "flex"}
        else:
            return {"display": "none"}

    # Callback to toggle visibility of the Gaussian Blur inputs and probability
    @app.callback(
        [
            Output("gaussian-blur-probability-container", "style"),
            Output("gaussian-blur-kernel-container", "style"),
            Output("gaussian-blur-sigma-container", "style"),
        ],
        Input("enable-gaussian-blur", "value"),
    )
    def toggle_gaussian_blur_fields(enable_gaussian_blur):
        if enable_gaussian_blur:
            return [{"display": "flex"}] * 3
        else:
            return [{"display": "none"}] * 3

    # Callback to toggle visibility of the sample image upload fields
    @app.callback(
        [
            Output("sample-image-upload-container", "style"),
            Output("sample-image-display-container", "style"),
            Output("loading-image-sample-graph", "style"),
            Output("image-sample-graph-div", "style"),
        ],
        Input("visualize-image-sample", "value"),
    )
    def toggle_sample_image_fields(visualize_image_sample):
        if visualize_image_sample:
            return (
                {"display": "flex"},
                {"display": "flex"},
                {"display": "flex"},
                {"display": "flex"},
            )
        else:
            return (
                {"display": "none"},
                {"display": "none"},
                {"display": "none"},
                {"display": "none"},
            )

    # Callback to toggle visibility of the transformed visualizations input
    @app.callback(
        [
            Output("num-transformed-visualizations-container", "style"),
            Output("loading-transformation-graph", "style"),
            Output("transformed-images-graph-div", "style"),
        ],
        Input("visualize-transformations", "value"),
    )
    def toggle_transformed_visualizations_field(visualize_transformations):
        if visualize_transformations:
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
            return {"display": "flex"}, {
                "marginBottom": "50px",
                "marginTop": "0px",
                "paddingTop": "0px",
            }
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
            Output("transformation-graph", "style"),
            Output("transformation-graph", "figure"),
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
            State("crop-size", "value"),
            State("batch-size", "value"),
            State("enable-cropping", "value"),
            State("visualize-image-sample", "value"),
            State("visualize-transformations", "value"),
            State("num-transformed-visualizations", "value"),
            State("save-transformed", "value"),
            State("num-transformed-images", "value"),
            State("visualize-class-distribution", "value"),
            State("visualize-map", "value"),
            State("enable-resize", "value"),
            State("resize-image-size", "value"),
            State("enable-horizontal-flip", "value"),
            State("horizontal-flip-probability", "value"),
            State("enable-vertical-flip", "value"),
            State("vertical-flip-probability", "value"),
            State("enable-color-jitter", "value"),
            State("color-jitter-probability", "value"),
            State("brightness", "value"),
            State("contrast", "value"),
            State("saturation", "value"),
            State("hue", "value"),
            State("enable-rotation", "value"),
            State("rotation-probability", "value"),
            State("rotation-degrees", "value"),
            State("enable-random-resized-crop", "value"),
            State("random-resized-crop-probability", "value"),
            State("resized-crop-scale-min", "value"),
            State("resized-crop-scale-max", "value"),
            State("enable-random-affine", "value"),
            State("random-affine-probability", "value"),
            State("affine-degrees", "value"),
            State("affine-translate", "value"),
            State("affine-scale", "value"),
            State("enable-random-grayscale", "value"),
            State("random-grayscale-probability", "value"),
            State("enable-gaussian-blur", "value"),
            State("gaussian-blur-probability", "value"),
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
        if n_clicks is None:
            raise dash.exceptions.PreventUpdate

        try:
            return run_pipeline(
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