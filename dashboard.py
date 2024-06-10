import dash
import base64
import logging
import os
import geopandas as gpd
import plotly.express as px
import dash_bootstrap_components as dbc
from dash import dcc, html
from dash.dependencies import Input, Output, State
from torchvision import transforms
from image_augmentation import RandomAffineFunctional, RandomResizedCropFunctional
from preprocessor import SatelliteImagePreprocessor
from constants import category_mapping
import folium
import traceback
from flask import Flask


# Initialize Flask server
server = Flask(__name__)

# Initialize the Dash app with Bootstrap theme
app = dash.Dash(
    __name__,
    server=server,
    external_stylesheets=[dbc.themes.LUX, dbc.icons.FONT_AWESOME],
)

# Create a switch for light/dark mode
color_mode_switch = html.Span(
    [
        dbc.Label(className="fa fa-moon", html_for="switch"),
        dbc.Switch(
            id="switch", value=False, className="d-inline-block ms-1", persistence=True
        ),
        dbc.Label(className="fa fa-sun", html_for="switch"),
    ]
)

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Define the layout of the app
app.layout = dbc.Container(
    [
        color_mode_switch,
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.H1(
                            "Satellite Image Preprocessor", className="text-center my-4"
                        ),
                        dbc.Form(
                            [
                                # GeoJSON file input
                                dbc.Row(
                                    [
                                        dbc.Label("GeoJSON File Input", width=2),
                                        dbc.Col(
                                            dbc.Input(
                                                id="input-geojson-file",
                                                type="text",
                                                placeholder="Enter path to GeoJSON file",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Image directory input
                                dbc.Row(
                                    [
                                        dbc.Label("Images Input", width=2),
                                        dbc.Col(
                                            dbc.Input(
                                                id="input-image-dir",
                                                type="text",
                                                placeholder="Enter path to image directory",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Enable cropping switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-cropping",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Cropping",
                                                className="form-check-label",
                                                html_for="enable-cropping",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Cropped images output directory input
                                dbc.Row(
                                    [
                                        dbc.Label("Cropped Images Output", width=2),
                                        dbc.Col(
                                            dbc.Input(
                                                id="input-crop-image-dir",
                                                type="text",
                                                placeholder="Enter path to cropped image directory",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Crop size input
                                dbc.Row(
                                    [
                                        dbc.Label("Crop Size", width=2),
                                        dbc.Col(
                                            dbc.Input(
                                                id="crop-size",
                                                type="number",
                                                value=256,
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Save augmented images switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="save-augmented",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Save Augmented Images",
                                                className="form-check-label",
                                                html_for="save-augmented",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Augmented images output directory input
                                dbc.Row(
                                    [
                                        dbc.Label("Augmented Images Output", width=2),
                                        dbc.Col(
                                            dbc.Input(
                                                id="input-save-dir",
                                                type="text",
                                                placeholder="Enter path to augmented image directory",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Number of augmented images input
                                dbc.Row(
                                    [
                                        dbc.Label(
                                            "Number of Augmented Images", width=2
                                        ),
                                        dbc.Col(
                                            dbc.Input(
                                                id="num-augmented-images",
                                                type="number",
                                                value=5,
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Image size input
                                dbc.Row(
                                    [
                                        dbc.Label("Image Size/Resize", width=2),
                                        dbc.Col(
                                            dbc.Input(
                                                id="image-size",
                                                type="number",
                                                value=256,
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Batch size input for CNN
                                dbc.Row(
                                    [
                                        dbc.Label("Batch Size for CNN", width=2),
                                        dbc.Col(
                                            dbc.Input(
                                                id="batch-size",
                                                type="number",
                                                value=16,
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Sample image upload
                                dbc.Row(
                                    [
                                        dbc.Label("Sample Image to visualize", width=2),
                                        dbc.Col(
                                            dcc.Upload(
                                                id="upload-sample-image",
                                                children=html.Div(
                                                    [
                                                        "Drag and Drop or ",
                                                        html.A("Select Sample Image"),
                                                    ]
                                                ),
                                                style={
                                                    "width": "100%",
                                                    "height": "60px",
                                                    "lineHeight": "60px",
                                                    "borderWidth": "1px",
                                                    "borderStyle": "dashed",
                                                    "borderRadius": "5px",
                                                    "textAlign": "center",
                                                    "margin": "10px",
                                                },
                                                multiple=False,
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Display for sample image filename
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            html.Div(
                                                id="sample-image-display",
                                                style={
                                                    "marginTop": 10,
                                                    "textAlign": "center",
                                                },
                                            ),
                                            width={"size": 10, "offset": 2},
                                        )
                                    ],
                                    className="mb-3",
                                ),
                                # Visualize image sample switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="visualize-image-sample",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Visualize Image Sample",
                                                className="form-check-label",
                                                html_for="visualize-image-sample",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Visualize augmentations switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="visualize-augmentations",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Visualize Augmentations",
                                                className="form-check-label",
                                                html_for="visualize-augmentations",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Visualize class distribution switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="visualize-class-distribution",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Visualize Class Distribution",
                                                className="form-check-label",
                                                html_for="visualize-class-distribution",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Visualize map switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="visualize-map",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Visualize Map",
                                                className="form-check-label",
                                                html_for="visualize-map",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Number of augmented visualizations input
                                dbc.Row(
                                    [
                                        dbc.Label(
                                            "Number of Augmented Visualizations",
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Input(
                                                id="num-augmented-visualizations",
                                                type="number",
                                                value=5,
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Run pipeline button
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Button(
                                                "Run Pipeline",
                                                id="run-pipeline",
                                                color="primary",
                                                className="mr-2",
                                            ),
                                            width={"size": 4, "offset": 4},
                                        )
                                    ],
                                    className="text-center",
                                ),
                                # Loading output display
                                html.Div(
                                    dcc.Loading(
                                        id="loading-output",
                                        children=[html.Div(id="pipeline-output")],
                                        type="default",
                                        color="black",
                                    ),
                                    className="mt-4 d-flex justify-content-center",
                                ),
                            ]
                        ),
                    ],
                    width=8,
                    className="mx-auto",
                )
            ],
            className="mb-5",
        ),
        # Graph display rows
        dbc.Row(
            [
                dbc.Col(
                    [
                        dcc.Loading(
                            id="loading-graphs",
                            children=[html.Div(dcc.Graph(id="image-graph"))],
                            type="cube",
                            color="black",
                        ),
                        dcc.Loading(
                            id="loading-augmentation-graph",
                            children=[
                                html.Div(
                                    dcc.Graph(
                                        id="augmentation-graph", style={"width": "100%"}
                                    )
                                )
                            ],
                            type="cube",
                            color="black",
                        ),
                        dcc.Loading(
                            id="loading-class-distribution",
                            children=[
                                html.Div(dcc.Graph(id="class-distribution-graph"))
                            ],
                            type="cube",
                            color="black",
                        ),
                    ],
                    width=8,
                    className="d-flex flex-column align-items-center",
                    style={"padding": "0"},
                )
            ],
            justify="center",
        ),
        # Folium map display row
        dbc.Row(
            [
                dbc.Col(
                    [
                        dcc.Loading(
                            id="loading-folium-map",
                            children=[
                                html.Iframe(
                                    id="folium-map",
                                    width="1415",
                                    height="800",
                                    style={
                                        "marginBottom": "50px",
                                        "marginTop": "0px",
                                        "paddingTop": "0px",
                                    },
                                )
                            ],
                            type="cube",
                            color="black",
                        )
                    ],
                    width=8,
                    className="d-flex flex-column align-items-center",
                    style={"padding": "0"},
                )
            ],
            justify="center",
            id="folium-map-row",
            style={"display": "none"},
        ),
    ],
    fluid=True,
)


# Function to parse uploaded file contents
def parse_contents(contents, filename):
    content_type, content_string = contents.split(",")

    decoded = base64.b64decode(content_string)
    try:
        if "geojson" in filename:
            return decoded.decode("utf-8")
        else:
            return decoded
    except Exception as e:
        logging.error("Error processing file: %s", e)
        return None


# Callback to display the selected sample image filename
@app.callback(
    Output("sample-image-display", "children"), Input("upload-sample-image", "filename")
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
    ],
)
def run_pipeline(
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
):
    # Check if the pipeline run button was clicked
    if n_clicks is None:
        raise dash.exceptions.PreventUpdate

    # Define the image augmentation transformations
    augmentations = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1
            ),
            transforms.RandomRotation(degrees=10),
            RandomResizedCropFunctional((image_size, image_size), scale=(0.9, 1.0)),
            RandomAffineFunctional(
                degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)
            ),
            transforms.RandomGrayscale(p=0.1),
            transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 1)),
        ]
    )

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
            augmentations,
            image_size=(image_size, image_size),
            crop_size=(crop_size, crop_size) if enable_cropping else None,
            enable_cropping=enable_cropping,
            crop_image_dir=crop_image_dir,
            save_dir=save_dir,
            save_augmented=save_augmented,
        )
        pipeline.load_dataset().clean_data().extract_bounding_boxes().categorize_objects().crop_and_update()

        fig_image = None
        fig_augmented = None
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

        # Visualize augmentations if requested
        if visualize_augmentations:
            fig_augmented = pipeline.visualize_augmented_images(
                num_augmented_visualizations
            )
        if save_augmented:
            pipeline.save_augmented_data(num_augmented_images)

        # Create dataloader and visualize class distribution if requested
        dataloader = pipeline.create_dataloader(batch_size=batch_size)
        images, bboxes = next(iter(dataloader))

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
            m = folium.Map(location=center_coords, zoom_start=12)

            for _, row in grouped_gdf.iterrows():
                folium.Marker(
                    location=[row.geometry.centroid.y, row.geometry.centroid.x],
                    popup=f"Image ID: {row['image_id']}",
                ).add_to(m)

            folium_map_html = m._repr_html_()
            folium_map_row_style = {"display": "flex"}

        # Determine which graphs to display
        image_graph_style = {"display": "block"} if fig_image else {"display": "none"}
        augmentation_graph_style = (
            {"display": "block"} if fig_augmented else {"display": "none"}
        )
        class_distribution_graph_style = (
            {"display": "block"} if fig_class_distribution else {"display": "none"}
        )

        return (
            f"Pipeline executed successfully. Image shape: {images.shape}",
            image_graph_style,
            fig_image or {},
            augmentation_graph_style,
            fig_augmented or {},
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


# Client-side callback to update the Bootstrap global light/dark color mode
app.clientside_callback(
    """
    function(switchOn) {
       document.documentElement.setAttribute('data-bs-theme', switchOn ? 'light' : 'dark');
       return window.dash_clientside.no_update;
    }
    """,
    Output("switch", "id"),
    Input("switch", "value"),
)


if __name__ == "__main__":
    app.run_server(debug=False)
