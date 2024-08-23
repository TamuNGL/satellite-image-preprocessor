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
    assets_folder='assets' 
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
                                        html.Div(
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
                                            id="crop-image-dir-container",
                                            style={"display": "none"},  # Initially hidden
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Crop size input
                                dbc.Row(
                                    [
                                        html.Div(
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
                                            id="crop-size-container",
                                            style={"display": "none"},  # Initially hidden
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
                                        html.Div(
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
                                            id="save-dir-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Number of augmented images input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Number of Augmented Images", width=2),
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
                                            id="num-augmented-images-container",
                                            style={"display": "none"},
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

                                # Enable resize switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-resize",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Resize",
                                                className="form-check-label",
                                                html_for="enable-resize",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Resize image size input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Resize Image Size", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="resize-image-size",
                                                        type="number",
                                                        value=256,
                                                        persistence=True,
                                                        persistence_type="local",
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="resize-image-size-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),

                                # Enable horizontal flip switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-horizontal-flip",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Horizontal Flip",
                                                className="form-check-label",
                                                html_for="enable-horizontal-flip",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Enable vertical flip switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-vertical-flip",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Vertical Flip",
                                                className="form-check-label",
                                                html_for="enable-vertical-flip",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Enable ColorJitter switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-color-jitter",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Color Jitter",
                                                className="form-check-label",
                                                html_for="enable-color-jitter",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Brightness input for ColorJitter
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Brightness", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="brightness",
                                                        type="number",
                                                        value=0.1,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.1,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="brightness-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Contrast input for ColorJitter
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Contrast", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="contrast",
                                                        type="number",
                                                        value=0.1,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.1,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="contrast-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Saturation input for ColorJitter
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Saturation", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="saturation",
                                                        type="number",
                                                        value=0.1,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.1,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="saturation-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Hue input for ColorJitter
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Hue", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="hue",
                                                        type="number",
                                                        value=0.1,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.1,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="hue-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Enable rotation switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-rotation",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Rotation",
                                                className="form-check-label",
                                                html_for="enable-rotation",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Rotation degrees input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Rotation Degrees", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="rotation-degrees",
                                                        type="number",
                                                        value=10,
                                                        persistence=True,
                                                        persistence_type="local",
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="rotation-degrees-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Enable Random Resized Crop switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-random-resized-crop",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Random Resized Crop",
                                                className="form-check-label",
                                                html_for="enable-random-resized-crop",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Random Resized Crop scale input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Resized Crop Scale Min", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="resized-crop-scale-min",
                                                        type="number",
                                                        value=0.9,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.1,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="resized-crop-scale-min-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Resized Crop Scale Max", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="resized-crop-scale-max",
                                                        type="number",
                                                        value=1.0,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.1,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="resized-crop-scale-max-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Enable Random Affine Transform switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-random-affine",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Random Affine",
                                                className="form-check-label",
                                                html_for="enable-random-affine",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Affine degrees input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Affine Degrees", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="affine-degrees",
                                                        type="number",
                                                        value=15,
                                                        persistence=True,
                                                        persistence_type="local",
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="affine-degrees-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Affine translate input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Affine Translate", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="affine-translate",
                                                        type="number",
                                                        value=0.05,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.01,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="affine-translate-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Affine scale input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Affine Scale", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="affine-scale",
                                                        type="number",
                                                        value=0.9,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.1,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="affine-scale-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Enable Random Grayscale switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-random-grayscale",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Random Grayscale",
                                                className="form-check-label",
                                                html_for="enable-random-grayscale",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Enable Gaussian Blur switch
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            dbc.Switch(
                                                id="enable-gaussian-blur",
                                                className="form-check-input",
                                                persistence=True,
                                                persistence_type="local",
                                            ),
                                            width=2,
                                        ),
                                        dbc.Col(
                                            dbc.Label(
                                                "Enable Gaussian Blur",
                                                className="form-check-label",
                                                html_for="enable-gaussian-blur",
                                            ),
                                            width=10,
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Gaussian Blur kernel size input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Gaussian Blur Kernel Size", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="gaussian-blur-kernel",
                                                        type="number",
                                                        value=3,
                                                        persistence=True,
                                                        persistence_type="local",
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="gaussian-blur-kernel-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Gaussian Blur sigma input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Gaussian Blur Sigma", width=2),
                                                dbc.Col(
                                                    dbc.Input(
                                                        id="gaussian-blur-sigma",
                                                        type="number",
                                                        value=0.1,
                                                        persistence=True,
                                                        persistence_type="local",
                                                        step=0.1,
                                                    ),
                                                    width=10,
                                                ),
                                            ],
                                            id="gaussian-blur-sigma-container",
                                            style={"display": "none"},
                                        ),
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
                                # Sample image upload
                                dbc.Row(
                                    [
                                        html.Div(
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
                                            id="sample-image-upload-container",
                                            style={"display": "none"},
                                        ),
                                    ],
                                    className="mb-3",
                                ),
                                # Display for sample image filename
                                dbc.Row(
                                    [
                                        html.Div(
                                            dbc.Col(
                                                html.Div(
                                                    id="sample-image-display",
                                                    style={
                                                        "marginTop": 10,
                                                        "textAlign": "center",
                                                    },
                                                ),
                                                width={"size": 10, "offset": 2},
                                            ),
                                            id="sample-image-display-container",
                                            style={"display": "none"},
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
                                # Number of augmented visualizations input
                                dbc.Row(
                                    [
                                        html.Div(
                                            [
                                                dbc.Label("Number of Augmented Visualizations", width=2),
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
                                            id="num-augmented-visualizations-container",
                                            style={"display": "none"},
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
@app.callback(
    [
        Output("sample-image-upload-container", "style"),
        Output("sample-image-display-container", "style"),
    ],
    Input("visualize-image-sample", "value"),
)
def toggle_sample_image_fields(visualize_image_sample):
    if visualize_image_sample:
        return {"display": "flex"}, {"display": "flex"}
    else:
        return {"display": "none"}, {"display": "none"}
@app.callback(
    Output("num-augmented-visualizations-container", "style"),
    Input("visualize-augmentations", "value"),
)
def toggle_augmented_visualizations_field(visualize_augmentations):
    if visualize_augmentations:
        return {"display": "flex"}
    else:
        return {"display": "none"}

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
    # Check if the pipeline run button was clicked
    if n_clicks is None:
        raise dash.exceptions.PreventUpdate

    # Define the image augmentation transformations
    augmentations = []
    
    if enable_resize:
        augmentations.append(transforms.Resize((resize_image_size, resize_image_size)))
    
    if enable_horizontal_flip:
        augmentations.append(transforms.RandomHorizontalFlip())

    if enable_vertical_flip:
        augmentations.append(transforms.RandomVerticalFlip())

    if enable_color_jitter:
        augmentations.append(
            transforms.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue,
            )
        )

    if enable_rotation:
        augmentations.append(transforms.RandomRotation(degrees=rotation_degrees))

    if enable_random_resized_crop:
        augmentations.append(
            RandomResizedCropFunctional(
                (image_size, image_size),
                scale=(resized_crop_scale_min, resized_crop_scale_max),
            )
        )

    if enable_random_affine:
        augmentations.append(
            RandomAffineFunctional(
                degrees=affine_degrees,
                translate=(affine_translate, affine_translate),
                scale=(affine_scale, 1.0 / affine_scale),
            )
        )

    if enable_random_grayscale:
        augmentations.append(transforms.RandomGrayscale(p=0.1))

    if enable_gaussian_blur:
        augmentations.append(
            transforms.GaussianBlur(
                kernel_size=(gaussian_blur_kernel, gaussian_blur_kernel),
                sigma=(gaussian_blur_sigma, gaussian_blur_sigma),
            )
        )

    augmentations = transforms.Compose(augmentations)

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
    app.run_server(debug=True)