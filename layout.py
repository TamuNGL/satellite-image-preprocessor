import dash_bootstrap_components as dbc
from dash import dcc, html


def create_layout():

    # Create a switch for light/dark mode
    color_mode_switch = html.Span(
        [
            dbc.Label(className="fa fa-moon", html_for="switch"),
            dbc.Switch(
                id="switch",
                value=False,
                className="d-inline-block ms-1",
                persistence=True,
            ),
            dbc.Label(className="fa fa-sun", html_for="switch"),
        ]
    )

    layout = dbc.Container(
        [
            color_mode_switch,
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.H1(
                                "Satellite Image Preprocessor",
                                className="text-center my-4",
                            ),
                            html.Hr(),
                            # Section 1: File Inputs
                            html.H3("File Inputs"),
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
                                                    value="data/geodata.geojson",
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
                                                    value="data/images",
                                                ),
                                                width=10,
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                ]
                            ),
                            html.Hr(),
                            # Section 2: Image Processing Options
                            html.H3("Image Processing Options"),
                            dbc.Form(
                                [
                                    # Enable cropping switch
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.Switch(
                                                    id="enable-cropping",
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
                                                    dbc.Label(
                                                        "Cropped Images Output", width=2
                                                    ),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="input-crop-image-dir",
                                                            type="text",
                                                            placeholder="Enter path to cropped image directory",
                                                            persistence=True,
                                                            persistence_type="local",
                                                            value="data/cropped_images",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="crop-image-dir-container",
                                                style={
                                                    "display": "none"
                                                },  # Initially hidden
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
                                                style={
                                                    "display": "none"
                                                },  # Initially hidden
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                    # Save transformed images switch
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.Switch(
                                                    id="save-transformed",
                                                    persistence=True,
                                                    persistence_type="local",
                                                ),
                                                width=2,
                                            ),
                                            dbc.Col(
                                                dbc.Label(
                                                    "Save Transformed Images",
                                                    className="form-check-label",
                                                    html_for="save-transformed",
                                                ),
                                                width=10,
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                    # transformed images output directory input
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label(
                                                        "Transformed Images Output",
                                                        width=2,
                                                    ),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="input-save-dir",
                                                            type="text",
                                                            placeholder="Enter path to transformed images directory",
                                                            persistence=True,
                                                            persistence_type="local",
                                                            value="data/transformed_images",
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
                                    # Number of transformed images input
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label(
                                                        "Number of Transformed Images",
                                                        width=2,
                                                    ),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="num-transformed-images",
                                                            type="number",
                                                            value=5,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="num-transformed-images-container",
                                                style={"display": "none"},
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                    # Batch size
                                    dbc.Row(
                                        [
                                            dbc.Label("Batch Size for DataLoader", width=2),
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
                                ]
                            ),
                            html.Hr(),
                            # Section 3: Transformation Settings
                            html.H3("Transformation Settings"),
                            dbc.Form(
                                [
                                    # Enable resize switch
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.Switch(
                                                    id="enable-resize",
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
                                                    dbc.Label(
                                                        "Image Size/Resize", width=2
                                                    ),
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
                                    # Probability input for Horizontal Flip
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label("Probability", width=2),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="horizontal-flip-probability",
                                                            type="number",
                                                            value=0.5,
                                                            min=0,
                                                            max=1,
                                                            step=0.1,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="horizontal-flip-probability-container",
                                                style={"display": "none"},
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
                                    # Probability input for Vertical Flip
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label("Probability", width=2),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="vertical-flip-probability",
                                                            type="number",
                                                            value=0.5,
                                                            min=0,
                                                            max=1,
                                                            step=0.1,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="vertical-flip-probability-container",
                                                style={"display": "none"},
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
                                    # Probability input for Color Jitter
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label("Probability", width=2),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="color-jitter-probability",
                                                            type="number",
                                                            value=0.5,
                                                            min=0,
                                                            max=1,
                                                            step=0.1,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="color-jitter-probability-container",
                                                style={"display": "none"},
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
                                    # Probability input for Rotation
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label("Probability", width=2),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="rotation-probability",
                                                            type="number",
                                                            value=0.5,
                                                            min=0,
                                                            max=1,
                                                            step=0.1,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="rotation-probability-container",
                                                style={"display": "none"},
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                    # Rotation degrees input
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label(
                                                        "Rotation Degrees", width=2
                                                    ),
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
                                    # Probability input for Random Resized Crop
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label("Probability", width=2),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="random-resized-crop-probability",
                                                            type="number",
                                                            value=0.5,
                                                            min=0,
                                                            max=1,
                                                            step=0.1,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="random-resized-crop-probability-container",
                                                style={"display": "none"},
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                    # Random Resized Crop scale input
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label(
                                                        "Resized Crop Scale Min",
                                                        width=2,
                                                    ),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="resized-crop-scale-min",
                                                            type="number",
                                                            value=0.8,
                                                            persistence=True,
                                                            persistence_type="local",
                                                            step=0.01,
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
                                                    dbc.Label(
                                                        "Resized Crop Scale Max",
                                                        width=2,
                                                    ),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="resized-crop-scale-max",
                                                            type="number",
                                                            value=1.0,
                                                            persistence=True,
                                                            persistence_type="local",
                                                            step=0.01,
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
                                    # Probability input for Random Affine
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label("Probability", width=2),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="random-affine-probability",
                                                            type="number",
                                                            value=0.5,
                                                            min=0,
                                                            max=1,
                                                            step=0.1,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="random-affine-probability-container",
                                                style={"display": "none"},
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                    # Affine degrees input
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label(
                                                        "Affine Degrees", width=2
                                                    ),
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
                                                    dbc.Label(
                                                        "Affine Translate", width=2
                                                    ),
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
                                    # Probability input for Random Grayscale
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label("Probability", width=2),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="random-grayscale-probability",
                                                            type="number",
                                                            value=0.1,
                                                            min=0,
                                                            max=1,
                                                            step=0.1,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="random-grayscale-probability-container",
                                                style={"display": "none"},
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
                                    # Probability input for Gaussian Blur
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label("Probability", width=2),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="gaussian-blur-probability",
                                                            type="number",
                                                            value=0.5,
                                                            min=0,
                                                            max=1,
                                                            step=0.1,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="gaussian-blur-probability-container",
                                                style={"display": "none"},
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                    # Gaussian Blur kernel size input
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label(
                                                        "Gaussian Blur Kernel Size",
                                                        width=2,
                                                    ),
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
                                                    dbc.Label(
                                                        "Gaussian Blur Sigma", width=2
                                                    ),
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
                                ]
                            ),
                            html.Hr(),
                            # Section 4: Visualizations
                            html.H3("Visualizations"),
                            dbc.Form(
                                [
                                    # Visualize image sample switch
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.Switch(
                                                    id="visualize-image-sample",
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
                                                    dbc.Label(
                                                        "Sample Image to visualize",
                                                        width=2,
                                                    ),
                                                    dbc.Col(
                                                        dcc.Upload(
                                                            id="upload-sample-image",
                                                            children=html.Div(
                                                                [
                                                                    "Drag and Drop or ",
                                                                    html.A(
                                                                        "Select Sample Image"
                                                                    ),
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
                                    # Visualize transformations switch
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                dbc.Switch(
                                                    id="visualize-transformations",
                                                    persistence=True,
                                                    persistence_type="local",
                                                ),
                                                width=2,
                                            ),
                                            dbc.Col(
                                                dbc.Label(
                                                    "Visualize Transformations",
                                                    className="form-check-label",
                                                    html_for="visualize-transformations",
                                                ),
                                                width=10,
                                            ),
                                        ],
                                        className="mb-3",
                                    ),
                                    # Number of transformed visualizations input
                                    dbc.Row(
                                        [
                                            html.Div(
                                                [
                                                    dbc.Label(
                                                        "Number of Transformed Visualizations",
                                                        width=2,
                                                    ),
                                                    dbc.Col(
                                                        dbc.Input(
                                                            id="num-transformed-visualizations",
                                                            type="number",
                                                            value=5,
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        width=10,
                                                    ),
                                                ],
                                                id="num-transformed-visualizations-container",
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
                                ]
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
                                id="loading-image-sample-graph",
                                children=[
                                    html.Div(
                                        dcc.Graph(id="image-graph"),
                                        style={"display": "none"},
                                        id="image-sample-graph-div",
                                    )
                                ],
                                type="cube",
                                color="black",
                                style={"display": "none"},
                            ),
                            dcc.Loading(
                                id="loading-transformation-graph",
                                children=[
                                    html.Div(
                                        dcc.Graph(
                                            id="transformation-graph",
                                            style={"width": "100%"},
                                        ),
                                        style={"display": "none"},
                                        id="transformed-images-graph-div",
                                    )
                                ],
                                type="cube",
                                color="black",
                                style={"display": "none"},
                            ),
                            dcc.Loading(
                                id="loading-class-distribution-graph",
                                children=[
                                    html.Div(
                                        dcc.Graph(id="class-distribution-graph"),
                                        style={"display": "none"},
                                        id="class_distribution-graph-div",
                                    )
                                ],
                                type="cube",
                                color="black",
                            ),
                        ],
                        width=8,
                        className="d-flex flex-column align-items-center",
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
                                            "display": "none",
                                        },
                                    )
                                ],
                                type="cube",
                                color="black",
                                style={"display": "none"},
                            )
                        ],
                        width=8,
                        className="d-flex flex-column align-items-center",
                        style={"display": "None"},
                        id="folium-map-col",
                    )
                ],
                justify="center",
                id="folium-map-row",
                style={"display": "none"},
            ),
        ],
        fluid=True,
    )

    return layout
