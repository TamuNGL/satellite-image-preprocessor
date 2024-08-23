import dash
import logging
from flask import Flask
import dash_bootstrap_components as dbc
from layout import create_layout
from callbacks import register_callbacks
from dash.dependencies import Input, Output

# Initialize Flask server
server = Flask(__name__)

# Initialize the Dash app with Bootstrap theme
app = dash.Dash(
    __name__,
    server=server,
    external_stylesheets=[dbc.themes.LUX, dbc.icons.FONT_AWESOME],
)

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Define the layout of the app
app.layout = create_layout()

# Register all callbacks
register_callbacks(app)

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