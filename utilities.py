import base64
import logging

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