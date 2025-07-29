from PIL import Image
import numpy as np

# Analysis metadata
name = "brightness"
description = "Analyse the brightness levels in an image"
version = "1.0.0"
author = "Image Analysis Service"
tags = ["brightness", "image-analysis", "luminance"]
enabled = True

# Input schema
input_schema = {
    "type": "object",
    "properties": {
        "image_path": {
            "type": "string",
            "description": "Path to the image file to analyze"
        }
    },
    "required": ["image_path"]
}

# Output schema
output_schema = {
    "type": "object",
    "properties": {
        "average_brightness": {
            "type": "number",
            "description": "Average brightness value (0-255)"
        },
        "brightness_histogram": {
            "type": "array",
            "items": {"type": "number"},
            "description": "Histogram of brightness values"
        },
        "brightness_level": {
            "type": "string",
            "enum": ["dark", "medium", "bright"],
            "description": "Categorical brightness level"
        }
    },
    "required": ["average_brightness", "brightness_histogram", "brightness_level"]
}

# Dependencies (this analysis depends on colors analysis)
dependencies = ["colors"]


def analyse_image_brightness(image_path: str) -> dict:
    """
    Analyse the brightness levels in an image.
    Returns a dict with brightness analysis results.
    """
    try:
        # Open and convert to grayscale
        image = Image.open(image_path).convert('L')
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Calculate average brightness
        average_brightness = float(np.mean(img_array))
        
        # Calculate brightness histogram
        histogram, _ = np.histogram(img_array, bins=256, range=(0, 256))
        brightness_histogram = histogram.tolist()
        
        # Determine brightness level
        if average_brightness < 85:
            brightness_level = "dark"
        elif average_brightness < 170:
            brightness_level = "medium"
        else:
            brightness_level = "bright"
        
        return {
            "average_brightness": round(average_brightness, 2),
            "brightness_histogram": brightness_histogram,
            "brightness_level": brightness_level
        }
        
    except Exception as e:
        return {"error": str(e)}

def analyse_image(inputs: dict) -> dict:
    """
    Generic analysis function that can handle dependency inputs.
    """
    image_path = inputs.get("image_path")
    if not image_path:
        raise ValueError("image_path is required")
    
    # Call the specific analysis function
    return analyse_image_brightness(image_path) 