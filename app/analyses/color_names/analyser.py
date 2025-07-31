import json
from typing import List, Tuple, Union
from PIL import Image
import numpy as np
from collections import defaultdict
import webcolors

# Analysis metadata
name = "color_names"
description = "Convert hex colors to English color words and aggregate similar colors"
version = "1.0.0"
author = "Image Analysis Service"
tags = ["colors", "color-names", "aggregation", "image-analysis"]
enabled = True

# Input schema - this analysis depends on colors analysis
input_schema = {
    "type": "object",
    "properties": {
        "image_path": {
            "type": "string",
            "description": "Path to the image file to analyze"
        },
        "colors": {
            "type": "array",
            "items": {
                "type": "array",
                "items": [
                    {"type": "string", "description": "Hex color code"},
                    {"type": "number", "description": "Proportion of this color in the image"}
                ],
                "minItems": 2,
                "maxItems": 2
            },
            "description": "Output from colors analysis"
        }
    },
    "required": ["image_path", "colors"]
}

# Output schema - similar to colors but with color names instead of hex
output_schema = {
    "type": "array",
    "items": {
        "type": "array",
        "items": [
            {"type": "string", "description": "English color name"},
            {"type": "number", "description": "Aggregated proportion of this color in the image"}
        ],
        "minItems": 2,
        "maxItems": 2
    },
    "description": "List of dominant colors with their proportions, converted to English color names"
}

# Dependencies - this analysis depends on colors analysis
dependencies = ["colors"]

# Define our target color names and their representative hex values
TARGET_COLORS = {
    "red": "#ff0000",
    "pink": "#ff0080", 
    "orange": "#ff8000",
    "yellow": "#ffff00",
    "blue": "#0000ff",
    "purple": "#8000ff",
    "brown": "#8b4513",
    "tan": "#d2b48c",
    "black": "#000000",
    "white": "#ffffff",
    "grey": "#808080"
}

# Mapping from webcolors CSS3 names to our target colors
WEBCOLORS_TO_TARGET = {
    # Reds
    "red": "red",
    "darkred": "red",
    "crimson": "red",
    "firebrick": "red",
    "indianred": "red",
    "lightcoral": "red",
    "salmon": "red",
    "darksalmon": "red",
    "lightsalmon": "red",
    
    # Pinks
    "pink": "pink",
    "lightpink": "pink",
    "hotpink": "pink",
    "deeppink": "pink",
    "mediumvioletred": "pink",
    "palevioletred": "pink",
    
    # Oranges
    "orange": "orange",
    "darkorange": "orange",
    "orangered": "orange",
    
    # Yellows
    "yellow": "yellow",
    "gold": "yellow",
    "lightyellow": "yellow",
    "lemonchiffon": "yellow",
    "lightgoldenrodyellow": "yellow",
    "papayawhip": "yellow",
    "moccasin": "yellow",
    "peachpuff": "yellow",
    "palegoldenrod": "yellow",
    "khaki": "yellow",
    "darkkhaki": "yellow",
    
    # Blues
    "blue": "blue",
    "mediumblue": "blue",
    "darkblue": "blue",
    "midnightblue": "blue",
    "royalblue": "blue",
    "steelblue": "blue",
    "dodgerblue": "blue",
    "deepskyblue": "blue",
    "cornflowerblue": "blue",
    "skyblue": "blue",
    "lightskyblue": "blue",
    "lightsteelblue": "blue",
    "powderblue": "blue",
    "lightblue": "blue",
    "paleturquoise": "blue",
    "aquamarine": "blue",
    "mediumturquoise": "blue",
    "turquoise": "blue",
    "darkturquoise": "blue",
    "lightseagreen": "blue",
    "mediumaquamarine": "blue",
    "cadetblue": "blue",
    "darkcyan": "blue",
    "teal": "blue",
    "lightcyan": "blue",
    "cyan": "blue",
    
    # Purples
    "purple": "purple",
    "darkmagenta": "purple",
    "darkviolet": "purple",
    "darkorchid": "purple",
    "darkorchid": "purple",
    "mediumorchid": "purple",
    "thistle": "purple",
    "plum": "purple",
    "violet": "purple",
    "magenta": "purple",
    "fuchsia": "purple",
    "orchid": "purple",
    "mediumvioletred": "purple",
    "blueviolet": "purple",
    "darkviolet": "purple",
    "darkorchid": "purple",
    "mediumorchid": "purple",
    "mediumpurple": "purple",
    "mediumslateblue": "purple",
    "slateblue": "purple",
    "darkslateblue": "purple",
    "mediumslateblue": "purple",
    
    # Browns
    "brown": "brown",
    "maroon": "brown",
    "saddlebrown": "brown",
    "sienna": "brown",
    "chocolate": "brown",
    "darkgoldenrod": "brown",
    "peru": "brown",
    "rosybrown": "brown",
    "goldenrod": "brown",
    "darkgoldenrod": "brown",
    "burlywood": "brown",
    "wheat": "brown",
    "navajowhite": "brown",
    "bisque": "brown",
    "blanchedalmond": "brown",
    "cornsilk": "brown",
    
    # Tans
    "tan": "tan",
    "burlywood": "tan",
    "wheat": "tan",
    "navajowhite": "tan",
    "bisque": "tan",
    "blanchedalmond": "tan",
    "cornsilk": "tan",
    "oldlace": "tan",
    "floralwhite": "tan",
    "seashell": "tan",
    "ivory": "tan",
    "honeydew": "tan",
    "mintcream": "tan",
    "azure": "tan",
    "aliceblue": "tan",
    "ghostwhite": "tan",
    "snow": "tan",
    "whitesmoke": "tan",
    
    # Blacks
    "black": "black",
    
    # Whites
    "white": "white",
    "antiquewhite": "white",
    "aqua": "white",
    "azure": "white",
    "beige": "white",
    "cornsilk": "white",
    "eggshell": "white",
    "floralwhite": "white",
    "gainsboro": "white",
    "ghostwhite": "white",
    "honeydew": "white",
    "ivory": "white",
    "lavender": "white",
    "lavenderblush": "white",
    "lemonchiffon": "white",
    "linen": "white",
    "mintcream": "white",
    "mistyrose": "white",
    "moccasin": "white",
    "navajowhite": "white",
    "oldlace": "white",
    "papayawhip": "white",
    "peachpuff": "white",
    "seashell": "white",
    "snow": "white",
    "thistle": "white",
    "wheat": "white",
    "whitesmoke": "white",
    
    # Greys
    "gray": "grey",
    "grey": "grey",
    "darkgray": "grey",
    "darkgrey": "grey",
    "silver": "grey",
    "lightgray": "grey",
    "lightgrey": "grey",
    "dimgray": "grey",
    "dimgrey": "grey",
    "lightslategray": "grey",
    "lightslategrey": "grey",
    "slategray": "grey",
    "slategrey": "grey",
    "darkslategray": "grey",
    "darkslategrey": "grey"
}

def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert hex color to RGB tuple."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def color_distance(color1: Tuple[int, int, int], color2: Tuple[int, int, int]) -> float:
    """Calculate Euclidean distance between two RGB colors."""
    return sum((a - b) ** 2 for a, b in zip(color1, color2)) ** 0.5

def hex_to_color_name(hex_color: str) -> str:
    """
    Convert a hex color to the closest English color name from our target set.
    Uses webcolors for exact matches, then finds closest target color.
    """
    hex_color = hex_color.lower()
    
    # Try webcolors first for exact CSS3 matches
    try:
        webcolor_name = webcolors.hex_to_name(hex_color)
        # Map webcolor name to our target colors
        if webcolor_name in WEBCOLORS_TO_TARGET:
            return WEBCOLORS_TO_TARGET[webcolor_name]
    except ValueError:
        pass
    
    # Convert hex to RGB
    try:
        rgb = hex_to_rgb(hex_color)
    except:
        return 'grey'  # fallback
    
    # Find the closest target color
    min_distance = float('inf')
    closest_color = 'grey'  # default
    
    for color_name, target_hex in TARGET_COLORS.items():
        target_rgb = hex_to_rgb(target_hex)
        distance = color_distance(rgb, target_rgb)
        
        if distance < min_distance:
            min_distance = distance
            closest_color = color_name
    
    return closest_color

def analyse_image_color_names(image_path: str, colors_result: List[List[Union[str, float]]]) -> Union[List[List[Union[str, float]]], dict]:
    """
    Convert hex colors to English color names and aggregate similar colors.
    
    Args:
        image_path: Path to the image file (not used but required for interface)
        colors_result: Output from colors analysis - list of [hex_color, proportion] pairs
        
    Returns:
        List of [color_name, aggregated_proportion] pairs, sorted by proportion descending
    """
    try:
        # Aggregate colors by their English names
        color_aggregates = defaultdict(float)
        
        for hex_color, proportion in colors_result:
            color_name = hex_to_color_name(hex_color)
            color_aggregates[color_name] += proportion
        
        # Convert to list format and sort by proportion descending
        result = [[color_name, round(proportion, 3)] for color_name, proportion in color_aggregates.items()]
        result.sort(key=lambda x: x[1], reverse=True)
        
        return result
        
    except Exception as e:
        return {"error": str(e)}

def analyse_image(inputs: dict) -> dict:
    """
    Generic analysis function that can handle dependency inputs.
    """
    image_path = inputs.get("image_path")
    colors_result = inputs.get("colors")
    
    if not image_path:
        raise ValueError("image_path is required")
    if not colors_result:
        raise ValueError("colors dependency result is required")
    
    # Call the specific analysis function
    return analyse_image_color_names(image_path, colors_result) 