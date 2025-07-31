import json
from typing import List, Tuple, Union
from PIL import Image
import numpy as np
from collections import defaultdict
import webcolors
import colorsys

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
    "green": "#00ff00",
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
    "orangered": "red",
    "tomato": "red",
    "coral": "red",
    "lightcoral": "red",
    "mistyrose": "red",
    "seashell": "red",
    "lavenderblush": "red",
    "palevioletred": "red",
    "hotpink": "red",
    "deeppink": "red",
    "mediumvioletred": "red",
    "maroon": "red",
    "brown": "red",
    "saddlebrown": "red",
    "sienna": "red",
    "chocolate": "red",
    "darkgoldenrod": "red",
    "peru": "red",
    "rosybrown": "red",
    "goldenrod": "red",
    "darkgoldenrod": "red",
    "burlywood": "red",
    "wheat": "red",
    "navajowhite": "red",
    "bisque": "red",
    "blanchedalmond": "red",
    "cornsilk": "red",
    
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
    "goldenrod": "yellow",
    "darkgoldenrod": "yellow",
    "orange": "yellow",
    "darkorange": "yellow",
    "wheat": "yellow",
    "navajowhite": "yellow",
    "bisque": "yellow",
    "blanchedalmond": "yellow",
    "cornsilk": "yellow",
    "oldlace": "yellow",
    "floralwhite": "yellow",
    "seashell": "yellow",
    "ivory": "yellow",
    "honeydew": "yellow",
    "mintcream": "yellow",
    "azure": "yellow",
    "aliceblue": "yellow",
    "ghostwhite": "yellow",
    "snow": "yellow",
    "whitesmoke": "yellow",
    
    # Greens
    "green": "green",
    "lime": "green",
    "limegreen": "green",
    "forestgreen": "green",
    "greenyellow": "green",
    "darkgreen": "green",
    "darkolivegreen": "green",
    "darkseagreen": "green",
    "lightgreen": "green",
    "palegreen": "green",
    "mediumspringgreen": "green",
    "springgreen": "green",
    "seagreen": "green",
    "mediumseagreen": "green",
    "mediumaquamarine": "green",
    "aquamarine": "green",
    "lightseagreen": "green",
    "mediumturquoise": "green",
    "turquoise": "green",
    "darkturquoise": "green",
    "teal": "green",
    "darkcyan": "green",
    "lightcyan": "green",
    "cyan": "green",
    "paleturquoise": "green",
    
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

def rgb_to_hsv(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """Convert RGB to HSV."""
    r, g, b = [x/255.0 for x in rgb]
    return colorsys.rgb_to_hsv(r, g, b)

def color_distance(color1: Tuple[int, int, int], color2: Tuple[int, int, int]) -> float:
    """Calculate perceptual distance between two RGB colors using HSV."""
    hsv1 = rgb_to_hsv(color1)
    hsv2 = rgb_to_hsv(color2)
    
    # Calculate distance in HSV space (more perceptually accurate)
    h_diff = min(abs(hsv1[0] - hsv2[0]), 1.0 - abs(hsv1[0] - hsv2[0])) * 2  # Handle hue wrap-around
    s_diff = abs(hsv1[1] - hsv2[1])
    v_diff = abs(hsv1[2] - hsv2[2])
    
    # Special case: if input color has high saturation (>0.5), heavily weight hue
    # This prevents reds from being classified as white
    if hsv1[1] > 0.5:
        return (h_diff * 0.9 + s_diff * 0.08 + v_diff * 0.02)
    else:
        # For colors with low saturation, weight value more heavily
        saturation_factor = hsv1[1]
        hue_weight = 0.7 + (saturation_factor * 0.3)
        value_weight = 0.1 + ((1 - saturation_factor) * 0.4)
        saturation_weight = 1.0 - hue_weight - value_weight
        return (h_diff * hue_weight + s_diff * saturation_weight + v_diff * value_weight)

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

def analyse_image(inputs: dict) -> Union[List[List[Union[str, float]]], dict]:
    """
    Convert hex colors to English color names and aggregate similar colors.
    
    Args:
        inputs: Dictionary containing 'image_path' and 'colors' keys
        
    Returns:
        List of [color_name, aggregated_proportion] pairs, sorted by proportion descending
    """
    try:
        image_path = inputs.get("image_path")
        colors_result = inputs.get("colors")
        
        if not image_path:
            raise ValueError("image_path is required")
        if not colors_result:
            raise ValueError("colors dependency result is required")
        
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