import json
from typing import List, Tuple, Union
from PIL import Image
import numpy as np
from collections import defaultdict
import colorsys
from colormath.color_objects import LabColor, sRGBColor
from colormath.color_conversions import convert_color
from colormath.color_diff import delta_e_cie2000

# Analysis metadata
name = "color_names"
description = "Convert hex colors to English color words using CIELAB color space matching"
version = "2.0.0"
author = "Image Analysis Service"
tags = ["colors", "color-names", "aggregation", "image-analysis", "cielab"]
enabled = False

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

# 20 well-distributed named colors in CIELAB space
# These colors are chosen to provide good coverage across the perceptual color space
TARGET_COLORS = {
    "red": "#e31a1c",           # Bright red
    "crimson": "#dc143c",       # Deep red
    "orange": "#ff8c00",        # Dark orange
    "amber": "#ffbf00",         # Golden yellow
    "yellow": "#ffff00",        # Pure yellow
    "lime": "#32cd32",          # Lime green
    "green": "#228b22",         # Forest green
    "teal": "#008080",          # Teal
    "cyan": "#00ffff",          # Cyan
    "blue": "#0000ff",          # Pure blue
    "navy": "#000080",          # Navy blue
    "purple": "#800080",        # Purple
    "magenta": "#ff00ff",       # Magenta
    "pink": "#ffc0cb",          # Light pink
    "brown": "#8b4513",         # Saddle brown
    "tan": "#d2b48c",          # Tan
    "beige": "#f5f5dc",        # Beige
    "grey": "#808080",          # Grey
    "white": "#ffffff",         # White
    "black": "#000000"          # Black
}

def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert hex color to RGB tuple."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_lab(rgb: Tuple[int, int, int]) -> LabColor:
    """Convert RGB to CIELAB color space."""
    r, g, b = [x/255.0 for x in rgb]
    rgb_color = sRGBColor(r, g, b)
    return convert_color(rgb_color, LabColor)

def hex_to_lab(hex_color: str) -> LabColor:
    """Convert hex color to CIELAB color space."""
    rgb = hex_to_rgb(hex_color)
    return rgb_to_lab(rgb)

def color_distance_lab(color1: Tuple[int, int, int], color2: Tuple[int, int, int]) -> float:
    """
    Calculate perceptual distance between two RGB colors using CIELAB color space.
    Uses Euclidean distance in CIELAB space for perceptual color difference.
    """
    lab1 = rgb_to_lab(color1)
    lab2 = rgb_to_lab(color2)
    
    # Calculate Euclidean distance in CIELAB space
    # CIELAB is perceptually uniform, so Euclidean distance is meaningful
    l_diff = lab1.lab_l - lab2.lab_l
    a_diff = lab1.lab_a - lab2.lab_a
    b_diff = lab1.lab_b - lab2.lab_b
    
    return (l_diff**2 + a_diff**2 + b_diff**2)**0.5

def hex_to_color_name(hex_color: str) -> str:
    """
    Convert a hex color to the closest English color name using CIELAB color space.
    """
    hex_color = hex_color.lower()
    
    # Convert hex to RGB
    try:
        rgb = hex_to_rgb(hex_color)
    except:
        return 'grey'  # fallback
    
    # Find the closest target color using CIELAB distance
    min_distance = float('inf')
    closest_color = 'grey'  # default
    
    for color_name, target_hex in TARGET_COLORS.items():
        target_rgb = hex_to_rgb(target_hex)
        distance = color_distance_lab(rgb, target_rgb)
        
        if distance < min_distance:
            min_distance = distance
            closest_color = color_name
    
    return closest_color

def analyse_image(inputs: dict) -> Union[List[List[Union[str, float]]], dict]:
    """
    Convert hex colors to English color names using CIELAB color space matching.
    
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
