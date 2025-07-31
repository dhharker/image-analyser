import json
from typing import List, Tuple, Union
from PIL import Image
import numpy as np
from collections import defaultdict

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

# Define the color mapping from hex to English words
COLOR_MAPPING = {
    # Red family
    "red": ["#ff0000", "#ff1111", "#ff2222", "#ff3333", "#ff4444", "#ff5555", "#ff6666", "#ff7777", "#ff8888", "#ff9999", "#ffaaaa", "#ffbbbb", "#ffcccc", "#ffdddd", "#ffeeee", "#ffffff"],
    "pink": ["#ff0080", "#ff1180", "#ff2280", "#ff3380", "#ff4480", "#ff5580", "#ff6680", "#ff7780", "#ff8880", "#ff9980", "#ffaa80", "#ffbb80", "#ffcc80", "#ffdd80", "#ffee80", "#ffff80"],
    
    # Orange family
    "orange": ["#ff8000", "#ff8800", "#ff9000", "#ff9800", "#ffa000", "#ffa800", "#ffb000", "#ffb800", "#ffc000", "#ffc800", "#ffd000", "#ffd800", "#ffe000", "#ffe800", "#fff000", "#fff800"],
    
    # Yellow family
    "yellow": ["#ffff00", "#ffff11", "#ffff22", "#ffff33", "#ffff44", "#ffff55", "#ffff66", "#ffff77", "#ffff88", "#ffff99", "#ffffaa", "#ffffbb", "#ffffcc", "#ffffdd", "#ffffee", "#ffffff"],
    
    # Blue family
    "blue": ["#0000ff", "#1111ff", "#2222ff", "#3333ff", "#4444ff", "#5555ff", "#6666ff", "#7777ff", "#8888ff", "#9999ff", "#aaaaff", "#bbbbff", "#ccccff", "#ddddff", "#eeeeff", "#ffffff"],
    
    # Purple family
    "purple": ["#8000ff", "#8800ff", "#9000ff", "#9800ff", "#a000ff", "#a800ff", "#b000ff", "#b800ff", "#c000ff", "#c800ff", "#d000ff", "#d800ff", "#e000ff", "#e800ff", "#f000ff", "#f800ff"],
    
    # Brown family
    "brown": ["#8b4513", "#a0522d", "#cd853f", "#d2691e", "#daa520", "#b8860b", "#d2b48c", "#f4a460", "#deb887", "#f5deb3", "#d2691e", "#cd853f", "#a0522d", "#8b4513"],
    
    # Tan family
    "tan": ["#d2b48c", "#f5deb3", "#f4a460", "#deb887", "#d2691e", "#cd853f", "#a0522d", "#8b4513", "#f4a460", "#deb887", "#f5deb3", "#d2691e", "#cd853f", "#a0522d"],
    
    # Black family
    "black": ["#000000", "#111111", "#222222", "#333333", "#444444", "#555555", "#666666", "#777777", "#888888", "#999999", "#aaaaaa", "#bbbbbb", "#cccccc", "#dddddd", "#eeeeee"],
    
    # White family
    "white": ["#ffffff", "#fefefe", "#fdfdfd", "#fcfcfc", "#fbfbfb", "#fafafa", "#f9f9f9", "#f8f8f8", "#f7f7f7", "#f6f6f6", "#f5f5f5", "#f4f4f4", "#f3f3f3", "#f2f2f2", "#f1f1f1", "#f0f0f0"],
    
    # Grey family
    "grey": ["#808080", "#888888", "#909090", "#989898", "#a0a0a0", "#a8a8a8", "#b0b0b0", "#b8b8b8", "#c0c0c0", "#c8c8c8", "#d0d0d0", "#d8d8d8", "#e0e0e0", "#e8e8e8", "#f0f0f0", "#f8f8f8"]
}

# Create reverse mapping for quick lookup
HEX_TO_COLOR_NAME = {}
for color_name, hex_colors in COLOR_MAPPING.items():
    for hex_color in hex_colors:
        HEX_TO_COLOR_NAME[hex_color.lower()] = color_name

def hex_to_color_name(hex_color: str) -> str:
    """
    Convert a hex color to the closest English color name.
    Returns 'grey' as default if no match is found.
    """
    hex_color = hex_color.lower()
    
    # Exact match first
    if hex_color in HEX_TO_COLOR_NAME:
        return HEX_TO_COLOR_NAME[hex_color]
    
    # If no exact match, find the closest color by RGB distance
    try:
        # Parse hex color
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        
        min_distance = float('inf')
        closest_color = 'grey'  # default
        
        for color_name, hex_colors in COLOR_MAPPING.items():
            for ref_hex in hex_colors:
                ref_r = int(ref_hex[1:3], 16)
                ref_g = int(ref_hex[3:5], 16)
                ref_b = int(ref_hex[5:7], 16)
                
                # Calculate Euclidean distance in RGB space
                distance = ((r - ref_r) ** 2 + (g - ref_g) ** 2 + (b - ref_b) ** 2) ** 0.5
                
                if distance < min_distance:
                    min_distance = distance
                    closest_color = color_name
        
        return closest_color
    except:
        return 'grey'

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