import json
from typing import List, Tuple, Union, Dict, Any
from collections import defaultdict

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from colormath.color_objects import LabColor, sRGBColor
from colormath.color_conversions import convert_color

# -----------------------------------------------------------------------------------
# Analysis metadata
# -----------------------------------------------------------------------------------
name = "color_brightness"
description = (
    "Detect dominant colours, convert them to English colour names and calculate "
    "image brightness statistics in a single pass. This analyser merges the former "
    "'colors', 'color_names' and 'brightness' analysers."
)
version = "1.0.0"
author = "Image Analysis Service"
tags = ["colors", "brightness", "image-analysis", "aggregation"]
enabled = False

# -----------------------------------------------------------------------------------
# JSON Schemas
# -----------------------------------------------------------------------------------
# Input: just the path to the image we want to analyse
input_schema: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "image_path": {
            "type": "string",
            "description": "Path to the image file to analyse"
        }
    },
    "required": ["image_path"]
}

# Output: combined data structure that contains colour information and brightness
# statistics.
output_schema: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "colors": {
            "type": "array",
            "description": "Dominant colours represented as [hex, proportion] pairs",
            "items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": [
                    {"type": "string", "description": "Hex colour code"},
                    {"type": "number", "description": "Proportion of this colour"}
                ]
            }
        },
        "color_names": {
            "type": "array",
            "description": "Dominant colours mapped to English names as [name, proportion] pairs",
            "items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": [
                    {"type": "string", "description": "English colour name"},
                    {"type": "number", "description": "Aggregated proportion"}
                ]
            }
        },
        "brightness": {
            "type": "object",
            "description": "Brightness statistics for the image",
            "properties": {
                "average_brightness": {"type": "number"},
                "brightness_histogram": {
                    "type": "array",
                    "items": {"type": "number"}
                },
                "brightness_level": {
                    "type": "string",
                    "enum": ["dark", "medium", "bright"]
                }
            },
            "required": [
                "average_brightness",
                "brightness_histogram",
                "brightness_level"
            ]
        }
    },
    "required": ["colors", "color_names", "brightness"]
}

# This combined analyser is self-contained
dependencies: List[str] = []

# -----------------------------------------------------------------------------------
# Helper functions reused from the original analysers
# -----------------------------------------------------------------------------------

# 20 well-distributed named colours in CIELAB space (copied from former colour_names)
TARGET_COLORS: Dict[str, str] = {
    "red": "#e31a1c",
    "crimson": "#dc143c",
    "orange": "#ff8c00",
    "amber": "#ffbf00",
    "yellow": "#ffff00",
    "lime": "#32cd32",
    "green": "#228b22",
    "teal": "#008080",
    "cyan": "#00ffff",
    "blue": "#0000ff",
    "navy": "#000080",
    "purple": "#800080",
    "magenta": "#ff00ff",
    "pink": "#ffc0cb",
    "brown": "#8b4513",
    "tan": "#d2b48c",
    "beige": "#f5f5dc",
    "grey": "#808080",
    "white": "#ffffff",
    "black": "#000000",
}

def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert hex colour string to an RGB tuple."""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))

def _rgb_to_lab(rgb: Tuple[int, int, int]) -> LabColor:
    """Convert an RGB colour to CIELAB colour space."""
    r, g, b = [x / 255.0 for x in rgb]
    rgb_color = sRGBColor(r, g, b)
    return convert_color(rgb_color, LabColor)

def _color_distance_lab(color1: Tuple[int, int, int], color2: Tuple[int, int, int]) -> float:
    """Euclidean distance between two colours in CIELAB space."""
    lab1 = _rgb_to_lab(color1)
    lab2 = _rgb_to_lab(color2)

    l_diff = lab1.lab_l - lab2.lab_l
    a_diff = lab1.lab_a - lab2.lab_a
    b_diff = lab1.lab_b - lab2.lab_b

    return (l_diff ** 2 + a_diff ** 2 + b_diff ** 2) ** 0.5

def _hex_to_color_name(hex_color: str) -> str:
    """Map a hex colour to the closest English colour name using CIELAB distance."""
    hex_color = hex_color.lower()
    try:
        rgb = _hex_to_rgb(hex_color)
    except Exception:
        return "grey"  # fallback

    min_distance = float("inf")
    closest_name = "grey"
    for name_, target_hex in TARGET_COLORS.items():
        distance = _color_distance_lab(rgb, _hex_to_rgb(target_hex))
        if distance < min_distance:
            min_distance = distance
            closest_name = name_
    return closest_name

# -----------------------------------------------------------------------------------
# Core analysis routine
# -----------------------------------------------------------------------------------

def analyse_image(inputs: Dict[str, Any]) -> Union[Dict[str, Any], Dict[str, str]]:
    """Perform colour detection, colour-name aggregation and brightness analysis."""
    try:
        image_path = inputs.get("image_path")
        if not image_path:
            raise ValueError("'image_path' is required in inputs")

        # ------------------------------------------------------------------
        # 1. Dominant colours via K-means (k=3): similar to former 'colors'
        # ------------------------------------------------------------------
        image_rgb = Image.open(image_path).convert("RGB")
        image_small = image_rgb.resize((100, 100))  # speed-up
        data = np.array(image_small).reshape(-1, 3)

        k = 6
        kmeans = KMeans(n_clusters=k, n_init=3, random_state=42)
        labels = kmeans.fit_predict(data)
        counts = np.bincount(labels)
        total = counts.sum()

        colors: List[List[Union[str, float]]] = []
        for center, count in zip(kmeans.cluster_centers_, counts):
            hex_colour = "#{:02x}{:02x}{:02x}".format(int(center[0]), int(center[1]), int(center[2]))
            proportion = round(float(count) / total, 3)
            colors.append([hex_colour, proportion])
        colors.sort(key=lambda x: x[1], reverse=True)

        # ------------------------------------------------------------------
        # 2. Convert to English colour names and aggregate proportions
        # ------------------------------------------------------------------
        colour_aggregates: Dict[str, float] = defaultdict(float)
        for hex_colour, proportion in colors:
            colour_name = _hex_to_color_name(hex_colour)
            colour_aggregates[colour_name] += proportion
        color_names: List[List[Union[str, float]]] = [
            [name_, round(prop, 3)] for name_, prop in colour_aggregates.items()
        ]
        color_names.sort(key=lambda x: x[1], reverse=True)

        # ------------------------------------------------------------------
        # 3. Brightness statistics (former 'brightness')
        # ------------------------------------------------------------------
        image_l = image_rgb.convert("L")  # grayscale
        img_array = np.array(image_l)
        average_brightness = float(np.mean(img_array))
        histogram, _ = np.histogram(img_array, bins=256, range=(0, 256))
        brightness_histogram = histogram.tolist()

        if average_brightness < 85:
            brightness_level = "dark"
        elif average_brightness < 170:
            brightness_level = "medium"
        else:
            brightness_level = "bright"

        brightness: Dict[str, Any] = {
            "average_brightness": round(average_brightness, 2),
            "brightness_histogram": brightness_histogram,
            "brightness_level": brightness_level,
        }

        # ------------------------------------------------------------------
        # Combined result
        # ------------------------------------------------------------------
        return {
            "colors": colors,
            "color_names": color_names,
            "brightness": brightness,
        }

    except Exception as e:
        # Mirror error structure of other analysers
        return {"error": str(e)}
