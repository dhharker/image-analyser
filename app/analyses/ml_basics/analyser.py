import json
import os
from typing import List, Tuple, Union, Dict, Any
from pathlib import Path
import logging

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from colormath.color_objects import LabColor, sRGBColor
from colormath.color_conversions import convert_color

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------------
# Analysis metadata
# -----------------------------------------------------------------------------------
name = "ml_basics"
description = (
    "Multi-model ML analyser that performs image classification and color analysis "
    "using efficient model loading and memory management."
)
version = "1.0.0"
author = "Image Analysis Service"
tags = ["ml", "classification", "colors", "image-analysis", "efficient"]
enabled = True

# -----------------------------------------------------------------------------------
# JSON Schemas
# -----------------------------------------------------------------------------------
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

output_schema: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "classifications": {
            "type": "array",
            "description": "Image classifications as [label, confidence] pairs",
            "items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": [
                    {"type": "string", "description": "Classification label"},
                    {"type": "number", "description": "Confidence score (0-1)"}
                ]
            }
        },
        "salient_colors": {
            "type": "array",
            "description": "Most salient colors as hex codes",
            "items": {"type": "string"}
        }
    },
    "required": ["classifications", "salient_colors"]
}

# No dependencies for this analyser
dependencies: List[str] = []

# -----------------------------------------------------------------------------------
# Simple Classification (Rule-based for now)
# -----------------------------------------------------------------------------------

def _classify_image_simple(image_path: str) -> List[Tuple[str, float]]:
    """Simple rule-based classification based on image properties."""
    try:
        # Load image
        image = Image.open(image_path).convert("RGB")
        
        # Get basic image properties
        width, height = image.size
        aspect_ratio = width / height
        
        # Convert to numpy array for analysis
        img_array = np.array(image)
        
        # Simple classification based on image characteristics
        classifications = []
        
        # Check if image is mostly bright or dark
        brightness = np.mean(img_array)
        if brightness > 150:
            classifications.append(("bright", 0.8))
        elif brightness < 100:
            classifications.append(("dark", 0.8))
        else:
            classifications.append(("medium_brightness", 0.7))
        
        # Check aspect ratio for orientation
        if aspect_ratio > 1.5:
            classifications.append(("landscape", 0.9))
        elif aspect_ratio < 0.7:
            classifications.append(("portrait", 0.9))
        else:
            classifications.append(("square", 0.7))
        
        # Check color diversity
        unique_colors = len(np.unique(img_array.reshape(-1, 3), axis=0))
        if unique_colors > 10000:
            classifications.append(("colorful", 0.8))
        elif unique_colors < 1000:
            classifications.append(("simple", 0.8))
        else:
            classifications.append(("moderate_colors", 0.6))
        
        return classifications
        
    except Exception as e:
        logger.error(f"Error in simple classification: {e}")
        return [("unknown", 0.0)]

# -----------------------------------------------------------------------------------
# Color Analysis Functions
# -----------------------------------------------------------------------------------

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

def _extract_salient_colors(image_path: str, num_colors: int = 5) -> List[str]:
    """Extract the most salient colors from an image."""
    try:
        # Load and resize image for efficiency
        image = Image.open(image_path).convert("RGB")
        image_small = image.resize((150, 150))
        
        # Convert to numpy array
        data = np.array(image_small).reshape(-1, 3)
        
        # Use K-means to find dominant colors
        kmeans = KMeans(n_clusters=num_colors, n_init=3, random_state=42)
        kmeans.fit(data)
        
        # Get cluster centers and convert to hex
        colors = []
        for center in kmeans.cluster_centers_:
            hex_color = "#{:02x}{:02x}{:02x}".format(
                int(center[0]), int(center[1]), int(center[2])
            )
            colors.append(hex_color)
        
        return colors
        
    except Exception as e:
        logger.error(f"Error extracting colors: {e}")
        return ["#808080"]  # fallback to gray

# -----------------------------------------------------------------------------------
# Classification Functions
# -----------------------------------------------------------------------------------

def _classify_image(image_path: str) -> List[Tuple[str, float]]:
    """Classify image using simple rule-based approach."""
    return _classify_image_simple(image_path)

# -----------------------------------------------------------------------------------
# Core Analysis Routine
# -----------------------------------------------------------------------------------

def analyse_image(inputs: Dict[str, Any]) -> Union[Dict[str, Any], Dict[str, str]]:
    """Perform ML-based image analysis with efficient model management."""
    try:
        image_path = inputs.get("image_path")
        if not image_path:
            raise ValueError("'image_path' is required in inputs")
        
        if not os.path.exists(image_path):
            raise ValueError(f"Image file not found: {image_path}")
        
        # Perform classification
        classifications = _classify_image(image_path)
        
        # Extract salient colors
        salient_colors = _extract_salient_colors(image_path)
        
        # Return results
        return {
            "classifications": classifications,
            "salient_colors": salient_colors
        }
        
    except Exception as e:
        logger.error(f"Error in ml_basics analysis: {e}")
        return {"error": str(e)} 