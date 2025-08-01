import json
from typing import List, Tuple, Union
from PIL import Image
import numpy as np

# Analysis metadata
name = "colors"
description = "Analyse the dominant colours in an image using K-means clustering"
version = "1.0.0"
author = "Image Analysis Service"
tags = ["colors", "clustering", "image-analysis"]
enabled = False

# Input schema (optional - for complex inputs)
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

# Output schema (required)
output_schema = {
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
    "description": "List of dominant colors with their proportions"
}

# Dependencies (empty list for independent analysis)
dependencies = []


def analyse_image(inputs: dict) -> Union[List[Tuple[str, float]], dict]:
    """
    Analyse the dominant colours in an image and return a list of (hex, proportion) tuples.
    Returns a dict with 'error' key if something goes wrong.
    
    Args:
        inputs: Dictionary containing 'image_path' key
        
    Returns:
        List of [hex_color, proportion] pairs or dict with error
    """
    try:
        image_path = inputs.get("image_path")
        if not image_path:
            raise ValueError("image_path is required")
            
        image = Image.open(image_path).convert('RGB')
        image = image.resize((100, 100))  # Downsample for speed
        data = np.array(image).reshape(-1, 3)
        # K-means clustering (very basic, k=5)
        from sklearn.cluster import KMeans
        k = 3
        kmeans = KMeans(n_clusters=k, n_init=3, random_state=42)
        labels = kmeans.fit_predict(data)
        counts = np.bincount(labels)
        total = counts.sum()
        result = []
        for center, count in zip(kmeans.cluster_centers_, counts):
            hex_color = '#{:02x}{:02x}{:02x}'.format(int(center[0]), int(center[1]), int(center[2]))
            proportion = float(count) / total
            result.append([hex_color, round(proportion, 3)])
        # Sort by proportion descending
        result.sort(key=lambda x: x[1], reverse=True)
        return result
    except Exception as e:
        return {"error": str(e)} 