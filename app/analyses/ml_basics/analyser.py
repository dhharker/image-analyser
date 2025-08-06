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

# Set up logger first
logger = logging.getLogger(__name__)

# Try to import optional dependencies
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False
    logger.warning("OpenCV not available, using fallback methods")

try:
    from skimage import color, filters, morphology
    from skimage.feature import peak_local_max
    from skimage.segmentation import slic, mark_boundaries
    from skimage.util import img_as_float
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    logger.warning("scikit-image not available, using fallback methods")

try:
    import torch
    import torchvision.transforms as transforms
    from torchvision.models import (
        resnet50, ResNet50_Weights,
        resnet101, ResNet101_Weights,
        efficientnet_b3, EfficientNet_B3_Weights,
        convnext_tiny, ConvNeXt_Tiny_Weights,
        swin_t, Swin_T_Weights
    )
    TORCH_AVAILABLE = True

except ImportError as e:
    logger.critical(f"Fatal ImportError: {e}")
    import sys
    sys.exit(f"Fatal error: Required dependency could not be imported: {e}")

# -----------------------------------------------------------------------------------
# Analysis metadata
# -----------------------------------------------------------------------------------
name = "ml_basics"
description = (
    "Advanced ML-based image analyser using multiple pre-trained models optimized for "
    "outdoor scenes and water detection, with intelligent classification and "
    "subject-aware color analysis."
)
version = "2.0.0"
author = "Image Analysis Service"
tags = ["ml", "classification", "colors", "image-analysis", "efficient", "outdoor", "water"]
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
        "model_predictions": {
            "type": "object",
            "description": "Predictions from each model with class names and confidence scores",
            "additionalProperties": {
                "type": "array",
                "items": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": [
                        {"type": "string", "description": "Class name"},
                        {"type": "number", "description": "Confidence score (0-1)"}
                    ]
                }
            }
        },
        "salient_colors": {
            "type": "array",
            "description": "Most salient colors as hex codes",
            "items": {"type": "string"}
        }
    },
    "required": ["model_predictions", "salient_colors"]
}

# ML dependencies for this analyser
dependencies: List[str] = []

# -----------------------------------------------------------------------------------
# Model Configuration
# -----------------------------------------------------------------------------------

# Model configurations optimized for different scene types
MODEL_CONFIGS = {
    'efficientnet': {
        'model': efficientnet_b3,
        'weights': EfficientNet_B3_Weights.IMAGENET1K_V1,
        'strengths': ['outdoor_scenes', 'fine_details', 'water_detection', 'lifeform_detection'],
        'confidence_boost': 1.3
    },
    'convnext': {
        'model': convnext_tiny,
        'weights': ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
        'strengths': ['natural_scenes', 'spatial_relationships', 'landscape', 'manmade_structures'],
        'confidence_boost': 1.2
    },
    'swin': {
        'model': swin_t,
        'weights': Swin_T_Weights.IMAGENET1K_V1,
        'strengths': ['complex_scenes', 'outdoor_objects', 'water_features', 'mixed_environments'],
        'confidence_boost': 1.4
    },
    'resnet': {
        'model': resnet50,
        'weights': ResNet50_Weights.IMAGENET1K_V1,
        'strengths': ['general_objects', 'baseline', 'reliable_detection'],
        'confidence_boost': 1.0
    },
    'resnet101': {
        'model': resnet101,
        'weights': ResNet101_Weights.IMAGENET1K_V1,
        'strengths': ['human_detection', 'people_objects', 'complex_scenes', 'reliable_classification'],
        'confidence_boost': 1.3
    }
}

# -----------------------------------------------------------------------------------
# Advanced Classification Functions
# -----------------------------------------------------------------------------------

def _classify_with_model(model_name: str, image_path: str) -> List[Tuple[str, float]]:
    """Classify image using a specific model."""
    if not TORCH_AVAILABLE:
        return []
    
    try:
        config = MODEL_CONFIGS[model_name]
        model = config['model'](weights=config['weights'])
        model.eval()
        
        # Standard ImageNet preprocessing
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image = Image.open(image_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0)
        
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
        
        # Get top predictions
        top_probs, top_indices = torch.topk(probabilities, 10)
        
        # Get class names
        class_names = config['weights'].meta["categories"]
        
        # Apply confidence boost for model strengths
        confidence_boost = config['confidence_boost']
        
        results = []
        for prob, idx in zip(top_probs[0], top_indices[0]):
            class_name = class_names[idx]
            confidence = prob.item() * confidence_boost
            results.append((class_name, confidence))
        
        return results
        
    except Exception as e:
        logger.error(f"Error in {model_name} classification: {e}")
        return []

def _classify_image_advanced(image_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """Advanced classification using multiple models optimized for different scene types."""
    if not TORCH_AVAILABLE:
        logger.critical("PyTorch is required for advanced classification. Exiting application.")
        import sys
        sys.exit("Fatal error: PyTorch is required for ml_basics advanced classification.")
    
    try:
        # Use all five models for maximum coverage and consistency
        models = ['swin', 'efficientnet', 'convnext', 'resnet', 'resnet101']
        
        logger.info(f"Using all five models for classification: {models}")
        
        # Get predictions from all models
        model_predictions = {}
        for model_name in models:
            predictions = _classify_with_model(model_name, image_path)
            model_predictions[model_name] = predictions
        
        return model_predictions
        
    except Exception as e:
        logger.error(f"Error in advanced classification: {e}")
        return _classify_image_simple(image_path)

def _classify_image_simple(image_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """Simple rule-based classification as fallback."""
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
        
        # Analyze color distribution for water detection
        if OPENCV_AVAILABLE:
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            # Check for blue/cyan dominance (water)
            blue_cyan_ratio = np.sum((hsv[:, :, 0] >= 90) & (hsv[:, :, 0] <= 150)) / (hsv.shape[0] * hsv.shape[1])
            if blue_cyan_ratio > 0.2:
                classifications.append(("water", 0.7))
        
        # Check brightness for scene type hints
        brightness = np.mean(img_array)
        if brightness > 180:  # Very bright - likely outdoor with sky
            classifications.append(("outdoor_bright", 0.6))
        elif brightness < 80:  # Very dark - likely indoor
            classifications.append(("indoor_dark", 0.6))
        
        # Check aspect ratio for scene type
        if aspect_ratio > 1.8:  # Very wide - likely landscape
            classifications.append(("landscape_wide", 0.5))
        elif aspect_ratio < 0.6:  # Very tall - likely portrait or building
            classifications.append(("tall_structure", 0.5))
        
        # Check color diversity for scene complexity
        unique_colors = len(np.unique(img_array.reshape(-1, 3), axis=0))
        if unique_colors > 15000:  # Very colorful - likely natural scene
            classifications.append(("colorful_natural", 0.4))
        elif unique_colors < 500:  # Very simple - likely manmade
            classifications.append(("simple_manmade", 0.4))
        
        # If no classifications found, provide a neutral fallback
        if not classifications:
            classifications = [("unknown_scene", 0.3)]
        
        return {"simple_fallback": classifications}
        
    except Exception as e:
        logger.error(f"Error in simple classification: {e}")
        return {"error": [("error", 0.0)]}

# -----------------------------------------------------------------------------------
# Subject-Aware Color Detection Functions
# -----------------------------------------------------------------------------------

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
# Core Analysis Routine
# -----------------------------------------------------------------------------------

def analyse_image(inputs: Dict[str, Any]) -> Union[Dict[str, Any], Dict[str, str]]:
    """Perform advanced ML-based image analysis with multi-model optimization."""
    try:
        image_path = inputs.get("image_path")
        if not image_path:
            raise ValueError("'image_path' is required in inputs")
        
        if not os.path.exists(image_path):
            raise ValueError(f"Image file not found: {image_path}")
        
        # Perform classification
        model_predictions = _classify_image_advanced(image_path)
        
        # Extract salient colors
        salient_colors = _extract_salient_colors(image_path)
        
        # Return results
        return {
            "model_predictions": model_predictions,
            "salient_colors": salient_colors
        }
        
    except Exception as e:
        logger.error(f"Error in ml_basics analysis: {e}")
        return {"error": str(e)}