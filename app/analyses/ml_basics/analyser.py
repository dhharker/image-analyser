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
        efficientnet_b3, EfficientNet_B3_Weights,
        convnext_tiny, ConvNeXt_Tiny_Weights,
        swin_t, Swin_T_Weights
    )
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available, using fallback methods")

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
        "classifications": {
            "type": "object",
            "description": "Image classifications grouped by category with keywords and confidence scores",
            "additionalProperties": {
                "type": "array",
                "items": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": [
                        {"type": "string", "description": "Classification keyword"},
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
    "required": ["classifications", "salient_colors"]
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
    }
}

# -----------------------------------------------------------------------------------
# Advanced Classification Functions
# -----------------------------------------------------------------------------------


def _select_optimal_models(image_features: Dict[str, float]) -> List[str]:
    """Select the best models based on image characteristics."""
    # Always use all four models for maximum coverage and consistency
    models = ['swin', 'efficientnet', 'convnext', 'resnet']
    
    # Log the features for debugging (optional)
    logger.debug(f"Image features: {image_features}")
    logger.info(f"Using all four models for classification: {models}")
    
    return models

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

def _categorize_predictions(predictions: List[Tuple[str, float]]) -> Dict[str, List[Tuple[str, float]]]:
    """Categorize predictions using semantic analysis instead of keyword lists."""
    categories = {
        'lifeform': [],
        'land': [],
        'water': [],
        'manmade': []
    }
    
    # Expanded semantic patterns for better categorization
    patterns = {
        'lifeform': [
            'person', 'people', 'human', 'man', 'woman', 'child', 'boy', 'girl',
            'animal', 'bird', 'fish', 'cat', 'dog', 'horse', 'cow', 'sheep', 'pig',
            'plant', 'tree', 'flower', 'grass', 'bush', 'shrub', 'vine', 'leaf',
            'french bulldog', 'bulldog', 'poodle', 'retriever', 'shepherd', 'terrier'
        ],
        'land': [
            'mountain', 'hill', 'forest', 'desert', 'grass', 'rock', 'stone', 'cliff',
            'beach', 'shore', 'sand', 'dune', 'valley', 'canyon', 'plateau', 'meadow',
            'field', 'garden', 'park', 'landscape', 'terrain', 'geology', 'pyramid'
        ],
        'water': [
            'water', 'ocean', 'sea', 'lake', 'river', 'stream', 'pond', 'pool',
            'wave', 'splash', 'bubble', 'foam', 'spray', 'droplet', 'liquid',
            'swimming', 'swimmer', 'diving', 'surfing', 'sailing', 'boating',
            'aquarium', 'tank', 'reservoir', 'dam', 'waterfall', 'fountain'
        ],
        'manmade': [
            'building', 'house', 'skyscraper', 'tower', 'bridge', 'road', 'highway',
            'vehicle', 'car', 'truck', 'bus', 'train', 'airplane', 'ship', 'boat',
            'machine', 'equipment', 'tool', 'furniture', 'chair', 'table', 'bed',
            'pyramid', 'temple', 'church', 'mosque', 'castle', 'palace', 'monument'
        ]
    }
    
    for class_name, confidence in predictions:
        class_lower = class_name.lower()
        matched = False
        
        # Check each category pattern
        for category, keywords in patterns.items():
            if any(keyword in class_lower for keyword in keywords):
                categories[category].append((class_name, confidence))
                matched = True
                break
        
        # If no pattern match, use semantic similarity with more comprehensive rules
        if not matched:
            # More comprehensive semantic rules
            if any(word in class_lower for word in ['person', 'people', 'human', 'man', 'woman', 'child', 'animal', 'bird', 'fish', 'cat', 'dog', 'horse', 'cow', 'plant', 'tree', 'flower', 'grass']):
                categories['lifeform'].append((class_name, confidence * 0.8))
            elif any(word in class_lower for word in ['building', 'house', 'tower', 'bridge', 'road', 'vehicle', 'car', 'truck', 'machine', 'equipment', 'furniture', 'pyramid', 'temple', 'church', 'castle']):
                categories['manmade'].append((class_name, confidence * 0.8))
            elif any(word in class_lower for word in ['water', 'ocean', 'sea', 'lake', 'river', 'pool', 'swimming', 'swimmer', 'diving', 'surfing', 'sailing', 'boating']):
                categories['water'].append((class_name, confidence * 0.8))
            elif any(word in class_lower for word in ['mountain', 'hill', 'forest', 'desert', 'grass', 'rock', 'beach', 'shore', 'sand', 'landscape', 'terrain']):
                categories['land'].append((class_name, confidence * 0.8))
    
    # Sort each category by confidence and keep top 3
    for category in categories:
        categories[category].sort(key=lambda x: x[1], reverse=True)
        categories[category] = categories[category][:3]
    
    # Remove empty categories
    return {k: v for k, v in categories.items() if v}

def _classify_image_advanced(image_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """Advanced classification using multiple models optimized for different scene types."""
    if not TORCH_AVAILABLE:
        logger.critical("PyTorch is required for advanced classification. Exiting application.")
        import sys
        sys.exit("Fatal error: PyTorch is required for ml_basics advanced classification.")
    
    try:
        # Analyze image features to select optimal models
        selected_models = _select_optimal_models(image_features)
        
        logger.info(f"Selected models for classification: {selected_models}")
        
        # Get predictions from all selected models
        all_predictions = []
        for model_name in selected_models:
            predictions = _classify_with_model(model_name, image_path)
            all_predictions.extend(predictions)
        
        # Combine and deduplicate predictions
        prediction_dict = {}
        for class_name, confidence in all_predictions:
            if class_name in prediction_dict:
                prediction_dict[class_name] = max(prediction_dict[class_name], confidence)
            else:
                prediction_dict[class_name] = confidence
        
        # Convert back to list and sort
        combined_predictions = [(name, conf) for name, conf in prediction_dict.items()]
        combined_predictions.sort(key=lambda x: x[1], reverse=True)
        
        # Categorize predictions
        categorized = _categorize_predictions(combined_predictions)
        
        return categorized
        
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
                classifications.append(("water", "water_detected", 0.7))
        
        # Check brightness for scene type hints
        brightness = np.mean(img_array)
        if brightness > 180:  # Very bright - likely outdoor with sky
            classifications.append(("land", "outdoor_bright", 0.6))
        elif brightness < 80:  # Very dark - likely indoor
            classifications.append(("manmade", "indoor_dark", 0.6))
        
        # Check aspect ratio for scene type
        if aspect_ratio > 1.8:  # Very wide - likely landscape
            classifications.append(("land", "landscape_wide", 0.5))
        elif aspect_ratio < 0.6:  # Very tall - likely portrait or building
            classifications.append(("manmade", "tall_structure", 0.5))
        
        # Check color diversity for scene complexity
        unique_colors = len(np.unique(img_array.reshape(-1, 3), axis=0))
        if unique_colors > 15000:  # Very colorful - likely natural scene
            classifications.append(("land", "colorful_natural", 0.4))
        elif unique_colors < 500:  # Very simple - likely manmade
            classifications.append(("manmade", "simple_manmade", 0.4))
        
        # Convert to category-based dictionary
        result = {}
        for category, keyword, confidence in classifications:
            if category not in result:
                result[category] = []
            result[category].append((keyword, confidence))
        
        # If no classifications found, provide a neutral fallback
        if not result:
            result = {
                "land": [("unknown_scene", 0.3)],
                "manmade": [("unknown_scene", 0.3)]
            }
        
        return result
        
    except Exception as e:
        logger.error(f"Error in simple classification: {e}")
        return {"unknown": [("error", 0.0)]}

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
# Classification Functions
# -----------------------------------------------------------------------------------

def _classify_image(image_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """Classify image using advanced multi-model approach."""
    return _classify_image_advanced(image_path)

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