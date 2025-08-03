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
    from torchvision.models import resnet50, ResNet50_Weights
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available, using fallback methods")

# -----------------------------------------------------------------------------------
# Analysis metadata
# -----------------------------------------------------------------------------------
name = "ml_basics"
description = (
    "ML-based image analyser that performs intelligent classification into lifeform, land, "
    "water, and manmade categories using pre-trained ResNet50 model, along with "
    "subject-aware color analysis."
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
# Classification Functions
# -----------------------------------------------------------------------------------

def _classify_image_ml(image_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """ML-based classification using pre-trained ResNet model."""
    if not TORCH_AVAILABLE:
        logger.warning("PyTorch not available, falling back to simple classification")
        return _classify_image_simple(image_path)
    
    try:
        # Load pre-trained model
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        model.eval()
        
        # Define image transformations
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Load and transform image
        image = Image.open(image_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0)
        
        # Get predictions
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
        
        # Map ImageNet classes to our categories
        classifications = []
        unmatched_classifications = []
        
        # Get top predictions
        top_probs, top_indices = torch.topk(probabilities, 5)
        
        # Define category mappings
        category_mappings = {
            'lifeform': [
                'person', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
                'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
                'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
                'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
                'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog',
                'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table',
                'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
                'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
                'teddy bear', 'hair drier', 'toothbrush', 'animal', 'fish', 'reptile', 'amphibian',
                'insect', 'spider', 'crustacean', 'mollusk', 'snake', 'lizard', 'turtle', 'frog',
                'toad', 'salamander', 'newt', 'plant', 'flower', 'tree', 'bush',
                'grass', 'moss', 'fungus', 'algae', 'bacteria', 'virus', 'microorganism'
            ],
            'land': [
                'mountain', 'forest', 'desert', 'grass', 'tree', 'rock', 'hill', 'valley',
                'meadow', 'field', 'garden', 'park', 'beach', 'shore', 'cliff', 'canyon',
                'plateau', 'plain', 'prairie', 'savanna', 'tundra', 'swamp', 'marsh', 'bog',
                'fen', 'peatland', 'wetland', 'dune', 'sand', 'soil', 'earth', 'ground',
                'terrain', 'landscape', 'geology', 'mineral', 'crystal', 'gem', 'stone'
            ],
            'water': [
                'ocean', 'sea', 'lake', 'river', 'stream', 'pond', 'waterfall', 'wave',
                'splash', 'rain', 'snow', 'ice', 'glacier', 'dam', 'reservoir', 'aqueduct',
                'canal', 'channel', 'creek', 'brook', 'spring', 'well', 'fountain', 'pool',
                'puddle', 'dew', 'mist', 'fog', 'cloud', 'hail', 'sleet', 'frost', 'condensation',
                'vapor', 'steam', 'bubble', 'foam', 'spray', 'droplet', 'liquid'
            ],
            'manmade': [
                'building', 'house', 'skyscraper', 'bridge', 'tower', 'wall', 'fence',
                'road', 'highway', 'street', 'path', 'stairs', 'ramp', 'door', 'window',
                'roof', 'chimney', 'antenna', 'satellite dish', 'traffic light',
                'fire hydrant', 'stop sign', 'parking meter', 'bench', 'trash bin',
                'mailbox', 'telephone booth', 'bus stop', 'train station', 'airport',
                'harbor', 'dock', 'pier', 'lighthouse', 'windmill', 'solar panel',
                'dam', 'submarine', 'canoe', 'solar dish', 'tub', 'breakwater', 'wreck',
                'steel arch bridge', 'bobsled', 'dock', 'ship', 'boat', 'vessel', 'craft',
                'vehicle', 'car', 'truck', 'bus', 'train', 'airplane', 'helicopter',
                'construction', 'scaffold', 'crane', 'excavator', 'bulldozer', 'tractor',
                'factory', 'warehouse', 'silo', 'tank', 'pipe', 'conduit', 'cable',
                'wire', 'pole', 'mast', 'flagpole', 'monument', 'statue', 'memorial',
                'temple', 'church', 'mosque', 'synagogue', 'shrine', 'altar', 'pulpit',
                'steeple', 'minaret', 'dome', 'arch', 'column', 'pillar', 'beam',
                'foundation', 'basement', 'attic', 'garage', 'shed', 'barn', 'stable',
                'kennel', 'coop', 'hive', 'nest', 'burrow', 'den', 'lair', 'cave',
                'tunnel', 'mine', 'quarry', 'pit', 'hole', 'ditch', 'trench', 'moat',
                'fortress', 'castle', 'palace', 'mansion', 'cottage', 'cabin', 'hut',
                'tent', 'caravan', 'trailer', 'mobile home', 'apartment', 'condo',
                'duplex', 'townhouse', 'villa', 'chalet', 'lodge', 'inn', 'hotel',
                'motel', 'resort', 'spa', 'gym', 'stadium', 'arena', 'theater', 'cinema',
                'museum', 'library', 'school', 'university', 'hospital', 'clinic',
                'pharmacy', 'bank', 'post office', 'police station', 'fire station',
                'ambulance', 'emergency', 'rescue', 'security', 'guard', 'sentry',
                'watchtower', 'bunker', 'shelter', 'refuge', 'sanctuary', 'asylum'
            ]
        }
        
        # Get ImageNet class names
        class_names = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
        
        # Process predictions
        for prob, idx in zip(top_probs[0], top_indices[0]):
            class_name = class_names[idx]
            confidence = prob.item()
            matched = False
            
            # Map to our categories
            for category, keywords in category_mappings.items():
                if any(keyword in class_name.lower().split() or keyword == class_name.lower() for keyword in keywords):
                    classifications.append((category, class_name, confidence))
                    matched = True
                    break
            
            # If no match found, check fallback logic
            if not matched:
                if any(word in class_name.lower() for word in ['person', 'animal', 'bird', 'fish']):
                    classifications.append(('lifeform', class_name, confidence * 0.8))
                elif any(word in class_name.lower() for word in ['building', 'house', 'bridge', 'tower']):
                    classifications.append(('manmade', class_name, confidence * 0.8))
                elif any(word in class_name.lower() for word in ['water', 'ocean', 'sea', 'lake']):
                    classifications.append(('water', class_name, confidence * 0.8))
                elif any(word in class_name.lower() for word in ['mountain', 'forest', 'desert', 'grass']):
                    classifications.append(('land', class_name, confidence * 0.8))
                else:
                    # If still no match, add to unmatched
                    unmatched_classifications.append((class_name, confidence))
        
        # Sort by confidence and get top results
        classifications.sort(key=lambda x: x[2], reverse=True)
        top_classifications = classifications[:3]  # Get top 3 matched classifications
        
        # Convert to category-based dictionary
        result = {}
        for category, keyword, confidence in top_classifications:
            if category not in result:
                result[category] = []
            result[category].append((keyword, confidence))
        
        # Add unmatched classifications under "unknown" category
        if unmatched_classifications:
            result['unknown'] = unmatched_classifications
        
        return result
        
    except Exception as e:
        logger.error(f"Error in ML classification: {e}")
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
        
        # Check if image is mostly bright or dark
        brightness = np.mean(img_array)
        if brightness > 150:
            classifications.append(("bright", "bright", 0.8))
        elif brightness < 100:
            classifications.append(("dark", "dark", 0.8))
        else:
            classifications.append(("medium_brightness", "medium_brightness", 0.7))
        
        # Check aspect ratio for orientation
        if aspect_ratio > 1.5:
            classifications.append(("landscape", "landscape", 0.9))
        elif aspect_ratio < 0.7:
            classifications.append(("portrait", "portrait", 0.9))
        else:
            classifications.append(("square", "square", 0.7))
        
        # Check color diversity
        unique_colors = len(np.unique(img_array.reshape(-1, 3), axis=0))
        if unique_colors > 10000:
            classifications.append(("colorful", "colorful", 0.8))
        elif unique_colors < 1000:
            classifications.append(("simple", "simple", 0.8))
        else:
            classifications.append(("moderate_colors", "moderate_colors", 0.6))
        
        # Convert to category-based dictionary
        result = {}
        for category, keyword, confidence in classifications:
            if category not in result:
                result[category] = []
            result[category].append((keyword, confidence))
        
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
    """Classify image using ML-based approach with fallback to simple classification."""
    return _classify_image_ml(image_path)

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