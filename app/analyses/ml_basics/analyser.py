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
    from torchvision.models import resnet18, ResNet18_Weights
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
    "water, and manmade structure categories using pre-trained ResNet model, along with "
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
# Simple Classification (Rule-based for now)
# -----------------------------------------------------------------------------------

def _classify_image_ml(image_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """ML-based classification using pre-trained ResNet model."""
    if not TORCH_AVAILABLE:
        logger.warning("PyTorch not available, falling back to simple classification")
        return _classify_image_simple(image_path)
    
    try:
        # Load pre-trained model
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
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
                'insect', 'spider', 'crustacean', 'mollusk', 'plant', 'flower', 'tree', 'bush',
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
        class_names = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
        
        # Process predictions
        for prob, idx in zip(top_probs[0], top_indices[0]):
            class_name = class_names[idx]
            confidence = prob.item()
            
            # Map to our categories
            for category, keywords in category_mappings.items():
                if any(keyword in class_name.lower() for keyword in keywords):
                    classifications.append((category, class_name, confidence))
                    break
            else:
                # If no specific category matches, try to infer from class name
                if any(word in class_name.lower() for word in ['person', 'animal', 'bird', 'fish']):
                    classifications.append(('lifeform', class_name, confidence * 0.8))
                elif any(word in class_name.lower() for word in ['building', 'house', 'bridge', 'tower']):
                    classifications.append(('manmade', class_name, confidence * 0.8))
                elif any(word in class_name.lower() for word in ['water', 'ocean', 'sea', 'lake']):
                    classifications.append(('water', class_name, confidence * 0.8))
                elif any(word in class_name.lower() for word in ['mountain', 'forest', 'desert', 'grass']):
                    classifications.append(('land', class_name, confidence * 0.8))
        
        # If no classifications found, return a default
        if not classifications:
            classifications.append(('unknown', 'unknown', 0.5))
        
        # Sort by confidence and get top results
        classifications.sort(key=lambda x: x[2], reverse=True)
        top_classifications = classifications[:3]  # Get top 3 classifications
        
        # Convert to category-based dictionary
        result = {}
        for category, keyword, confidence in top_classifications:
            if category not in result:
                result[category] = []
            result[category].append((keyword, confidence))
        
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
        return {"unknown": [("unknown", 0.0)]}

# -----------------------------------------------------------------------------------
# Subject-Aware Color Detection Functions
# -----------------------------------------------------------------------------------

def _create_saliency_map(image: np.ndarray) -> np.ndarray:
    """Create a saliency map using gradient-based approach."""
    if not OPENCV_AVAILABLE:
        # Fallback: return uniform saliency
        logger.warning("OpenCV not available, using fallback method for saliency map")
        return np.ones(image.shape[:2])
    
    try:
        # Convert to grayscale for saliency detection
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Compute gradients
        grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        
        # Compute gradient magnitude
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Normalize to 0-1 range
        saliency = gradient_magnitude / np.max(gradient_magnitude)
        
        # Apply morphological operations to enhance salient regions
        kernel = np.ones((3, 3), np.uint8)
        saliency = cv2.morphologyEx(saliency, cv2.MORPH_CLOSE, kernel)
        
        return saliency
        
    except Exception as e:
        logger.error(f"Error creating saliency map: {e}")
        # Return uniform saliency if error
        return np.ones(image.shape[:2])

def _segment_foreground(image: np.ndarray) -> np.ndarray:
    """Segment foreground objects using SLIC superpixels and saliency."""
    if not (OPENCV_AVAILABLE and SKIMAGE_AVAILABLE):
        # Fallback: return full image mask
        logger.warning("OpenCV or scikit-image not available, using fallback method for foreground segmentation")
        return np.ones(image.shape[:2], dtype=bool)
    
    try:
        # Convert to float for SLIC
        image_float = img_as_float(image)
        
        # Apply SLIC segmentation
        segments = slic(image_float, n_segments=50, compactness=10, sigma=1)
        
        # Create saliency map
        saliency = _create_saliency_map(image)
        
        # Create foreground mask based on saliency
        threshold = np.percentile(saliency, 70)  # Top 30% salient regions
        foreground_mask = saliency > threshold
        
        # Clean up mask with morphological operations
        kernel = np.ones((5, 5), np.uint8)
        foreground_mask = cv2.morphologyEx(foreground_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_OPEN, kernel)
        
        return foreground_mask.astype(bool)
        
    except Exception as e:
        logger.error(f"Error segmenting foreground: {e}")
        # Return full image mask if error
        return np.ones(image.shape[:2], dtype=bool)

def _apply_perceptual_color_weights(colors: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """Apply perceptual color weights to boost certain hues."""
    # Perceptual salience weights based on human vision research
    perceptual_weights = {
        'red': 1.3,      # Red is highly salient
        'orange': 1.2,   # Orange is very noticeable
        'yellow': 1.1,   # Yellow is bright and attention-grabbing
        'green': 1.15,   # Green is natural and noticeable
        'blue': 1.0,     # Blue is neutral
        'purple': 1.1,   # Purple is distinctive
        'pink': 1.25,    # Pink is attention-grabbing
        'brown': 0.9,    # Brown is less salient
        'gray': 0.8,     # Gray is least salient
        'white': 0.9,    # White is neutral
        'black': 0.85    # Black is less salient
    }
    
    weighted_colors = []
    for hex_color, proportion in colors:
        # Determine color category
        rgb = _hex_to_rgb(hex_color)
        color_category = _categorize_color(rgb)
        
        # Apply perceptual weight
        weight = perceptual_weights.get(color_category, 1.0)
        weighted_proportion = proportion * weight
        
        weighted_colors.append((hex_color, weighted_proportion))
    
    # Sort by weighted proportion
    weighted_colors.sort(key=lambda x: x[1], reverse=True)
    return weighted_colors

def _categorize_color(rgb: Tuple[int, int, int]) -> str:
    """Categorize RGB color into perceptual color names."""
    r, g, b = rgb
    
    # Simple color categorization
    if r > 200 and g < 100 and b < 100:
        return 'red'
    elif r > 200 and g > 150 and b < 100:
        return 'orange'
    elif r > 200 and g > 200 and b < 100:
        return 'yellow'
    elif r < 100 and g > 150 and b < 100:
        return 'green'
    elif r < 100 and g < 100 and b > 150:
        return 'blue'
    elif r > 150 and g < 100 and b > 150:
        return 'purple'
    elif r > 200 and g > 100 and g < 200 and b > 150:
        return 'pink'
    elif r > 150 and g > 100 and b < 100:
        return 'brown'
    elif abs(r - g) < 30 and abs(g - b) < 30:
        if r > 200:
            return 'white'
        elif r < 50:
            return 'black'
        else:
            return 'gray'
    else:
        return 'blue'  # default

def _extract_subject_aware_colors(image_path: str, num_colors: int = 5) -> List[str]:
    """Extract subject-aware colors prioritizing foreground objects."""
    if not (OPENCV_AVAILABLE and SKIMAGE_AVAILABLE):
        # Fallback to simple color extraction if advanced libraries not available
        return _extract_salient_colors_simple(image_path, num_colors)
    
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize for efficiency
        max_size = 200
        height, width = image_rgb.shape[:2]
        if max(height, width) > max_size:
            scale = max_size / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image_rgb = cv2.resize(image_rgb, (new_width, new_height))
        
        # Segment foreground
        foreground_mask = _segment_foreground(image_rgb)
        
        # Extract colors from foreground only
        foreground_pixels = image_rgb[foreground_mask]
        
        if len(foreground_pixels) == 0:
            # Fallback to full image if no foreground detected
            foreground_pixels = image_rgb.reshape(-1, 3)
        
        # Convert to LAB color space for better clustering
        lab_image = color.rgb2lab(foreground_pixels.reshape(-1, 1, 3))
        lab_pixels = lab_image.reshape(-1, 3)
        
        # Apply K-means clustering in LAB space
        kmeans = KMeans(n_clusters=num_colors, n_init=3, random_state=42)
        cluster_labels = kmeans.fit_predict(lab_pixels)
        
        # Count pixels per cluster
        unique_labels, counts = np.unique(cluster_labels, return_counts=True)
        
        # Convert cluster centers back to RGB
        colors_with_proportions = []
        for i, (label, count) in enumerate(zip(unique_labels, counts)):
            if count > 0:  # Only include clusters with pixels
                # Convert LAB center back to RGB
                lab_center = kmeans.cluster_centers_[label]
                lab_center_reshaped = lab_center.reshape(1, 1, 3)
                rgb_center = color.lab2rgb(lab_center_reshaped).reshape(3)
                
                # Convert to hex
                hex_color = "#{:02x}{:02x}{:02x}".format(
                    int(rgb_center[0] * 255),
                    int(rgb_center[1] * 255),
                    int(rgb_center[2] * 255)
                )
                
                proportion = count / len(foreground_pixels)
                colors_with_proportions.append((hex_color, proportion))
        
        # Apply perceptual color weights
        weighted_colors = _apply_perceptual_color_weights(colors_with_proportions)
        
        # Return top colors as hex strings
        return [color[0] for color in weighted_colors[:num_colors]]
        
    except Exception as e:
        logger.error(f"Error in subject-aware color extraction: {e}")
        # Fallback to simple color extraction
        return _extract_salient_colors_simple(image_path, num_colors)

def _extract_salient_colors_simple(image_path: str, num_colors: int = 5) -> List[str]:
    """Simple fallback color extraction."""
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

# Legacy functions for backward compatibility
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

def _extract_salient_colors(image_path: str, num_colors: int = 6) -> List[str]:
    """Extract the most salient colors from an image (now uses subject-aware method)."""
    return _extract_subject_aware_colors(image_path, num_colors)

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