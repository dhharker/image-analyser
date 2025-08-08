import json
import os
import math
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
        efficientnet_v2_s, EfficientNet_V2_S_Weights,
        convnext_tiny, ConvNeXt_Tiny_Weights,
        swin_t, Swin_T_Weights
    )
    # Add detection model imports
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn, fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_Weights, FasterRCNN_ResNet50_FPN_V2_Weights
    )
    TORCH_AVAILABLE = True

except ImportError as e:
    logger.critical(f"Fatal ImportError: {e}")
    import sys
    sys.exit(f"Fatal error: Required dependency could not be imported: {e}")

# Required: Hugging Face Transformers for OWLv2 zero-shot detection
try:
    from transformers import Owlv2Processor, Owlv2ForObjectDetection  # type: ignore
except Exception as e:
    logger.critical(f"Fatal ImportError for Transformers/OWLv2: {e}")
    import sys
    sys.exit(f"Fatal error: 'transformers' is required for OWLv2 animal detection: {e}")

# -----------------------------------------------------------------------------------
# Analysis metadata
# -----------------------------------------------------------------------------------
name = "ml_basics"
description = (
    "Advanced ML-based image analyser using multiple pre-trained models optimized for "
    "outdoor scenes and water detection, with intelligent classification and "
    "subject-aware color analysis. Now includes human detection capabilities."
)
version = "2.1.0"
author = "Image Analysis Service"
tags = ["ml", "classification", "colors", "image-analysis", "efficient", "outdoor", "water", "human-detection"]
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
        "human_detection": {
            "type": "object",
            "description": "Human detection results with bounding boxes and confidence scores",
            "properties": {
                "people_detected": {"type": "integer", "description": "Number of people detected"},
                "detections": {
                    "type": "array",
                    "description": "List of human detections with bounding boxes and confidence",
                    "items": {
                        "type": "object",
                        "properties": {
                            "confidence": {"type": "number", "description": "Detection confidence (0-1)"},
                            "bbox": {
                                "type": "array",
                                "description": "Normalized bounding box [x1, y1, x2, y2] in [0,1] relative to image width/height",
                                "items": {"type": "number"}
                            },
                            "bbox_area": {
                                "type": "number",
                                "description": "Proportion of the image covered by the bounding box (0-1)"
                            }
                        }
                    }
                }
            }
        },
        "salient_colors": {
            "type": "array",
            "description": "Most salient colors as hex codes",
            "items": {"type": "string"}
        }
    },
    "required": ["model_predictions", "human_detection", "salient_colors"]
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
        # Prefer newer V2 weights
        'weights': ResNet50_Weights.IMAGENET1K_V2,
        'strengths': ['general_objects', 'baseline', 'reliable_detection'],
        'confidence_boost': 1.0
    },
    'resnet101': {
        'model': resnet101,
        # Prefer newer V2 weights
        'weights': ResNet101_Weights.IMAGENET1K_V2,
        'strengths': ['human_detection', 'people_objects', 'complex_scenes', 'reliable_classification'],
        'confidence_boost': 1.3
    },
    'efficientnet_v2_s': {
        'model': efficientnet_v2_s,
        'weights': EfficientNet_V2_S_Weights.IMAGENET1K_V1,
        'strengths': ['water_motion', 'natural_forms', 'fine_details', 'outdoor_scenes'],
        'confidence_boost': 1.5
    }
}

# Human detection model configuration
HUMAN_DETECTION_CONFIG = {
    # Use newer v2 weights by default if available
    'weights': FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
    'confidence_threshold': 0.5,
    'person_class_id': 1  # COCO dataset person class
}

OWLV2_MODEL_ID: str = os.getenv("OWLV2_MODEL_ID", "google/owlv2-base-patch16")
OWLV2_ANIMAL_THRESHOLD: float = float(os.getenv("OWLV2_ANIMAL_THRESHOLD", "0.2"))


# -----------------------------------------------------------------------------------
# Human Detection Functions
# -----------------------------------------------------------------------------------

def _detect_humans(image_path: str) -> Dict[str, Any]:
    """Detect humans in an image using Faster R-CNN."""
    if not TORCH_AVAILABLE:
        return {"people_detected": 0, "detections": []}
    
    try:
        # Load the detection model (prefer v2 FPN variant)
        try:
            model = fasterrcnn_resnet50_fpn_v2(weights=HUMAN_DETECTION_CONFIG['weights'])
        except Exception:
            # Fallback to v1 if v2 import/weights not available
            model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
        model.eval()
        
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        transform = transforms.Compose([
            transforms.ToTensor()
        ])
        
        input_tensor = transform(image).unsqueeze(0)
        
        # Perform detection
        with torch.no_grad():
            predictions = model(input_tensor)
        
        # Extract person detections
        detections = []
        people_count = 0
        
        if len(predictions) > 0:
            boxes = predictions[0]['boxes']
            scores = predictions[0]['scores']
            labels = predictions[0]['labels']
            
            for box, score, label in zip(boxes, scores, labels):
                # Check if this is a person detection
                if label.item() == HUMAN_DETECTION_CONFIG['person_class_id']:
                    confidence = score.item()
                    
                    # Apply confidence threshold
                    if confidence >= HUMAN_DETECTION_CONFIG['confidence_threshold']:
                        people_count += 1
                        # Normalize bbox to [0,1] using image width/height
                        x1, y1, x2, y2 = box.tolist()
                        nx1 = max(0.0, min(1.0, x1 / width))
                        ny1 = max(0.0, min(1.0, y1 / height))
                        nx2 = max(0.0, min(1.0, x2 / width))
                        ny2 = max(0.0, min(1.0, y2 / height))
                        norm_bbox = [nx1, ny1, nx2, ny2]
                        # Proportion of pixels within bbox based on normalized coordinates
                        bbox_area = max(0.0, min(1.0, (nx2 - nx1) * (ny2 - ny1)))
                        # Exponentially scale down confidence for very small boxes
                        adjusted_confidence = confidence
                        if bbox_area <= 0.3:
                            decay_scale = math.exp((bbox_area - 0.3) / 0.1)
                            adjusted_confidence = max(0.0, min(1.0, confidence * decay_scale))

                        detections.append({
                            'confidence': adjusted_confidence,
                            'bbox': norm_bbox,
                            'bbox_area': bbox_area
                        })
        
        return {
            "people_detected": people_count,
            "detections": detections
        }
        
    except Exception as e:
        logger.error(f"Error in human detection: {e}")
        return {"people_detected": 0, "detections": []}

# -----------------------------------------------------------------------------------
# Advanced Classification Functions
# -----------------------------------------------------------------------------------

def _detect_animals_owlvit(image_path: str) -> Dict[str, float]:
    """Zero-shot detect presence of animals using OWLv2 (Transformers).
    Returns a mapping of canonical broad labels to aggregated confidence.
    Labels emitted (broad, non-fine): 'animal', 'mammal', 'bird', 'fish', 'reptile', 'amphibian',
    'insect', 'arachnid', 'crustacean', 'mollusc', 'worm', 'marine animal', 'invertebrate'.
    """
    if not TORCH_AVAILABLE:
        return {}
    # Model is mandatory; if loading fails, raise a fatal error
    try:
        global _OWLV2_MODEL, _OWLV2_PROCESSOR
        if _OWLV2_MODEL is None or _OWLV2_PROCESSOR is None:
            _OWLV2_PROCESSOR = Owlv2Processor.from_pretrained(OWLV2_MODEL_ID)
            _OWLV2_MODEL = Owlv2ForObjectDetection.from_pretrained(OWLV2_MODEL_ID)
            _OWLV2_MODEL.eval()
    except Exception as e:
        logger.critical(f"Fatal error loading OWLv2 model '{OWLV2_MODEL_ID}': {e}")
        import sys
        sys.exit(f"Fatal error: Failed to load OWLv2 model '{OWLV2_MODEL_ID}': {e}")

    try:
        image = Image.open(image_path).convert("RGB")
        # Broad, non-fine prompts (both templated and bare terms)
        base_terms = [
            "animal", "mammal", "bird", "fish", "reptile", "amphibian",
            "insect", "arachnid", "crustacean", "mollusc", "worm",
            "marine animal", "invertebrate"
        ]

        def article(t: str) -> str:
            return "an" if t[:1].lower() in {"a", "e", "i", "o", "u"} else "a"

        queries = []
        for t in base_terms:
            queries.append(t)
            queries.append(f"a photo of {article(t)} {t}")

        # Processor expects list per image
        inputs = _OWLV2_PROCESSOR(text=[queries], images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = _OWLV2_MODEL(**inputs)

        target_sizes = torch.tensor([(image.height, image.width)])
        results = _OWLV2_PROCESSOR.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=max(0.0, min(1.0, OWLV2_ANIMAL_THRESHOLD)),
            text_labels=[queries],
        )
        result = results[0] if results else None
        if not result:
            return {}
        scores = result.get("scores")
        label_strings = result.get("text_labels")
        if scores is None or label_strings is None or len(scores) == 0:
            return {}

        # Canonicalize labels (strip template prefix)
        def canonicalize(label: str) -> str:
            l = label.lower().strip()
            if l.startswith("a photo of an "):
                l = l[len("a photo of an "):]
            elif l.startswith("a photo of a "):
                l = l[len("a photo of a "):]
            return l

        label_to_scores: Dict[str, List[float]] = {}
        for s, lbl in zip(scores, label_strings):
            can = canonicalize(lbl)
            # Only keep labels we emitted in base_terms
            if can not in base_terms:
                continue
            score_val = float(s.item()) if hasattr(s, "item") else float(s)
            label_to_scores.setdefault(can, []).append(score_val)

        # Aggregate: max score per label
        aggregated: Dict[str, float] = {lbl: max(vals) for lbl, vals in label_to_scores.items() if vals}

        # Ensure 'animal' reflects overall presence: take max across all labels as well
        if aggregated:
            overall_max = max(aggregated.values())
            aggregated['animal'] = max(aggregated.get('animal', 0.0), overall_max)

        return aggregated
    except Exception as e:
        logger.critical(f"Fatal error during OWLv2 inference: {e}")
        import sys
        sys.exit(f"Fatal error: OWLv2 inference failed: {e}")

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

_OWLV2_MODEL = None
_OWLV2_PROCESSOR = None

def _detect_animal_with_owlv2(image_path: str) -> Tuple[int, float]:
    """Backward-compat shim; now calls mandatory OWLv2 path."""
    return _detect_animals_owlvit(image_path)

def _classify_image_advanced(image_path: str) -> Dict[str, List[Tuple[str, float]]]:
    """Advanced classification using multiple models optimized for different scene types."""
    if not TORCH_AVAILABLE:
        logger.critical("PyTorch is required for advanced classification. Exiting application.")
        import sys
        sys.exit("Fatal error: PyTorch is required for ml_basics advanced classification.")
    
    try:
        # Use all six models for maximum coverage and consistency
        models = ['swin', 'efficientnet', 'convnext', 'resnet', 'resnet101', 'efficientnet_v2_s']
        
        logger.info(f"Using all six models for classification: {models}")
        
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
    """Perform advanced ML-based image analysis with multi-model optimization and human detection."""
    try:
        image_path = inputs.get("image_path")
        if not image_path:
            raise ValueError("'image_path' is required in inputs")
        
        if not os.path.exists(image_path):
            raise ValueError(f"Image file not found: {image_path}")
        
        # Perform classification
        model_predictions = _classify_image_advanced(image_path)
        
        # Perform human detection
        human_detection = _detect_humans(image_path)
        
        # Add human detection predictions to existing model arrays for semantic classifier access
        if human_detection.get('people_detected', 0) > 0:
            # Calculate average confidence from all detections
            avg_confidence = sum(d['confidence'] for d in human_detection.get('detections', [])) / len(human_detection.get('detections', []))
            
            model_predictions['fasterrcnn_resnet50_fpn'] = [
                ['person', avg_confidence]
            ]
        
        # Perform mandatory OWLv2 zero-shot animal detection
        owl_results = _detect_animals_owlvit(image_path)
        if owl_results:
            # Emit specific broad labels as individual predictions
            model_predictions['owlv2_zero_shot'] = [
                [label, conf] for label, conf in owl_results.items() if conf >= OWLV2_ANIMAL_THRESHOLD
            ]

        # Extract salient colors
        salient_colors = _extract_salient_colors(image_path)
        
        # Return results
        return {
            "model_predictions": model_predictions,
            "human_detection": human_detection,
            "salient_colors": salient_colors
        }
        
    except Exception as e:
        logger.error(f"Error in ml_basics analysis: {e}")
        return {"error": str(e)}