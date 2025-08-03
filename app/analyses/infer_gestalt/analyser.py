import json
from typing import List, Tuple, Union, Dict, Any
import logging

# Set up logger
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------------
# Analysis metadata
# -----------------------------------------------------------------------------------
name = "infer_gestalt"
description = (
    "Combines ml_basics confidence scores with semantic_categorizer similarity scores "
    "to create weighted, normalized gestalt scores for land, life, manmade, and water categories. "
    "Multiplies category similarities by confidence scores and normalizes the highest score to 1."
)
version = "1.0.0"
author = "Image Analysis Service"
tags = ["gestalt", "weighted", "normalized", "aggregation", "ml"]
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
        },
        "ml_basics": {
            "type": "object",
            "description": "Output from ml_basics analyser containing classifications and confidence scores",
            "properties": {
                "classifications": {
                    "type": "object",
                    "description": "Object classifications from ml_basics with confidence scores"
                },
                "salient_colors": {
                    "type": "array",
                    "description": "Salient colors from ml_basics"
                }
            }
        },
        "semantic_categorizer": {
            "type": "object",
            "description": "Output from semantic_categorizer analyser containing category similarities",
            "properties": {
                "category_similarities": {
                    "type": "object",
                    "description": "Similarity scores for each detected object across all four categories"
                },
                "aggregated_scores": {
                    "type": "object",
                    "description": "Overall similarity scores for the image across all categories"
                }
            }
        }
    },
    "required": ["image_path", "ml_basics", "semantic_categorizer"]
}

output_schema: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "gestalt_scores": {
            "type": "object",
            "description": "Normalized gestalt scores for each category (highest score normalized to 1)",
            "properties": {
                "land": {"type": "number", "description": "Normalized land gestalt score"},
                "life": {"type": "number", "description": "Normalized life gestalt score"},
                "manmade": {"type": "number", "description": "Normalized manmade gestalt score"},
                "water": {"type": "number", "description": "Normalized water gestalt score"}
            },
            "required": ["land", "life", "manmade", "water"]
        },
        "raw_weighted_scores": {
            "type": "object",
            "description": "Raw weighted scores before normalization",
            "properties": {
                "land": {"type": "number", "description": "Raw weighted land score"},
                "life": {"type": "number", "description": "Raw weighted life score"},
                "manmade": {"type": "number", "description": "Raw weighted manmade score"},
                "water": {"type": "number", "description": "Raw weighted water score"}
            },
            "required": ["land", "life", "manmade", "water"]
        },
        "processing_info": {
            "type": "object",
            "description": "Information about the processing steps",
            "properties": {
                "objects_processed": {"type": "number", "description": "Number of objects processed"},
                "normalization_factor": {"type": "number", "description": "Factor used for normalization"}
            }
        }
    },
    "required": ["gestalt_scores", "raw_weighted_scores", "processing_info"]
}

# Dependencies
dependencies: List[str] = ["ml_basics", "semantic_categorizer"]

# -----------------------------------------------------------------------------------
# Processing functions
# -----------------------------------------------------------------------------------

def _extract_confidence_scores(ml_basics_output: Dict[str, Any]) -> Dict[str, float]:
    """Extract confidence scores for each detected object from ml_basics output."""
    confidence_scores = {}
    
    try:
        classifications = ml_basics_output.get("classifications", {})
        
        for category, objects in classifications.items():
            if isinstance(objects, list):
                for item in objects:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        object_name = str(item[0])
                        confidence = float(item[1])
                        confidence_scores[object_name] = confidence
                    elif isinstance(item, str):
                        # If only object name is provided, use default confidence
                        object_name = item
                        confidence_scores[object_name] = 0.5
            elif isinstance(objects, dict):
                # Handle case where objects might be a dict
                for object_name, confidence in objects.items():
                    confidence_scores[str(object_name)] = float(confidence)
        
        return confidence_scores
        
    except Exception as e:
        logger.error(f"Error extracting confidence scores: {e}")
        return {}

def _calculate_weighted_scores(
    confidence_scores: Dict[str, float],
    category_similarities: Dict[str, Dict[str, float]]
) -> Dict[str, float]:
    """Calculate weighted scores by multiplying confidence by similarity scores."""
    weighted_scores = {"land": 0.0, "life": 0.0, "manmade": 0.0, "water": 0.0}
    
    try:
        for object_name, confidence in confidence_scores.items():
            if object_name in category_similarities:
                similarities = category_similarities[object_name]
                
                # Map 'lifeform' to 'life' for consistency
                life_similarity = similarities.get("lifeform", 0.0)
                
                # Add weighted scores
                weighted_scores["land"] += confidence * similarities.get("land", 0.0)
                weighted_scores["life"] += confidence * life_similarity
                weighted_scores["manmade"] += confidence * similarities.get("manmade", 0.0)
                weighted_scores["water"] += confidence * similarities.get("water", 0.0)
        
        return weighted_scores
        
    except Exception as e:
        logger.error(f"Error calculating weighted scores: {e}")
        return {"land": 0.0, "life": 0.0, "manmade": 0.0, "water": 0.0}

def _normalize_scores(weighted_scores: Dict[str, float]) -> Dict[str, float]:
    """Normalize scores so the highest score becomes 1.0."""
    try:
        max_score = max(weighted_scores.values())
        
        if max_score <= 0:
            # If all scores are 0 or negative, return equal scores
            return {"land": 0.25, "life": 0.25, "manmade": 0.25, "water": 0.25}
        
        normalized_scores = {}
        for category, score in weighted_scores.items():
            normalized_scores[category] = score / max_score
        
        return normalized_scores
        
    except Exception as e:
        logger.error(f"Error normalizing scores: {e}")
        return {"land": 0.25, "life": 0.25, "manmade": 0.25, "water": 0.25}

# -----------------------------------------------------------------------------------
# Core analysis routine
# -----------------------------------------------------------------------------------

def analyse_image(inputs: Dict[str, Any]) -> Union[Dict[str, Any], Dict[str, str]]:
    """Perform gestalt analysis by combining ml_basics and semantic_categorizer outputs."""
    try:
        # Extract inputs
        image_path = inputs.get("image_path")
        ml_basics_output = inputs.get("ml_basics")
        semantic_categorizer_output = inputs.get("semantic_categorizer")
        
        if not image_path:
            raise ValueError("'image_path' is required in inputs")
        
        if ml_basics_output is None:
            raise ValueError("'ml_basics' output is required in inputs")
        
        if semantic_categorizer_output is None:
            raise ValueError("'semantic_categorizer' output is required in inputs")
        
        # Handle case where outputs might be strings (JSON)
        if isinstance(ml_basics_output, str):
            try:
                ml_basics_output = json.loads(ml_basics_output)
            except json.JSONDecodeError:
                raise ValueError("'ml_basics' output is not valid JSON")
        
        if isinstance(semantic_categorizer_output, str):
            try:
                semantic_categorizer_output = json.loads(semantic_categorizer_output)
            except json.JSONDecodeError:
                raise ValueError("'semantic_categorizer' output is not valid JSON")
        
        # Extract confidence scores from ml_basics
        confidence_scores = _extract_confidence_scores(ml_basics_output)
        
        # Extract category similarities from semantic_categorizer
        category_similarities = semantic_categorizer_output.get("category_similarities", {})
        
        # Calculate weighted scores
        weighted_scores = _calculate_weighted_scores(confidence_scores, category_similarities)
        
        # Normalize scores
        gestalt_scores = _normalize_scores(weighted_scores)
        
        # Calculate processing info
        objects_processed = len(confidence_scores)
        max_score = max(weighted_scores.values()) if weighted_scores else 1.0
        
        # Prepare result
        result = {
            "gestalt_scores": gestalt_scores,
            "raw_weighted_scores": weighted_scores,
            "processing_info": {
                "objects_processed": objects_processed,
                "normalization_factor": max_score
            }
        }
        
        return result
        
    except Exception as e:
        logger.error(f"Error in infer_gestalt analysis: {e}")
        return {
            "error": str(e),
            "gestalt_scores": {"land": 0.25, "life": 0.25, "manmade": 0.25, "water": 0.25},
            "raw_weighted_scores": {"land": 0.0, "life": 0.0, "manmade": 0.0, "water": 0.0},
            "processing_info": {
                "objects_processed": 0,
                "normalization_factor": 1.0
            }
        } 