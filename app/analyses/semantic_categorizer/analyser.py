import json
from typing import List, Tuple, Union, Dict, Any
import logging

# Set up logger
logger = logging.getLogger(__name__)

# Try to import sentence transformers
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("Sentence transformers not available, using fallback methods")

# -----------------------------------------------------------------------------------
# Analysis metadata
# -----------------------------------------------------------------------------------
name = "semantic_categorizer"
description = (
    "Uses sentence transformers to semantically categorize object detection results "
    "from ml_basics into four high-level categories: lifeform, land, water, and manmade. "
    "Provides similarity scores across all categories rather than single assignment."
)
version = "1.0.0"
author = "Image Analysis Service"
tags = ["semantic", "categorization", "nlp", "transformers", "ml"]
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
            "description": "Output from ml_basics analyser containing classifications",
            "properties": {
                "classifications": {
                    "type": "object",
                    "description": "Object classifications from ml_basics"
                },
                "salient_colors": {
                    "type": "array",
                    "description": "Salient colors from ml_basics"
                }
            }
        }
    },
    "required": ["image_path", "ml_basics"]
}

output_schema: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "category_similarities": {
            "type": "object",
            "description": "Similarity scores for each detected object across all four categories",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "lifeform": {"type": "number", "description": "Similarity to lifeform category"},
                    "land": {"type": "number", "description": "Similarity to land category"},
                    "water": {"type": "number", "description": "Similarity to water category"},
                    "manmade": {"type": "number", "description": "Similarity to manmade category"}
                },
                "required": ["lifeform", "land", "water", "manmade"]
            }
        },
        "aggregated_scores": {
            "type": "object",
            "description": "Overall similarity scores for the image across all categories",
            "properties": {
                "lifeform": {"type": "number", "description": "Aggregated lifeform similarity"},
                "land": {"type": "number", "description": "Aggregated land similarity"},
                "water": {"type": "number", "description": "Aggregated water similarity"},
                "manmade": {"type": "number", "description": "Aggregated manmade similarity"}
            },
            "required": ["lifeform", "land", "water", "manmade"]
        },
        "model_info": {
            "type": "object",
            "description": "Information about the model used",
            "properties": {
                "model_name": {"type": "string"},
                "available": {"type": "boolean"}
            }
        }
    },
    "required": ["category_similarities", "aggregated_scores", "model_info"]
}

# Dependencies
dependencies: List[str] = ["ml_basics"]

# -----------------------------------------------------------------------------------
# Category definitions and model setup
# -----------------------------------------------------------------------------------

# Category descriptions for semantic matching
CATEGORY_DESCRIPTIONS = {
    "lifeform": "living organisms, animals, plants, people, living things, biological entities",
    "land": "terrestrial environments, landscapes, mountains, forests, deserts, natural land features, ground, earth, soil, terrain",
    "water": "aquatic environments, bodies of water, oceans, lakes, rivers, water features",
    "manmade": "human-made objects, objects, things, structures, buildings, vehicles, technology, artificial structures, manufactured items"
}

def _get_model():
    """Get or initialize the sentence transformer model."""
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        return None
    
    try:
        # Use a lightweight model for speed
        model = SentenceTransformer('all-MiniLM-L6-v2')
        return model
    except Exception as e:
        logger.error(f"Error loading sentence transformer model: {e}")
        return None

def _calculate_similarities(model, object_name: str) -> Dict[str, float]:
    """Calculate similarity scores for an object across all categories."""
    if model is None:
        logger.critical("Sentence transformer model is not available. Exiting application.")
        import sys
        sys.exit("Fatal error: Sentence transformer model is required but not available.")
    
    try:
        # Create embeddings for the object and all categories
        texts = [object_name] + list(CATEGORY_DESCRIPTIONS.values())
        embeddings = model.encode(texts)
        
        # Calculate cosine similarities between object and each category
        object_embedding = embeddings[0].reshape(1, -1)
        category_embeddings = embeddings[1:]
        
        similarities = cosine_similarity(object_embedding, category_embeddings)[0]
        
        # Convert to dictionary
        categories = list(CATEGORY_DESCRIPTIONS.keys())
        return dict(zip(categories, similarities.tolist()))
        
    except Exception as e:
        logger.error(f"Error calculating similarities for '{object_name}': {e}")
        return {"lifeform": 0.25, "land": 0.25, "water": 0.25, "manmade": 0.25}

def _aggregate_scores(category_similarities: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Aggregate similarity scores across all objects."""
    if not category_similarities:
        return {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.0}
    
    # Sum up scores for each category
    aggregated = {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.0}
    count = 0
    
    for object_name, similarities in category_similarities.items():
        for category, score in similarities.items():
            aggregated[category] += score
        count += 1
    
    # Average the scores
    if count > 0:
        for category in aggregated:
            aggregated[category] /= count
    
    return aggregated

# -----------------------------------------------------------------------------------
# Core analysis routine
# -----------------------------------------------------------------------------------

def analyse_image(inputs: Dict[str, Any]) -> Union[Dict[str, Any], Dict[str, str]]:
    """Perform semantic categorization of ml_basics output."""
    try:
        # Extract inputs with better error handling
        image_path = inputs.get("image_path")
        ml_basics_output = inputs.get("ml_basics")
        
        if not image_path:
            raise ValueError("'image_path' is required in inputs")
        
        # More flexible validation for ml_basics output
        if ml_basics_output is None:
            raise ValueError("'ml_basics' output is required in inputs")
        
        # Handle case where ml_basics_output might be a string (JSON) or dict
        if isinstance(ml_basics_output, str):
            try:
                ml_basics_output = json.loads(ml_basics_output)
            except json.JSONDecodeError:
                raise ValueError("'ml_basics' output is not valid JSON")
        
        # Extract classifications with better error handling
        classifications = ml_basics_output.get("classifications", {})
        
        if not classifications:
            logger.warning("No classifications found in ml_basics output")
            # Return default result with no objects
            return {
                "category_similarities": {},
                "aggregated_scores": {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.0},
                "model_info": {
                    "model_name": "fallback",
                    "available": SENTENCE_TRANSFORMERS_AVAILABLE
                }
            }
        
        # Get model
        model = _get_model()
        model_name = "all-MiniLM-L6-v2" if model else "fallback"
        
        # Calculate similarities for each detected object
        category_similarities = {}
        
        # Process classifications more robustly
        for category, objects in classifications.items():
            # if category == "unknown":
            #     continue  # Skip unknown category
            
            # Handle different possible formats of objects
            if isinstance(objects, list):
                for item in objects:
                    if isinstance(item, (list, tuple)) and len(item) >= 1:
                        object_name = str(item[0])
                    elif isinstance(item, str):
                        object_name = item
                    else:
                        continue
                    
                    # Calculate similarity scores for this object
                    similarities = _calculate_similarities(model, object_name)
                    
                    # Store with object name as key
                    category_similarities[object_name] = similarities
            elif isinstance(objects, dict):
                # Handle case where objects might be a dict
                for object_name, confidence in objects.items():
                    similarities = _calculate_similarities(model, str(object_name))
                    category_similarities[str(object_name)] = similarities
        
        # Aggregate scores across all objects
        aggregated_scores = _aggregate_scores(category_similarities)
        
        # Prepare result
        result = {
            "category_similarities": category_similarities,
            "aggregated_scores": aggregated_scores,
            "model_info": {
                "model_name": model_name,
                "available": SENTENCE_TRANSFORMERS_AVAILABLE
            }
        }
        
        return result
        
    except Exception as e:
        logger.error(f"Error in semantic categorization: {e}")
        # Return a more informative error response
        return {
            "error": str(e),
            "category_similarities": {},
            "aggregated_scores": {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.0},
            "model_info": {
                "model_name": "error",
                "available": False
            }
        } 