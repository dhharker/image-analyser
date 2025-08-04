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
version = "2.0.0"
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
            "description": "Output from ml_basics analyser containing model predictions",
            "properties": {
                "model_predictions": {
                    "type": "object",
                    "description": "Model predictions from ml_basics with class names and confidence scores"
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
# Enhanced category definitions and model setup
# -----------------------------------------------------------------------------------

# Improved category descriptions with multiple variations for better semantic matching
CATEGORY_DESCRIPTIONS = {
    "lifeform": [
        "living organisms, animals, humans, people, mammals, birds, fish, insects, reptiles, amphibians, plants, trees, flowers, wildlife, creatures, beings, life forms, biological entities",
        "living things, creatures, animals, people, wildlife, flora, fauna, living beings, biological organisms",
        "animals, humans, birds, fish, mammals, insects, plants, living creatures, wildlife, biological life"
    ],
    "land": [
        "terrestrial environments, landscapes, mountains, hills, forests, deserts, plains, terrain, ground, earth, soil, natural land features, geological formations, landforms, countryside, rural areas",
        "landscapes, mountains, forests, deserts, terrain, natural land, geological features, countryside, rural environments",
        "mountains, hills, forests, deserts, plains, terrain, natural landscapes, geological formations, land features"
    ],
    "water": [
        "bodies of water, lakes, rivers, oceans, seas, streams, ponds, water features, aquatic environments, water bodies, marine environments, water surfaces, liquid water, water areas",
        "lakes, rivers, oceans, seas, water bodies, aquatic environments, water features, marine areas",
        "water bodies, lakes, rivers, oceans, seas, streams, ponds, aquatic environments, water features"
    ],
    "manmade": [
        "man-made structures, buildings, vehicles, technology, artificial objects, manufactured items, architecture, roads, bridges, infrastructure, construction, human-made objects, industrial structures, urban development",
        "buildings, vehicles, technology, artificial structures, manufactured items, architecture, infrastructure, human-made objects",
        "man-made objects, buildings, vehicles, technology, artificial structures, manufactured items, architecture, infrastructure"
    ]
}

# Direct mapping for common objects to improve accuracy
DIRECT_MAPPINGS = {
    # Lifeform objects
    "person": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "human": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "animal": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "dog": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "cat": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "bird": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "fish": {"lifeform": 0.8, "land": 0.0, "water": 0.2, "manmade": 0.0},
    "elephant": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "meerkat": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "snake": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "garter snake": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    
    # Land objects
    "mountain": {"lifeform": 0.0, "land": 0.9, "water": 0.0, "manmade": 0.1},
    "hill": {"lifeform": 0.0, "land": 0.9, "water": 0.0, "manmade": 0.1},
    "cliff": {"lifeform": 0.0, "land": 0.8, "water": 0.1, "manmade": 0.1},
    "forest": {"lifeform": 0.2, "land": 0.8, "water": 0.0, "manmade": 0.0},
    "desert": {"lifeform": 0.0, "land": 0.9, "water": 0.0, "manmade": 0.1},
    "cliff dwelling": {"lifeform": 0.1, "land": 0.7, "water": 0.0, "manmade": 0.2},
    "promontory": {"lifeform": 0.0, "land": 0.8, "water": 0.2, "manmade": 0.0},
    
    # Water objects
    "lake": {"lifeform": 0.0, "land": 0.1, "water": 0.9, "manmade": 0.0},
    "river": {"lifeform": 0.0, "land": 0.1, "water": 0.9, "manmade": 0.0},
    "ocean": {"lifeform": 0.0, "land": 0.0, "water": 0.9, "manmade": 0.1},
    "sea": {"lifeform": 0.0, "land": 0.0, "water": 0.9, "manmade": 0.1},
    "lakeside": {"lifeform": 0.0, "land": 0.3, "water": 0.7, "manmade": 0.0},
    "seashore": {"lifeform": 0.0, "land": 0.4, "water": 0.6, "manmade": 0.0},
    "sandbar": {"lifeform": 0.0, "land": 0.3, "water": 0.7, "manmade": 0.0},
    "breakwater": {"lifeform": 0.0, "land": 0.1, "water": 0.6, "manmade": 0.3},
    "submarine": {"lifeform": 0.0, "land": 0.0, "water": 0.7, "manmade": 0.3},
    "dock": {"lifeform": 0.0, "land": 0.1, "water": 0.6, "manmade": 0.3},
    
    # Manmade objects - reduced bias towards manmade
    "building": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "house": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "car": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "truck": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "train": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "airplane": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "boat": {"lifeform": 0.0, "land": 0.0, "water": 0.4, "manmade": 0.6},  # Reduced manmade
    "ship": {"lifeform": 0.0, "land": 0.0, "water": 0.4, "manmade": 0.6},  # Reduced manmade
    "bridge": {"lifeform": 0.0, "land": 0.1, "water": 0.3, "manmade": 0.6},  # Reduced manmade
    "road": {"lifeform": 0.0, "land": 0.2, "water": 0.0, "manmade": 0.8},
    "dam": {"lifeform": 0.0, "land": 0.35, "water": 0.55, "manmade": 0.8},
    "pier": {"lifeform": 0.0, "land": 0.1, "water": 0.5, "manmade": 0.4},  # Further reduced manmade
    "viaduct": {"lifeform": 0.0, "land": 0.1, "water": 0.1, "manmade": 0.8},
    "steel arch bridge": {"lifeform": 0.0, "land": 0.1, "water": 0.3, "manmade": 0.6},  # Reduced manmade
    "aircraft carrier": {"lifeform": 0.0, "land": 0.0, "water": 0.4, "manmade": 0.6},  # Reduced manmade
    "dome": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "fountain": {"lifeform": 0.0, "land": 0.1, "water": 0.4, "manmade": 0.5},  # Reduced manmade
    "potter's wheel": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "steel drum": {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.9},
    "solar dish": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "bobsled": {"lifeform": 0.0, "land": 0.1, "water": 0.1, "manmade": 0.8},
    "bullet train": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9},
    "wreck": {"lifeform": 0.0, "land": 0.1, "water": 0.3, "manmade": 0.6},  # Reduced manmade
    "bannister": {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.9},
    "wing": {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.9},
    "clock": {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.9},
    "analog clock": {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.9},
    "wall clock": {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.9},
    "bell cote": {"lifeform": 0.0, "land": 0.1, "water": 0.0, "manmade": 0.9}
}

def _get_model():
    """Get or initialize the sentence transformer model."""
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        return None
    
    try:
        # Use a more powerful model for better semantic understanding
        model = SentenceTransformer('all-mpnet-base-v2')
        return model
    except Exception as e:
        logger.error(f"Error loading sentence transformer model: {e}")
        # Fallback to the lighter model
        try:
            model = SentenceTransformer('all-MiniLM-L6-v2')
            return model
        except Exception as e2:
            logger.error(f"Error loading fallback model: {e2}")
            return None

def _calculate_similarities_enhanced(model, object_name: str, confidence: float = 1.0) -> Dict[str, float]:
    """Calculate enhanced similarity scores for an object across all categories."""
    if model is None:
        logger.critical("Sentence transformer model is not available. Exiting application.")
        import sys
        sys.exit("Fatal error: Sentence transformer model is required but not available.")
    
    # Check direct mappings first
    object_lower = object_name.lower()
    if object_lower in DIRECT_MAPPINGS:
        base_scores = DIRECT_MAPPINGS[object_lower].copy()
        # For direct mappings, we don't apply confidence weighting here
        # as it will be applied during aggregation
        return base_scores
    
    try:
        # Create enhanced text descriptions for better semantic matching
        object_descriptions = [
            object_name,
            f"a {object_name}",
            f"the {object_name}",
            f"this {object_name}",
            f"an {object_name}" if object_name[0].lower() in 'aeiou' else f"a {object_name}"
        ]
        
        # Create category descriptions with multiple variations
        category_texts = []
        for category, descriptions in CATEGORY_DESCRIPTIONS.items():
            for desc in descriptions:
                category_texts.append((category, desc))
        
        # Combine all texts for embedding
        all_texts = object_descriptions + [desc for _, desc in category_texts]
        embeddings = model.encode(all_texts)
        
        # Calculate similarities between object descriptions and category descriptions
        object_embeddings = embeddings[:len(object_descriptions)]
        category_embeddings = embeddings[len(object_descriptions):]
        
        # Calculate average similarity across all object descriptions
        similarities = {}
        for category in ["lifeform", "land", "water", "manmade"]:
            category_scores = []
            for obj_emb in object_embeddings:
                # Find all category descriptions for this category
                category_indices = [i for i, (cat, _) in enumerate(category_texts) if cat == category]
                if category_indices:
                    cat_embs = category_embeddings[category_indices]
                    # Calculate cosine similarity
                    sim_scores = cosine_similarity(obj_emb.reshape(1, -1), cat_embs)[0]
                    category_scores.extend(sim_scores.tolist())
            
            # Take the maximum similarity for this category
            if category_scores:
                max_sim = max(category_scores)
                similarities[category] = max_sim
            else:
                similarities[category] = 0.0
        
        # Normalize scores to sum to 1.0
        total_score = sum(similarities.values())
        if total_score > 0:
            for category in similarities:
                similarities[category] /= total_score
        
        return similarities
        
    except Exception as e:
        logger.error(f"Error calculating similarities for '{object_name}': {e}")
        return {"lifeform": 0.25, "land": 0.25, "water": 0.25, "manmade": 0.25}

def _aggregate_scores_enhanced(category_similarities: Dict[str, Dict[str, float]], 
                              object_confidences: Dict[str, float]) -> Dict[str, float]:
    """Aggregate similarity scores across all objects with balanced confidence weighting."""
    if not category_similarities:
        return {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.0}
    
    # Use a more balanced aggregation approach
    category_scores = {"lifeform": 0.0, "land": 0.0, "water": 0.0, "manmade": 0.0}
    category_counts = {"lifeform": 0, "land": 0, "water": 0, "manmade": 0}
    
    # First pass: collect all scores and count contributions
    for object_name, similarities in category_similarities.items():
        confidence = object_confidences.get(object_name, 1.0)
        # Use an even lower minimum weight to reduce bias further
        weight = max(confidence * 0.4, 0.03)  # Further reduced confidence impact
        
        for category, score in similarities.items():
            category_scores[category] += score * weight
            category_counts[category] += 1
    
    # Second pass: normalize and balance
    total_objects = len(category_similarities)
    if total_objects > 0:
        # Calculate average contribution per category
        for category in category_scores:
            if category_counts[category] > 0:
                # Average the scores to reduce bias from high-confidence objects
                category_scores[category] /= category_counts[category]
            else:
                category_scores[category] = 0.0
    
    # Apply slight bias correction to reduce manmade dominance
    if category_scores["manmade"] > 0.35:  # Lowered threshold from 0.4 to 0.35
        # Boost water and land slightly
        if category_scores["water"] > 0:
            category_scores["water"] *= 1.05  # Increased from 1.1 to 1.15
        if category_scores["land"] > 0:
            category_scores["land"] *= 1.15  # Increased from 1.05 to 1.1
    
    # Normalize to sum to 1.0
    total_score = sum(category_scores.values())
    if total_score > 0:
        for category in category_scores:
            category_scores[category] /= total_score
    
    return category_scores

# -----------------------------------------------------------------------------------
# Core analysis routine
# -----------------------------------------------------------------------------------

def analyse_image(inputs: Dict[str, Any]) -> Union[Dict[str, Any], Dict[str, str]]:
    """Perform enhanced semantic categorization of ml_basics output."""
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
        
        # Extract model predictions with better error handling
        model_predictions = ml_basics_output.get("model_predictions", {})
        
        if not model_predictions:
            logger.warning("No model predictions found in ml_basics output")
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
        model_name = "all-mpnet-base-v2" if model else "fallback"
        
        # Calculate similarities for each detected object with confidence tracking
        category_similarities = {}
        object_confidences = {}
        
        # Process model predictions from all models
        for model_name_pred, predictions in model_predictions.items():
            if isinstance(predictions, list):
                for item in predictions:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        object_name = str(item[0])
                        confidence = float(item[1])
                    elif isinstance(item, str):
                        object_name = item
                        confidence = 1.0
                    else:
                        continue
                    
                    # Use highest confidence if object appears in multiple models
                    if object_name in object_confidences:
                        if confidence > object_confidences[object_name]:
                            object_confidences[object_name] = confidence
                    else:
                        object_confidences[object_name] = confidence
                    
                    # Calculate similarity scores for this object
                    similarities = _calculate_similarities_enhanced(model, object_name, confidence)
                    
                    # Store with object name as key (use highest confidence if object appears in multiple models)
                    if object_name in category_similarities:
                        # Object already processed from another model, skip
                        continue
                    else:
                        category_similarities[object_name] = similarities
        
        # Aggregate scores across all objects with confidence weighting
        aggregated_scores = _aggregate_scores_enhanced(category_similarities, object_confidences)
        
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