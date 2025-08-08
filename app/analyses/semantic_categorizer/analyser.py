import json
import os
import pickle
import shutil
import time
from typing import List, Tuple, Union, Dict, Any
import logging

# Set up logger
logger = logging.getLogger(__name__)

# Import numpy for type hints
import numpy as np

# Try to import sentence transformers and torch
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    import torch
    SENTENCE_TRANSFORMERS_AVAILABLE = True
    TORCH_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    TORCH_AVAILABLE = False
    logger.warning("Sentence transformers or torch not available, using fallback methods")

# -----------------------------------------------------------------------------------
# Cache management
# -----------------------------------------------------------------------------------

class CategoryEmbeddingsCache:
    """Manages caching of category embeddings for performance optimization."""
    
    def __init__(self):
        self._embeddings = None
        self._texts = None
        self._file_path = None
    
    def _get_cache_file_path(self):
        """Get the path for the category embeddings cache file."""
        if self._file_path is None:
            # Create cache directory if it doesn't exist
            cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "cache")
            os.makedirs(cache_dir, exist_ok=True)
            self._file_path = os.path.join(cache_dir, "semantic_categorizer_cache.pkl")
        return self._file_path
    
    def clear(self):
        """Clear the category embeddings cache and remove cache file."""
        self._embeddings = None
        self._texts = None
        
        # Remove cache file if it exists
        cache_file = self._get_cache_file_path()
        if os.path.exists(cache_file):
            try:
                os.remove(cache_file)
                logger.info("Category embeddings cache cleared")
            except Exception as e:
                logger.warning(f"Failed to remove cache file: {e}")
    
    def load(self):
        """Load category embeddings from cache file."""
        if self._embeddings is not None:
            return self._embeddings, self._texts
        
        cache_file = self._get_cache_file_path()
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    self._embeddings = cached_data.get('embeddings')
                    self._texts = cached_data.get('texts')
                    logger.info("Category embeddings loaded from cache")
                    return self._embeddings, self._texts
            except Exception as e:
                logger.warning(f"Failed to load cache: {e}")
        
        return None, None
    
    def save(self, embeddings, texts):
        """Save category embeddings to cache file."""
        self._embeddings = embeddings
        self._texts = texts
        
        cache_file = self._get_cache_file_path()
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump({
                    'embeddings': embeddings,
                    'texts': texts
                }, f)
            logger.info("Category embeddings saved to cache")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")

# Global cache instance
_category_cache = CategoryEmbeddingsCache()

class ObjectSimilaritiesCache:
    """Manages caching of individual object similarity results for performance optimization."""
    
    def __init__(self):
        self._cache_dir = None
    
    def _get_cache_dir(self):
        """Get the path for the object similarities cache directory."""
        if self._cache_dir is None:
            # Create cache directory if it doesn't exist
            cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "cache")
            os.makedirs(cache_dir, exist_ok=True)
            self._cache_dir = os.path.join(cache_dir, "object_similarities")
            os.makedirs(self._cache_dir, exist_ok=True)
        return self._cache_dir
    
    def _get_object_cache_file(self, object_name: str) -> str:
        """Get the cache file path for a specific object."""
        # Create a safe filename from the object name
        safe_name = "".join(c for c in object_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_name = safe_name.replace(' ', '_')
        if not safe_name:
            safe_name = "unknown_object"
        
        cache_dir = self._get_cache_dir()
        return os.path.join(cache_dir, f"{safe_name}.json")
    
    def clear(self):
        """Clear all object similarity caches and remove cache directory."""
        cache_dir = self._get_cache_dir()
        if os.path.exists(cache_dir):
            try:
                # Remove all files in the directory first
                for filename in os.listdir(cache_dir):
                    file_path = os.path.join(cache_dir, filename)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                
                # Then remove the directory itself
                os.rmdir(cache_dir)
                logger.info("Object similarities cache cleared")
            except Exception as e:
                logger.warning(f"Failed to remove object similarities cache directory: {e}")
                # Try alternative approach - just remove files
                try:
                    for filename in os.listdir(cache_dir):
                        file_path = os.path.join(cache_dir, filename)
                        if os.path.isfile(file_path):
                            os.remove(file_path)
                    logger.info("Object similarities cache files cleared (directory remains)")
                except Exception as e2:
                    logger.error(f"Failed to clear object similarities cache files: {e2}")
    
    def load(self, object_name: str) -> Dict[str, float]:
        """Load similarity results for a specific object from cache."""
        cache_file = self._get_object_cache_file(object_name)
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r') as f:
                    cached_data = json.load(f)
                    logger.debug(f"Loaded cached similarities for object: {object_name}")
                    return cached_data
            except Exception as e:
                logger.warning(f"Failed to load cache for object '{object_name}': {e}")
        
        return None
    
    def save(self, object_name: str, similarities: Dict[str, float]):
        """Save similarity results for a specific object to cache."""
        try:
            # Ensure cache directory exists
            cache_dir = self._get_cache_dir()
            # Double-check directory exists right before writing
            os.makedirs(cache_dir, exist_ok=True)
            
            cache_file = self._get_object_cache_file(object_name)
            # Ensure parent directory exists for the specific file
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            
            with open(cache_file, 'w') as f:
                json.dump(similarities, f, indent=2)
            logger.debug(f"Saved cached similarities for object: {object_name}")
        except Exception as e:
            logger.warning(f"Failed to save cache for object '{object_name}': {e}")

# Global object cache instance
_object_cache = ObjectSimilaritiesCache()

class BiasCalibrator:
    """Manages bias calibration using baseline measurements to mitigate systematic bias."""
    
    def __init__(self):
        self._baseline_scores = None
        self._baseline_average = None
        self._file_path = None
    
    def _get_cache_file_path(self):
        """Get the path for the bias calibration cache file."""
        if self._file_path is None:
            # Create cache directory if it doesn't exist
            cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "cache")
            os.makedirs(cache_dir, exist_ok=True)
            self._file_path = os.path.join(cache_dir, "bias_calibration_cache.pkl")
        return self._file_path
    
    def clear(self):
        """Clear the bias calibration cache and remove cache file."""
        self._baseline_scores = None
        self._baseline_average = None
        
        # Remove cache file if it exists
        cache_file = self._get_cache_file_path()
        if os.path.exists(cache_file):
            try:
                os.remove(cache_file)
            except Exception as e:
                logger.warning(f"Failed to remove bias calibration cache file: {e}")
    
    def load(self):
        """Load bias calibration data from cache file."""
        if self._baseline_scores is not None:
            return self._baseline_scores, self._baseline_average
        
        cache_file = self._get_cache_file_path()
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    self._baseline_scores = cached_data.get('baseline_scores')
                    self._baseline_average = cached_data.get('baseline_average')
                    return self._baseline_scores, self._baseline_average
            except Exception as e:
                logger.warning(f"Failed to load bias calibration cache: {e}")
        
        return None, None
    
    def save(self, baseline_scores, baseline_average):
        """Save bias calibration data to cache file."""
        self._baseline_scores = baseline_scores
        self._baseline_average = baseline_average
        
        cache_file = self._get_cache_file_path()
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump({
                    'baseline_scores': baseline_scores,
                    'baseline_average': baseline_average
                }, f)
        except Exception as e:
            logger.warning(f"Failed to save bias calibration cache: {e}")
    
    def _calculate_baseline(self, model):
        """Calculate baseline scores using neutral inputs to establish bias characteristics."""
        baseline_inputs = ["00000000", "placeholder", "unknown"]
        baseline_results = []
        
        for baseline_input in baseline_inputs:
            # Use raw similarity calculation without bias calibration to avoid recursion
            similarities = self._calculate_similarities_raw(model, baseline_input, 1.0)
            baseline_results.append(similarities)
        
        # Average across baseline inputs
        baseline_scores = {}
        for category in CATEGORIES:
            scores = [result[category] for result in baseline_results]
            baseline_scores[category] = sum(scores) / len(scores)
        
        # Calculate target average (25% for each category)
        baseline_average = 1.0 / len(CATEGORIES)
        
        return baseline_scores, baseline_average
    
    def _calculate_similarities_raw(self, model, object_name: str, confidence: float = 1.0) -> Dict[str, float]:
        """Calculate raw similarity scores without bias calibration (for baseline calculation)."""
        if model is None:
            logger.critical("Sentence transformer model is not available. Exiting application.")
            import sys
            sys.exit("Fatal error: Sentence transformer model is required but not available.")
        
        # Check direct mappings first
        object_lower = object_name.lower()
        if object_lower in DIRECT_MAPPINGS:
            return DIRECT_MAPPINGS[object_lower].copy()
        
        # Check object cache first (but don't apply bias calibration to cached results)
        cached_result = _object_cache.load(object_name)
        if cached_result is not None:
            logger.debug(f"Using cached similarities for object: {object_name}")
            return cached_result
        
        # Start performance monitoring
        start_time = time.time()
        
        # Load cached embeddings if available
        cached_embeddings, cached_texts = _load_category_embeddings_cache()
        
        if cached_embeddings is not None:
            # Use cached embeddings path
            object_descriptions = _generate_object_descriptions(object_name)
            all_texts = object_descriptions + cached_texts
            
            # Combine all texts for embedding
            embeddings = model.encode(all_texts)
            
            # Calculate similarities between object descriptions and category descriptions
            object_embeddings = embeddings[:len(object_descriptions)]
            category_embeddings = embeddings[len(object_descriptions):]
            
            # Calculate similarities and normalize
            similarities = _calculate_category_similarities(object_embeddings, category_embeddings, cached_texts)
            result = _normalize_similarities(similarities)
            
            # Save result to object cache (without bias calibration)
            _object_cache.save(object_name, result)
            
            # Log performance metrics
            processing_time = time.time() - start_time
            logger.debug(f"Embedding generation took {processing_time:.3f}s for {len(all_texts)} texts")
            
            # Log GPU memory usage if available
            if TORCH_AVAILABLE and torch.cuda.is_available():
                gpu_memory_allocated = torch.cuda.memory_allocated() / 1e6
                gpu_memory_reserved = torch.cuda.memory_reserved() / 1e6
                logger.debug(f"GPU memory: {gpu_memory_allocated:.1f}MB allocated, {gpu_memory_reserved:.1f}MB reserved")
            
            return result
            
        else:
            try:
                # Use non-cached path
                object_descriptions = _generate_object_descriptions(object_name)
                category_texts = _create_category_texts()
                
                # Combine all texts for embedding
                all_texts = object_descriptions + [desc for _, desc in category_texts]
                embeddings = model.encode(all_texts)
                
                # Calculate similarities between object descriptions and category descriptions
                object_embeddings = embeddings[:len(object_descriptions)]
                category_embeddings = embeddings[len(object_descriptions):]
                
                # Save embeddings to cache
                _save_category_embeddings_cache(category_embeddings, category_texts)
                
                # Calculate similarities and normalize
                similarities = _calculate_category_similarities(object_embeddings, category_embeddings, category_texts)
                result = _normalize_similarities(similarities)
                
                # Save result to object cache (without bias calibration)
                _object_cache.save(object_name, result)
                
                # Log performance metrics
                processing_time = time.time() - start_time
                logger.debug(f"Embedding generation took {processing_time:.3f}s for {len(all_texts)} texts")
                
                # Log GPU memory usage if available
                if TORCH_AVAILABLE and torch.cuda.is_available():
                    gpu_memory_allocated = torch.cuda.memory_allocated() / 1e6
                    gpu_memory_reserved = torch.cuda.memory_reserved() / 1e6
                    logger.debug(f"GPU memory: {gpu_memory_allocated:.1f}MB allocated, {gpu_memory_reserved:.1f}MB reserved")
                
                return result
                
            except Exception as e:
                logger.critical(f"Fatal error calculating similarities for '{object_name}': {e}")
                import sys
                sys.exit(f"Fatal error calculating similarities for '{object_name}': {e}")
    
    def get_calibration_data(self, model):
        """Get or calculate bias calibration data."""
        baseline_scores, baseline_average = self.load()
        
        if baseline_scores is None:
            # Calculate and cache baseline data
            baseline_scores, baseline_average = self._calculate_baseline(model)
            self.save(baseline_scores, baseline_average)
        
        return baseline_scores, baseline_average
    
    def calibrate_scores(self, scores: Dict[str, float], model) -> Dict[str, float]:
        """Apply sophisticated bias calibration with category-specific scaling factors."""
        baseline_scores, baseline_average = self.get_calibration_data(model)
        
        if baseline_average == 0:
            return scores  # Avoid division by zero
        
        calibrated_scores = {}
        
        for category, score in scores.items():
            baseline_score = baseline_scores.get(category, baseline_average)
            
            if baseline_score <= 0:
                # Fallback to simple scaling if baseline is invalid
                calibrated_scores[category] = score
                continue
            
            # Calculate category-specific scaling factors
            # For scores below baseline: scale to map baseline to target average
            # For scores above baseline: scale more aggressively to reach 100%
            if score <= baseline_score:
                # Below baseline: scale to normalize baseline to target average
                below_scaling = baseline_average / baseline_score
                calibrated_scores[category] = score * below_scaling
            else:
                # Above baseline: scale to map the remaining range (baseline to 1.0) 
                # to the remaining target range (baseline_average to 1.0)
                remaining_input_range = 1.0 - baseline_score
                remaining_target_range = 1.0 - baseline_average
                
                if remaining_input_range > 0:
                    above_scaling = remaining_target_range / remaining_input_range
                    # Map score from baseline to 1.0 range to target range
                    mapped_score = baseline_average + (score - baseline_score) * above_scaling
                    calibrated_scores[category] = mapped_score
                else:
                    # Fallback if baseline is 1.0
                    calibrated_scores[category] = score
        
        # Ensure all scores are bounded between 0 and 1
        for category in calibrated_scores:
            calibrated_scores[category] = max(0.0, min(1.0, calibrated_scores[category]))
        
        return calibrated_scores

# Global bias calibrator instance
_bias_calibrator = BiasCalibrator()

def clear_category_embeddings_cache():
    """Clear the category embeddings cache and remove cache file."""
    _category_cache.clear()

def clear_object_similarities_cache():
    """Clear the object similarities cache and remove cache directory."""
    _object_cache.clear()
    
    # Ensure the cache directory is properly recreated after clearing
    try:
        cache_dir = _object_cache._get_cache_dir()
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir, exist_ok=True)
            logger.info("Object similarities cache directory recreated")
    except Exception as e:
        logger.error(f"Failed to recreate object similarities cache directory: {e}")

def clear_bias_calibration_cache():
    """Clear the bias calibration cache and remove cache file."""
    _bias_calibrator.clear()

def clear_semantic_categorizer_cache():
    """Clear all semantic categorizer caches."""
    clear_category_embeddings_cache()
    clear_object_similarities_cache()
    clear_bias_calibration_cache()

def verify_cache_clearing_complete():
    """Verify that cache clearing is complete and directories are ready for use."""
    try:
        # Verify object similarities cache directory exists and is writable
        cache_dir = _object_cache._get_cache_dir()
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir, exist_ok=True)
            logger.info("Object similarities cache directory verified and created")
        
        # Test write access
        test_file = os.path.join(cache_dir, ".test_write")
        try:
            with open(test_file, 'w') as f:
                f.write("test")
            os.remove(test_file)
            logger.info("Object similarities cache directory is writable")
        except Exception as e:
            logger.error(f"Object similarities cache directory is not writable: {e}")
            return False
        
        return True
    except Exception as e:
        logger.error(f"Failed to verify cache clearing: {e}")
        return False

def _load_category_embeddings_cache():
    """Load category embeddings from cache file."""
    return _category_cache.load()

def _save_category_embeddings_cache(embeddings, texts):
    """Save category embeddings to cache file."""
    _category_cache.save(embeddings, texts)

# -----------------------------------------------------------------------------------
# Constants and configuration
# -----------------------------------------------------------------------------------

# Category list - defined once to avoid repetition
CATEGORIES = ["lifeform", "land", "water", "manmade"]

# Default similarity scores for fallback cases
DEFAULT_SIMILARITIES = {category: 0.25 for category in CATEGORIES}

# Default aggregated scores for empty results
DEFAULT_AGGREGATED_SCORES = {category: 0.0 for category in CATEGORIES}

def _filter_capitalized_words(object_name: str) -> str:
    """Remove words with too many capitalized or non-letter characters."""
    import math
    
    def should_remove_word(word: str) -> bool:
        """Check if a word should be removed based on character analysis."""
        if not word:
            return False
        
        # Count characters that are either capitalized or non-letter
        special_chars = sum(1 for char in word if char.isupper() or not char.isalpha())
        
        # Calculate threshold: floor(length / 2) + 1
        # This makes it more aggressive at removing words
        threshold = math.floor(len(word) / 2) + 1
        
        # Remove if more than 0 but <= threshold characters are special
        return 0 < special_chars <= threshold
    
    words = object_name.split()
    filtered_words = [word for word in words if not should_remove_word(word)]
    
    # If no words remain, return the original
    if not filtered_words:
        return object_name
    
    return ' '.join(filtered_words)

def _generate_object_descriptions(object_name: str) -> List[str]:
    """Generate enhanced text descriptions for an object."""
    # Filter out capitalized words to prevent skewing
    filtered_name = _filter_capitalized_words(object_name)
    
    return [
        filtered_name,
        f"a {filtered_name}",
        f"the {filtered_name}",
        f"this {filtered_name}",
        f"an {filtered_name}" if filtered_name[0].lower() in 'aeiou' else f"a {filtered_name}"
    ]

def _create_category_texts() -> List[Tuple[str, str]]:
    """Create category descriptions with multiple variations."""
    category_texts = []
    for category, descriptions in CATEGORY_DESCRIPTIONS.items():
        for desc in descriptions:
            category_texts.append((category, desc))
    return category_texts

def _calculate_category_similarities(object_embeddings: np.ndarray, 
                                   category_embeddings: np.ndarray,
                                   category_texts: List[Tuple[str, str]]) -> Dict[str, float]:
    """Calculate similarity scores for all categories."""
    similarities = {}
    
    for category in CATEGORIES:
        category_scores = []
        for obj_emb in object_embeddings:
            # Find all category descriptions for this category
            category_indices = [i for i, (cat, _) in enumerate(category_texts) if cat == category]
            if category_indices:
                cat_embs = category_embeddings[category_indices]
                # Calculate cosine similarity
                sim_scores = cosine_similarity(obj_emb.reshape(1, -1), cat_embs)[0]
                category_scores.extend(sim_scores.tolist())
        
        # Take the root-mean-squared similarity for this category
        # similarities[category] = max(category_scores) if category_scores else 0.0
        if category_scores:
            # Calculate RMS: sqrt(sum(scores^2) / count)
            # squared_scores = [score ** 2 for score in category_scores]
            # mean_squared = sum(squared_scores) / len(category_scores)
            # similarities[category] = mean_squared ** 0.5
            similarities[category] = max(category_scores)
        else:
            similarities[category] = 0.0
    
    return similarities

def _normalize_similarities(similarities: Dict[str, float]) -> Dict[str, float]:
    """Normalize similarity scores to sum to 1.0."""
    total_score = sum(similarities.values())
    if total_score > 0:
        return {category: score / total_score for category, score in similarities.items()}
    return similarities

def _get_gpu_memory_info():
    """Get GPU memory information if available."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e6
        reserved = torch.cuda.memory_reserved() / 1e6
        total = torch.cuda.get_device_properties(0).total_memory / 1e6
        return {
            'allocated_mb': allocated,
            'reserved_mb': reserved,
            'total_mb': total,
            'utilization_percent': (allocated / total) * 100 if total > 0 else 0
        }
    return None

def _clear_gpu_cache():
    """Clear GPU cache to free memory."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.debug("GPU cache cleared")

def _check_gpu_status():
    """Check and log GPU status."""
    if not TORCH_AVAILABLE:
        logger.info("PyTorch not available")
        return False
    
    if not torch.cuda.is_available():
        logger.info("CUDA not available")
        return False
    
    device_count = torch.cuda.device_count()
    current_device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(current_device)
    total_memory = torch.cuda.get_device_properties(current_device).total_memory / 1e9
    
    logger.info(f"GPU available: {device_name}")
    logger.info(f"GPU memory: {total_memory:.1f} GB")
    logger.info(f"CUDA version: {torch.version.cuda}")
    
    return True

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

# Focused category descriptions with minimal overlap for better semantic distinction
# CATEGORY_DESCRIPTIONS = {
#     "lifeform": [
#         "animals, humans, mammals, birds, fish, insects, reptiles, amphibians, plants, trees, flowers, mammals",
#         "living organisms, people, creatures, flora, fauna, living beings",
#         "biological life, living things, wildlife, livestock, living creatures"
#     ],
#     "land": [
#         "mountains, hills, forests, deserts, plains, terrain, geological formations, landforms",
#         "landscapes, natural land, countryside, rural areas, earth, soil",
#         "terrestrial environments, natural landscapes, ground, geological features"
#     ],
#     "water": [
#         "lakes, rivers, oceans, seas, streams, ponds, water bodies, aquatic environments, coral reefs",
#         "water features, marine environments, water surfaces, liquid water",
#         "bodies of water, water areas, marine areas, aquatic features, scuba divers"
#     ],
#     "manmade": [
#         "buildings, houses, roofs, vehicles, technology, artificial objects, manufactured items, architecture, roads, bridges, towers, beacons, breakwaters",
#         "man-made structures, construction, human-made objects, industrial structures, urban development",
#         "artificial structures, infrastructure, human-made items, manufactured objects"
#     ]
# }


CATEGORY_DESCRIPTIONS = {
    "lifeform": [
        "monarch", "animal", "human", "bird", "fish", "mammal", "reptile", "insect", "pet", "wildlife", "creature",
        "person", "people", "man", "woman", "child", "baby", "boy", "girl", "adult", "teenager", "elderly",
        "dog", "cat", "horse", "cow", "sheep", "pig", "goat", "donkey", "mule", "llama", "alpaca",
        "chicken", "duck", "goose", "turkey", "pheasant", "quail", "partridge", "grouse", "ptarmigan",
        "eagle", "hawk", "ram", "ewe", "sheep", "owl", "falcon", "osprey", "vulture", "condor", "albatross", "pelican",
        "sparrow", "robin", "cardinal", "bluejay", "finch", "warbler", "thrush", "wren", "titmouse",
        "shark", "whale", "dolphin", "porpoise", "orca", "tuna", "salmon", "trout", "bass", "perch",
        "crab", "lobster", "shrimp", "crayfish", "barnacle", "mussel", "clam", "oyster", "scallop",
        "elephant", "lion", "tiger", "leopard", "cheetah", "jaguar", "panther", "lynx", "bobcat",
        "bear", "wolf", "fox", "coyote", "jackal", "hyena", "wild dog", "dingo", "raccoon dog",
        "deer", "moose", "elk", "caribou", "antelope", "gazelle", "impala", "wildebeest", "buffalo",
        "snake", "lizard", "turtle", "tortoise", "crocodile", "alligator", "caiman", "gharial",
        "frog", "toad", "salamander", "newt", "caecilian", "tadpole", "polliwog",
        "bee", "wasp", "hornet", "yellowjacket", "ant", "termite", "butterfly", "moth", "dragonfly",
        "spider", "scorpion", "centipede", "millipede", "beetle", "ladybug", "firefly", "cricket",
        "monkey", "gorilla", "chimpanzee", "bonobo", "orangutan", "gibbon", "lemur", "tarsier",
        "giraffe", "zebra", "rhinoceros", "hippopotamus", "okapi", "tapir", "anteater", "sloth",
        "penguin", "seal", "sea lion", "walrus", "otter", "beaver", "muskrat", "nutria",
        "skunk", "opossum", "raccoon", "badger", "weasel", "ferret", "marten", "fisher",
        "rabbit", "hare", "squirrel", "chipmunk", "groundhog", "marmot", "prairie dog",
        "mouse", "rat", "hamster", "gerbil", "guinea pig", "chinchilla", "hedgehog", "porcupine",
        "parrot", "macaw", "cockatoo", "finch", "canary", "budgie", "lovebird", "cockatiel",
        "goldfish", "betta", "guppy", "tetra", "angelfish", "discus", "koi", "carp", "bass",
        "hamster", "gerbil", "chinchilla", "hedgehog", "sugar glider", "ferret", "rabbit",
        "plant", "tree", "flower", "grass", "bush", "shrub", "vine", "cactus", "succulent",
        "fungus", "mushroom", "mold", "lichen", "algae", "moss", "fern", "palm", "bamboo",
        "bacteria", "virus", "microorganism", "cell", "organism", "living thing", "being"
    ],
    "land": [
        "mountain", "forest", "desert", "hill", "cliff", "terrain", "landscape", "ground", "soil", "rock",
        "peak", "summit", "ridge", "valley", "canyon", "gorge", "plateau", "mesa", "butte", "volcano",
        "woodland", "grove", "thicket", "jungle", "rainforest", "savanna", "grassland", "prairie", "meadow",
        "sand dune", "oasis", "cactus", "palm tree", "pine tree", "oak tree", "maple tree", "birch tree",
        "boulder", "stone", "pebble", "gravel", "sand", "dirt", "mud", "clay", "limestone", "granite",
        "field", "farmland", "orchard", "vineyard", "garden", "park", "lawn", "grass", "weeds", "flowers",
        "path", "trail", "road", "street", "highway", "bridge", "tunnel", "overpass", "intersection",
        "building", "house", "barn", "shed", "garage", "fence", "wall", "gate", "door", "window",
        "city", "town", "village", "neighborhood", "downtown", "suburb", "industrial area", "parking lot",
        "playground", "sports field", "tennis court", "basketball court", "swimming pool", "golf course",
        "cemetery", "graveyard", "memorial", "statue", "monument", "fountain", "bench", "lamp post",
        "alp", "mount", "range", "chain", "spur", "shoulder", "saddle", "col", "pass", "gap",
        "escarpment", "bluff", "outcrop", "promontory", "headland", "cape", "peninsula", "isthmus",
        "basin", "depression", "hollow", "pit", "crater", "caldera", "geyser", "hot spring",
        "cave", "cavern", "grotto", "stalactite", "stalagmite", "underground", "subterranean",
        "mineral", "ore", "gem", "crystal", "quartz", "marble", "slate", "shale", "sandstone",
        "fossil", "petrified", "sediment", "deposit", "strata", "layer", "bedrock", "subsoil",
        "topsoil", "humus", "compost", "mulch", "peat", "silt", "loam", "chalk", "gypsum",
        "tundra", "steppe", "pampas", "veldt", "heath", "moor", "bog", "fen", "swamp", "marsh",
        "wetland", "mangrove", "reed", "rush", "sedge", "cattail", "bulrush", "water lily",
        "crop", "grain", "wheat", "corn", "rice", "barley", "oats", "rye", "sorghum", "millet", "rapeseed",
        "vegetable", "fruit", "herb", "spice", "seasoning", "condiment", "sauce", "dressing",
        "meadow", "pasture", "ranch", "farm", "plantation", "greenhouse", "nursery", "arboretum",
        "botanical garden", "conservatory", "terrarium", "aquarium", "vivarium", "habitat",
        "ecosystem", "biome", "environment", "climate", "weather", "atmosphere", "air", "wind",
        "sunlight", "shade", "shadow", "reflection", "mirror", "glass", "transparent", "opaque",
        "solid", "liquid", "gas", "vapor", "steam", "smoke", "dust", "particle", "molecule",
        "atom", "element", "compound", "mixture", "solution", "suspension", "colloid", "emulsion"
    ],
    "water": [
        "lake", "river", "ocean", "sea", "stream", "pond", "water", "wave", "aquatic", "wetland",
        "bay", "gulf", "harbor", "port", "marina", "dock", "pier", "wharf", "beach", "shore",
        "coast", "coastline", "shoreline", "tide", "current", "surf", "breaker", "ripple", "splash",
        "waterfall", "cascade", "rapids", "whitewater", "eddy", "whirlpool", "spring", "well",
        "swamp", "marsh", "bog", "fen", "mangrove", "estuary", "delta", "floodplain", "reservoir",
        "lagoon", "inlet", "cove", "fjord", "strait", "channel", "passage", "narrows", "sound",
        "reef", "atoll", "island", "isle", "peninsula", "cape", "headland", "promontory", "spit",
        "sandbar", "shoal", "bank", "shallows", "abyss", "trench", "canyon", "valley",
        "basin", "depression", "hollow", "pit", "crater", "caldera", "geyser", "hot spring",
        "creek", "brook", "rill", "rivulet", "tributary", "branch", "fork", "confluence", "mouth",
        "source", "headwater", "seep", "artesian", "geothermal", "thermal", "mineral",
        "bubble", "foam", "spray", "mist", "vapor", "steam", "condensation", "evaporation",
        "precipitation", "rainfall", "snowfall", "hail", "sleet", "freezing rain", "drizzle",
        "downpour", "deluge", "torrent", "flash flood", "overflow", "inundation",
        "liquid", "fluid", "aqueous", "hydrous", "moist", "wet", "damp", "humid", "saturated",
        "transparent", "turbid", "murky", "cloudy", "opaque", "colored", "tinted",
        "reflection", "mirror", "surface", "interface", "boundary", "edge", "rim", "brink",
        "flow", "drift", "surge", "swell",
        "drop", "bead", "globule", "particle", "molecule", "atom", "ion", "solute", "solvent",
        "oceanic", "marine", "pelagic", "benthic", "abyssal", "hadal", "neritic", "littoral",
        "intertidal", "subtidal", "supratidal", "estuarine", "lacustrine", "fluvial", "lotic",
        "lentic", "ephemeral", "perennial", "intermittent", "seasonal", "temporary", "permanent",
        "natural", "meandering", "braided", "anastomosing",
        "oxbow", "cutoff", "meander", "point bar", "natural levee", "backswamp",
        "crevasse splay", "avulsion", "aggradation", "degradation", "erosion", "deposition",
        "sediment", "silt", "clay", "sand", "gravel", "cobble", "boulder", "pebble", "shingle",
        "mud", "ooze", "sludge", "slurry", "suspension", "turbidity",
        "saline", "briny", "salty", "fresh", "sweet", "potable", "drinkable", "safe",
        "contaminated", "polluted", "toxic", "hazardous", "dangerous", "unsafe", "untreated",
        "raw", "warm", "hot", "cold", "cool", "tepid", "lukewarm", "scalding", "freezing", "frozen",
        "thawed", "melted", "solidified", "crystallized", "vaporized", "condensed", "sublimated",
        "deposited", "precipitated", "dissolved", "suspended", "emulsified", "mixed", "blended",
        "separated", "layered", "stratified", "homogeneous", "heterogeneous", "uniform", "variable",
        "constant", "changing", "fluctuating", "stable", "unstable", "turbulent", "laminar",
        "smooth", "rough", "calm", "choppy", "wavy", "rippled", "glassy", "mirror-like",
        "reflective", "shiny", "dull", "matte", "glossy", "satin", "pearl", "iridescent",

    ],
    "manmade": [
        "building", "house", "tower", "bridge", "road", "car", "machine", "structure", "vehicle", "architecture",
        "skyscraper", "office building", "apartment", "condo", "mansion", "cottage", "cabin", "hut", "shack",
        "church", "temple", "mosque", "synagogue", "cathedral", "chapel", "monastery", "convent",
        "school", "university", "college", "library", "museum", "theater", "cinema", "stadium", "arena",
        "hospital", "clinic", "pharmacy", "doctor office", "dentist", "veterinary", "emergency room",
        "restaurant", "cafe", "bar", "pub", "hotel", "motel", "inn", "resort", "spa", "gym",
        "store", "shop", "market", "mall", "supermarket", "gas station", "bank", "post office",
        "factory", "warehouse", "plant", "refinery", "power plant", "windmill", "solar panel", "antenna",
        "car", "truck", "bus", "train", "airplane", "helicopter", "boat", "ship", "yacht", "motorcycle",
        "bicycle", "scooter", "skateboard", "rollerblade", "wheelchair", "stroller", "cart", "trolley",
        "furniture", "chair", "table", "bed", "sofa", "desk", "cabinet", "shelf", "mirror", "lamp",
        "appliance", "refrigerator", "stove", "microwave", "dishwasher", "washing machine", "dryer",
        "computer", "laptop", "phone", "tablet", "television", "radio", "speaker", "headphone",
        "tool", "hammer", "saw", "drill", "wrench", "screwdriver", "pliers", "scissors", "knife",
        "clothing", "shirt", "pants", "dress", "shoes", "hat", "jacket", "coat", "scarf", "gloves",
        "book", "magazine", "newspaper", "document", "paper", "pen", "pencil", "notebook", "folder",
        "clock", "watch", "calendar", "alarm", "timer", "stopwatch", "hourglass", "sundial",
        "toy", "doll", "ball", "puzzle", "game", "card", "dice", "chess", "checkers", "monopoly",
        "instrument", "guitar", "piano", "violin", "drum", "flute", "trumpet", "saxophone", "accordion",
        "weapon", "gun", "knife", "sword", "bow", "arrow", "shield", "helmet", "armor", "bullet",
        "skyscraper", "high-rise", "tower", "block", "complex", "development", "estate", "subdivision",
        "palace", "castle", "fortress", "citadel", "bunker", "shelter", "refuge", "sanctuary",
        "auditorium", "amphitheater", "coliseum", "circus", "tent", "pavilion", "gazebo", "pergola",
        "lighthouse", "beacon", "signal", "flag", "banner", "sign", "billboard", "advertisement",
        "sculpture", "statue", "monument", "memorial", "obelisk", "pillar", "column", "arch",
        "fence", "wall", "barrier", "gate", "door", "window", "skylight", "vent", "chimney",
        "roof", "ceiling", "floor", "foundation", "basement", "attic", "garage", "shed",
        "kitchen", "bathroom", "bedroom", "living room", "dining room", "study", "office", "workshop",
        "fireplace", "hearth", "stove", "oven", "grill", "barbecue", "smoker", "deep fryer",
        "sink", "faucet", "drain", "pipe", "valve", "pump", "filter", "heater", "air conditioner",
        "light", "lamp", "bulb", "fixture", "chandelier", "sconce", "torch", "candle", "lantern",
        "camera", "lens", "tripod", "flash", "filter", "film", "digital", "video", "recorder",
        "microphone", "speaker", "amplifier", "mixer", "equalizer", "headphones", "earbuds",
        "keyboard", "mouse", "monitor", "printer", "scanner", "router", "modem", "server",
        "battery", "charger", "adapter", "cable", "wire", "connector", "plug", "socket", "outlet",
        "engine", "motor", "generator", "turbine", "pump", "compressor", "fan", "blower", "ventilator",
        "gear", "sprocket", "chain", "belt", "pulley", "lever", "fulcrum", "spring", "shock absorber",
        "wheel", "tire", "axle", "suspension", "brake", "clutch", "transmission", "differential",
        "propeller", "rudder", "keel", "hull", "deck", "cabin", "cockpit", "bridge", "helm",
        "wings", "fuselage", "landing gear", "tail", "rudder", "elevator", "aileron", "flap",
        "track", "rail", "tie", "switch", "signal", "station", "platform", "tunnel", "viaduct",
        "pavement", "asphalt", "concrete", "gravel", "cobblestone", "brick", "stone", "tile",
        "metal", "steel", "iron", "aluminum", "copper", "brass", "bronze", "zinc", "lead",
        "plastic", "rubber", "fiberglass", "ceramic", "glass", "wood", "fabric", "leather",
        "paint", "varnish", "stain", "sealant", "adhesive", "glue", "tape", "fastener", "screw"
    ]
}

# Direct mapping for common objects to improve accuracy
DIRECT_MAPPINGS = {
    # Lifeform objects
    "person": {"lifeform": 0.9, "land": 0.0, "water": 0.0, "manmade": 0.0},
    "animal": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.0},
    "monarch": {"lifeform": 0.9, "land": 0.1, "water": 0.0, "manmade": 0.1},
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
    "volcano": {"lifeform": 0.0, "land": 0.9, "water": 0.6, "manmade": 0.0},
    "alp": {"lifeform": 0.0, "land": 0.9, "water": 0.0, "manmade": 0.1},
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
    "theater curtain": {"lifeform": 0.2, "land": 0.0, "water": 0.1, "manmade": 0.9},
    "steam locomotive": {"lifeform": 0.1, "land": 0.1, "water": 0.1, "manmade": 0.97},
    "megalith": {"lifeform": 0.1, "land": 0.7, "water": 0.1, "manmade": 0.85},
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
    """Get or initialize the sentence transformer model with GPU support."""
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        return None
    
    # Check GPU status
    gpu_available = _check_gpu_status()
    
    # Determine device
    if gpu_available:
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    try:
        # Use a more powerful model for better semantic understanding
        model = SentenceTransformer('all-mpnet-base-v2')
        model = model.to(device)
        logger.info(f"Model loaded on device: {device}")
        return model
    except Exception as e:
        logger.error(f"Error loading sentence transformer model: {e}")
        # Fallback to the lighter model
        try:
            model = SentenceTransformer('all-MiniLM-L6-v2')
            model = model.to(device)
            logger.info(f"Fallback model loaded on device: {device}")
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
        result = DIRECT_MAPPINGS[object_lower].copy()
        # Apply bias calibration to direct mappings
        return _bias_calibrator.calibrate_scores(result, model)
    
    # Check object cache first
    cached_result = _object_cache.load(object_name)
    if cached_result is not None:
        logger.debug(f"Using cached similarities for object: {object_name}")
        # Apply bias calibration to cached results
        return _bias_calibrator.calibrate_scores(cached_result, model)
    
    # Start performance monitoring
    start_time = time.time()
    
    # Load cached embeddings if available
    cached_embeddings, cached_texts = _load_category_embeddings_cache()
    
    if cached_embeddings is not None:
        # Use cached embeddings path - generate object embeddings separately
        object_descriptions = _generate_object_descriptions(object_name)
        
        # Generate object embeddings only
        object_embeddings = model.encode(object_descriptions)
        
        # Use cached category embeddings
        category_embeddings = cached_embeddings
        
        # Calculate similarities and normalize
        similarities = _calculate_category_similarities(object_embeddings, category_embeddings, cached_texts)
        result = _normalize_similarities(similarities)
        
        # Apply bias calibration
        calibrated_result = _bias_calibrator.calibrate_scores(result, model)
        
        # Save calibrated result to object cache
        _object_cache.save(object_name, calibrated_result)
        
        # Log performance metrics
        processing_time = time.time() - start_time
        logger.debug(f"Object embedding generation took {processing_time:.3f}s for {len(object_descriptions)} texts")
        
        # Log GPU memory usage if available
        if TORCH_AVAILABLE and torch.cuda.is_available():
            gpu_memory_allocated = torch.cuda.memory_allocated() / 1e6
            gpu_memory_reserved = torch.cuda.memory_reserved() / 1e6
            logger.debug(f"GPU memory: {gpu_memory_allocated:.1f}MB allocated, {gpu_memory_reserved:.1f}MB reserved")
        
        return calibrated_result
        
    else:
        try:
            # Use non-cached path - generate embeddings separately
            object_descriptions = _generate_object_descriptions(object_name)
            category_texts = _create_category_texts()
            
            # Generate object embeddings only
            object_embeddings = model.encode(object_descriptions)
            
            # Generate category embeddings separately
            category_descriptions = [desc for _, desc in category_texts]
            category_embeddings = model.encode(category_descriptions)
            
            # Save category embeddings to cache
            _save_category_embeddings_cache(category_embeddings, category_texts)
            
            # Calculate similarities and normalize
            similarities = _calculate_category_similarities(object_embeddings, category_embeddings, category_texts)
            result = _normalize_similarities(similarities)
            
            # Apply bias calibration
            calibrated_result = _bias_calibrator.calibrate_scores(result, model)
            
            # Save calibrated result to object cache
            _object_cache.save(object_name, calibrated_result)
            
            # Log performance metrics
            processing_time = time.time() - start_time
            logger.debug(f"Separate embedding generation took {processing_time:.3f}s for {len(object_descriptions)} object + {len(category_descriptions)} category texts")
            
            # Log GPU memory usage if available
            if TORCH_AVAILABLE and torch.cuda.is_available():
                gpu_memory_allocated = torch.cuda.memory_allocated() / 1e6
                gpu_memory_reserved = torch.cuda.memory_reserved() / 1e6
                logger.debug(f"GPU memory: {gpu_memory_allocated:.1f}MB allocated, {gpu_memory_reserved:.1f}MB reserved")
            
            return calibrated_result
            
        except Exception as e:
            logger.critical(f"Fatal error calculating similarities for '{object_name}': {e}")
            import sys
            sys.exit(f"Fatal error: Unable to calculate similarities for '{object_name}': {e}")

def _aggregate_scores_enhanced(category_similarities: Dict[str, Dict[str, float]], 
                              object_confidences: Dict[str, float]) -> Dict[str, float]:
    """Aggregate similarity scores across all objects with balanced confidence weighting."""
    if not category_similarities:
        return DEFAULT_AGGREGATED_SCORES.copy()
    
    # Use a more balanced aggregation approach
    category_scores = {category: 0.0 for category in CATEGORIES}
    category_counts = {category: 0 for category in CATEGORIES}
    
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
        for category in CATEGORIES:
            if category_counts[category] > 0:
                # Average the scores to reduce bias from high-confidence objects
                category_scores[category] /= category_counts[category]
            else:
                category_scores[category] = 0.0
    
    # Normalize to sum to 1.0
    return _normalize_similarities(category_scores)

# -----------------------------------------------------------------------------------
# Core analysis routine
# -----------------------------------------------------------------------------------

def _create_default_result(model_name: str = "fallback", available: bool = None) -> Dict[str, Any]:
    """Create a default result structure."""
    if available is None:
        available = SENTENCE_TRANSFORMERS_AVAILABLE
    
    # Get GPU information
    gpu_info = _get_gpu_memory_info()
    
    model_info = {
        "model_name": model_name,
        "available": available,
        "device": "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"
    }
    
    if gpu_info:
        model_info["gpu_memory"] = gpu_info
    
    return {
        "category_similarities": {},
        "aggregated_scores": DEFAULT_AGGREGATED_SCORES.copy(),
        "model_info": model_info
    }

def _extract_object_data(item) -> Tuple[str, float]:
    """Extract object name and confidence from prediction item."""
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return str(item[0]), float(item[1])
    elif isinstance(item, str):
        return item, 1.0
    else:
        return None, 0.0

def _process_model_predictions(model_predictions: Dict[str, Any], model) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """Process model predictions and calculate similarities."""
    category_similarities = {}
    object_confidences = {}
    
    for model_name_pred, predictions in model_predictions.items():
        if isinstance(predictions, list):
            for item in predictions:
                object_name, confidence = _extract_object_data(item)
                if object_name is None:
                    continue
                
                # Use highest confidence if object appears in multiple models
                if object_name in object_confidences:
                    if confidence > object_confidences[object_name]:
                        object_confidences[object_name] = confidence
                else:
                    object_confidences[object_name] = confidence
                
                if object_confidences[object_name] < 0.01:
                    continue

                # Calculate similarity scores for this object
                similarities = _calculate_similarities_enhanced(model, object_name, confidence)
                
                # Store with object name as key (use highest confidence if object appears in multiple models)
                if object_name not in category_similarities:
                    category_similarities[object_name] = similarities
    
    return category_similarities, object_confidences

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
            return _create_default_result()
        
        # Get model
        model = _get_model()
        model_name = "all-mpnet-base-v2" if model else "fallback"
        
        # Process model predictions and calculate similarities
        category_similarities, object_confidences = _process_model_predictions(model_predictions, model)
        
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
        error_result = _create_default_result("error", False)
        error_result["error"] = str(e)
        return error_result 