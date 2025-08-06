# Semantic Categorizer Caching Implementation

## Overview

The semantic categorizer analyser has been enhanced with a caching mechanism to improve performance by avoiding redundant computation of category embeddings.

## Problem

Previously, the semantic categorizer would recalculate category embeddings for every analysis, even though the category descriptions are static and don't change between runs. This resulted in unnecessary computational overhead, especially for the sentence transformer model which is computationally expensive.

## Solution

### Cache Implementation

1. **Persistent Cache Storage**: Category embeddings are cached to disk using pickle format
2. **Cache Location**: `cache/semantic_categorizer_cache.pkl` in the project root
3. **Cache Invalidation**: Cache is automatically cleared on application startup to prevent stale data
4. **Fallback Mechanism**: If cache is unavailable, the system falls back to the original computation

### Key Components

#### Cache Management Functions

- `clear_category_embeddings_cache()`: Clears both memory and disk cache
- `_load_category_embeddings_cache()`: Loads cached embeddings from disk
- `_save_category_embeddings_cache()`: Saves embeddings to disk cache
- `_get_cache_file_path()`: Manages cache file path and directory creation

#### Integration Points

- **Application Startup**: Cache is cleared in `app/main.py` during FastAPI lifespan startup
- **Analysis Execution**: Cache is used during similarity calculations in `_calculate_similarities_enhanced()`

### Performance Benefits

1. **First Run**: Cache is built during the first analysis, similar to original performance
2. **Subsequent Runs**: Significant performance improvement as category embeddings are loaded from cache
3. **Memory Efficiency**: Only object-specific embeddings are computed for each analysis
4. **Disk Space**: Minimal storage overhead (~few MB for category embeddings)

### Cache Lifecycle

1. **Application Startup**: Cache is cleared to ensure fresh embeddings
2. **First Analysis**: Category embeddings are computed and cached
3. **Subsequent Analyses**: Cached embeddings are reused
4. **Application Restart**: Cache is cleared again for fresh start

### Error Handling

- Cache loading failures are handled gracefully with fallback to original computation
- Cache saving failures are logged but don't prevent analysis execution
- Missing cache directory is automatically created

### Configuration

- Cache directory: `cache/` (automatically created)
- Cache file: `semantic_categorizer_cache.pkl`
- Cache is excluded from version control via `.gitignore`

## Usage

The caching is transparent to the user - no changes are needed to use the semantic categorizer. The performance improvements are automatic:

```python
# Normal usage remains the same
from app.analyses.semantic_categorizer.analyser import analyse_image

result = analyse_image({
    "image_path": "path/to/image.jpg",
    "ml_basics": ml_basics_output
})
```

## Monitoring

Cache status can be monitored through application logs:
- "Category embeddings loaded from cache" - Cache hit
- "Category embeddings saved to cache" - Cache miss, building cache
- "Category embeddings cache cleared on startup" - Cache invalidation

## Future Enhancements

1. **Cache Versioning**: Add version checks to invalidate cache when category descriptions change
2. **Cache Compression**: Implement compression for large embedding caches
3. **Cache Statistics**: Add metrics for cache hit/miss rates
4. **Selective Cache**: Allow caching of specific category embeddings only

## Testing

The caching functionality has been tested to ensure:
- Cache creation and loading works correctly
- Cache clearing removes both memory and disk cache
- Fallback to original computation when cache is unavailable
- Integration with application startup lifecycle 