# Object Caching Implementation for Semantic Categorizer

## Overview

This implementation adds disk-based caching for individual object similarity calculations in the semantic categorizer analysis. Each object gets its own cache file, avoiding the need to recalculate confidences for the same terms repeatedly.

## Implementation Details

### 1. ObjectSimilaritiesCache Class

A new cache class was added to manage individual object similarity results:

- **Location**: `app/analyses/semantic_categorizer/analyser.py`
- **Cache Directory**: `cache/object_similarities/`
- **File Format**: JSON files with object names as filenames
- **Safe Filename Generation**: Special characters are filtered out to create safe filenames

### 2. Cache Integration

The `_calculate_similarities_enhanced` function was modified to:

1. **Check cache first**: Before calculating similarities, check if results exist in cache
2. **Save results**: After calculation, save results to object-specific cache file
3. **Return cached results**: If cache hit, return immediately without recalculation

### 3. Cache Management

#### Cache Clearing
- **Startup**: Cache is automatically cleared on main app startup via `clear_semantic_categorizer_cache()`
- **Manual**: Individual cache clearing functions available:
  - `clear_category_embeddings_cache()` - Clears category embeddings
  - `clear_object_similarities_cache()` - Clears object similarities
  - `clear_semantic_categorizer_cache()` - Clears both caches

#### Cache Structure
```
cache/
├── semantic_categorizer_cache.pkl    # Category embeddings cache
└── object_similarities/              # Object similarities cache
    ├── car.json                      # Individual object cache files
    ├── person.json
    ├── dog.json
    └── ...
```

### 4. Performance Benefits

- **First Run**: Normal calculation time (no cache hit)
- **Subsequent Runs**: Near-instantaneous results for previously processed objects
- **Memory Efficient**: Results stored on disk, not in memory
- **Persistent**: Cache survives application restarts until manually cleared

### 5. Error Handling

- **Graceful Degradation**: If cache operations fail, the system continues with normal calculation
- **Logging**: All cache operations are logged for debugging
- **Safe Filenames**: Special characters in object names are handled safely

### 6. Integration Points

#### Main App Startup
```python
# In app/main.py lifespan function
from app.analyses.semantic_categorizer.analyser import clear_semantic_categorizer_cache
clear_semantic_categorizer_cache()
```

#### Function Flow
```python
def _calculate_similarities_enhanced(model, object_name: str, confidence: float = 1.0):
    # 1. Check direct mappings first
    # 2. Check object cache
    cached_result = _object_cache.load(object_name)
    if cached_result is not None:
        return cached_result
    
    # 3. Calculate similarities (existing logic)
    # 4. Save to cache
    _object_cache.save(object_name, result)
    # 5. Return result
```

## Usage

The caching is transparent to the user - no changes needed to existing code. The system will:

1. Automatically cache results for new objects
2. Return cached results for previously processed objects
3. Clear cache on application startup to avoid stale data

## Benefits

- **Performance**: Eliminates redundant calculations for repeated objects
- **Scalability**: Reduces computational load in high-throughput scenarios
- **Cost Efficiency**: Reduces GPU/CPU usage for repeated operations
- **User Experience**: Faster response times for common objects

## Maintenance

- Cache is automatically cleared on startup to prevent stale data
- Cache files are stored in the existing `cache/` directory
- Individual object cache files are small JSON files
- Cache directory can be safely deleted without affecting functionality 