# Analysis Modules

This directory contains analysis modules that are automatically discovered and registered by the system.

## Creating a New Analysis Module

To create a new analysis module:

1. **Create a directory** for your analysis:
   ```
   app/analyses/your-analysis-name/
   ```

2. **Create an analyser.py file** with the following structure:

```python
from PIL import Image
import numpy as np

# Analysis metadata (required)
name = "your-analysis-name"
description = "Description of what this analysis does"
version = "1.0.0"
author = "Your Name"
tags = ["tag1", "tag2", "tag3"]
enabled = True

# Input schema (optional - for complex inputs)
input_schema = {
    "type": "object",
    "properties": {
        "image_path": {
            "type": "string",
            "description": "Path to the image file to analyze"
        }
    },
    "required": ["image_path"]
}

# Output schema (required)
output_schema = {
    "type": "object",
    "properties": {
        "result": {
            "type": "string",
            "description": "Your analysis result"
        }
    },
    "required": ["result"]
}

# Dependencies (list of analysis names this depends on)
dependencies = []  # or ["colors", "brightness"] if it depends on other analyses

def analyse_image(inputs: dict) -> dict:
    """
    Your analysis function.
    
    Args:
        inputs: Dictionary containing all input parameters including:
               - image_path: Path to the image file
               - Any dependency results (e.g., colors, brightness)
        
    Returns:
        dict: Analysis results
    """
    try:
        # Extract required inputs
        image_path = inputs.get("image_path")
        if not image_path:
            raise ValueError("image_path is required")
        
        # Your analysis logic here
        image = Image.open(image_path)
        
        # Process the image...
        result = {
            "result": "your analysis result"
        }
        
        return result
        
    except Exception as e:
        return {"error": str(e)}
```

## Function Interface

All analysis modules must implement a single `analyse_image` function that:

- **Takes a dictionary** containing all inputs (image_path + dependency results)
- **Returns analysis results** or a dict with "error" key if something goes wrong
- **Handles input validation** internally
- **Provides proper error handling**

## Metadata Fields

- **name**: Analysis identifier (must match directory name)
- **description**: Human-readable description
- **version**: Version string
- **author**: Author name
- **tags**: List of tags for categorization
- **enabled**: Whether the analysis is enabled (True/False)
- **input_schema**: JSON schema for input validation
- **output_schema**: JSON schema for output validation
- **dependencies**: List of analysis names this depends on

## Dependencies

If your analysis depends on other analyses, add them to the `dependencies` list:

```python
dependencies = ["colors", "brightness"]
```

The system will ensure that dependent analyses are completed before running your analysis. Dependency results will be available in the `inputs` dictionary.

## Example

See `app/analyses/colors/analyser.py`, `app/analyses/brightness/analyser.py`, and `app/analyses/color_names/analyser.py` for complete examples.

## API Endpoints

Once registered, your analysis will be available via:

- `GET /analyses` - List all registered analyses
- `GET /analyses/{analysis_name}` - Get specific analysis info

## Automatic Registration

Analyses are automatically discovered and registered when the app starts. No manual configuration required! 