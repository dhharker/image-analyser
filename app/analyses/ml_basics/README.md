# ML Basics Analyser

A multi-model ML analyser that performs image classification and color analysis using efficient model loading and memory management.

## Features

### Image Classification
- **Rule-based classification** based on image properties
- **Practical categories** that are actually useful:
  - Brightness levels (bright, dark, medium_brightness)
  - Orientation (landscape, portrait, square)
  - Color complexity (colorful, simple, moderate_colors)

### Color Analysis
- **Salient color extraction** using K-means clustering
- **Efficient processing** with image resizing for speed
- **Hex color codes** for easy integration

## Output Schema

```json
{
  "classifications": [
    ["label", confidence_score],
    ["label", confidence_score],
    ...
  ],
  "salient_colors": [
    "#hex_color_1",
    "#hex_color_2",
    ...
  ]
}
```

## Example Output

```json
{
  "classifications": [
    ["medium_brightness", 0.7],
    ["square", 0.7],
    ["colorful", 0.8]
  ],
  "salient_colors": [
    "#7d8a92",
    "#353834", 
    "#dee3ee",
    "#5d6355",
    "#bdb5a7"
  ]
}
```

## Efficiency Features

- **No large string lists** - avoids storing thousands of obscure class names
- **Rule-based classification** - fast and practical
- **Efficient color extraction** - uses K-means with resized images
- **Memory management** - models loaded once and cached

## Future Enhancements

This analyser is designed to be easily extended with more sophisticated ML models:

1. **Add PyTorch models** - Can integrate ResNet, EfficientNet, etc.
2. **Custom model loading** - Efficient model management system already in place
3. **Multiple model support** - Architecture supports multiple models in memory
4. **Practical class mapping** - Focus on useful categories rather than obscure classes

## Usage

The analyser is automatically registered with the analysis registry and can be used through the standard workflow system.

## Dependencies

- numpy
- PIL (Pillow)
- scikit-learn (for K-means clustering)
- colormath (for color space conversions)

## Performance

- **Fast processing** - Rule-based classification is very quick
- **Memory efficient** - No large model loading required
- **Scalable** - Can handle multiple images efficiently 