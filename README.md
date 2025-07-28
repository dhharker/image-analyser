# Image Analysis Service

A web service for analyzing images with support for arbitrary analysis types, queued processing, and dependency management.

## Features

- REST API for image upload and analysis
- Support for arbitrary analysis types with JSON Schema specifications
- Versioned analysis types with different parameter/output schemas
- Caching of analysis results for identical inputs
- Queued task processing for resource optimization
- Dependency management between analysis types
- Machine-readable API specification (OpenAPI)

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the service:
```bash
uvicorn app.main:app --reload
```

3. Run tests:
```bash
pytest
```

## API Documentation

Once running, visit:
- API documentation: http://localhost:8000/docs
- OpenAPI specification: http://localhost:8000/openapi.json 