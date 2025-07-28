from fastapi import APIRouter
import json

router = APIRouter()

def load_openapi_spec():
    """Load OpenAPI specification from external JSON file."""
    try:
        with open("openapi.json", "r") as f:
            spec = json.load(f)
        
        # Validate the specification
        from openapi_spec_validator import validate
        validate(spec)
        
        return spec
    except FileNotFoundError:
        raise RuntimeError("OpenAPI specification file 'openapi.json' not found. This file is required for the service to operate.")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON in OpenAPI specification file: {e}")
    except Exception as e:
        raise RuntimeError(f"Failed to load or validate OpenAPI specification: {e}")

@router.get("/openapi.json")
async def get_openapi_spec():
    """
    Get the OpenAPI specification for the API.
    """
    return load_openapi_spec() 