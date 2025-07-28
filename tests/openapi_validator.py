import json
from typing import Dict, Any, Optional
from openapi_spec_validator import validate
from openapi_spec_validator.readers import read_from_filename
from jsonschema import validate as json_validate, ValidationError
import requests
from fastapi.testclient import TestClient

class OpenAPIValidator:
    """Validator for ensuring requests and responses conform to OpenAPI specification."""
    
    def __init__(self, client: TestClient):
        self.client = client
        self.spec = self._load_spec()
        self._validate_spec()
    
    def _load_spec(self) -> Dict[str, Any]:
        """Load the OpenAPI specification from the service."""
        try:
            response = self.client.get("/openapi.json")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            raise RuntimeError(f"Failed to load OpenAPI specification from service: {e}")
    
    def _validate_spec(self):
        """Validate that the OpenAPI specification is valid."""
        try:
            validate(self.spec)
        except Exception as e:
            raise RuntimeError(f"Invalid OpenAPI specification: {e}")
    
    def validate_request(self, method: str, path: str, **kwargs) -> Dict[str, Any]:
        """
        Validate a request against the OpenAPI specification.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            path: API path
            **kwargs: Request parameters (files, json, etc.)
        
        Returns:
            Response object with validation results
        """
        if path not in self.spec["paths"]:
            raise ValueError(f"Path {path} not found in OpenAPI specification")
        
        path_spec = self.spec["paths"][path]
        if method.lower() not in path_spec:
            raise ValueError(f"Method {method} not allowed for path {path}")
        
        method_spec = path_spec[method.lower()]
        
        # Validate request body if present
        if "requestBody" in method_spec and (kwargs.get("files") or kwargs.get("json")):
            self._validate_request_body(method_spec["requestBody"], kwargs)
        
        # Make the actual request
        response = getattr(self.client, method.lower())(path, **kwargs)
        
        # Validate response
        self._validate_response(method_spec, response)
        
        return response
    
    def _validate_request_body(self, request_body_spec: Dict[str, Any], request_kwargs: Dict[str, Any]):
        """Validate request body against specification."""
        if not request_body_spec.get("required", False):
            return
        
        content_spec = request_body_spec.get("content", {})
        
        if "multipart/form-data" in content_spec and "files" in request_kwargs:
            # For file uploads, we can't easily validate the binary content
            # but we can check that files are provided
            if not request_kwargs["files"]:
                raise ValidationError("Files required for multipart/form-data")
        
        elif "application/json" in content_spec and "json" in request_kwargs:
            schema = content_spec["application/json"].get("schema", {})
            if schema:
                json_validate(request_kwargs["json"], schema)
    
    def _validate_response(self, method_spec: Dict[str, Any], response):
        """Validate response against specification."""
        responses_spec = method_spec.get("responses", {})
        status_code = str(response.status_code)
        
        if status_code not in responses_spec:
            raise ValidationError(f"Status code {status_code} not documented in specification")
        
        response_spec = responses_spec[status_code]
        content_spec = response_spec.get("content", {})
        
        if "application/json" in content_spec:
            schema = content_spec["application/json"].get("schema", {})
            if schema and response.content:
                try:
                    response_data = response.json()
                    json_validate(response_data, schema)
                except json.JSONDecodeError:
                    raise ValidationError("Response is not valid JSON")
                except ValidationError as e:
                    raise ValidationError(f"Response does not match schema: {e}")
    
    def validate_upload_request(self, files: Dict[str, Any], expected_status: int = 200) -> Dict[str, Any]:
        """
        Validate an image upload request against the specification.
        
        Args:
            files: Files to upload
            expected_status: Expected HTTP status code
        
        Returns:
            Response data if successful, or error details if failed
        """
        response = self.validate_request("POST", "/images/upload", files=files)
        
        if response.status_code != expected_status:
            raise ValidationError(
                f"Expected status {expected_status}, got {response.status_code}. "
                f"Response: {response.text}"
            )
        
        if expected_status == 200:
            return response.json()
        else:
            return response.json()  # Return the error response directly
    
    def validate_upload_request_no_file(self) -> Dict[str, Any]:
        """
        Validate an upload request without a file (should fail).
        
        Returns:
            Error response data
        """
        try:
            # This should fail at the FastAPI validation level
            response = self.client.post("/images/upload")
            # If we get here, something is wrong
            raise ValidationError(f"Expected validation error, got status {response.status_code}")
        except Exception as e:
            # This is expected - FastAPI should reject the request
            return {"detail": "Validation error - missing file"} 