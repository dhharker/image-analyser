# Image Analysis Service

A Python web service for uploading and analyzing images with support for arbitrary analysis types.

## Features

- **Image Upload**: Upload images with SHA256 hash-based identification
- **File Validation**: Magic number detection and PIL verification
- **Database Storage**: SQLite database for image metadata
- **File Storage**: Images stored on disk with hash-based naming
- **OpenAPI Specification**: Machine-readable API specification
- **Comprehensive Testing**: 100% integration test coverage with OpenAPI validation

## API Endpoints

- `POST /images` - Upload images for analysis
- `GET /images/{image_id}` - Get image information by SHA256 hash
- `GET /openapi.json` - Machine-readable API specification
- `GET /` - Service information
- `GET /docs` - Interactive API documentation (Swagger UI)

## Setup

1. **Install dependencies**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run the service**:
   ```bash
   uvicorn app.main:app --reload
   ```

3. **Run tests**:
   ```bash
   pytest tests/ -v
   ```

## API Specification

The service uses an external OpenAPI specification file (`openapi.json`) that defines:
- Request/response schemas
- Error handling
- Content types
- Validation rules

All integration tests validate requests and responses against this specification to ensure API compliance.

## Architecture

- **FastAPI**: Web framework for the REST API
- **SQLAlchemy**: ORM for database operations
- **SQLite**: Database for image metadata
- **PIL/Pillow**: Image processing and validation
- **python-magic**: File type detection
- **OpenAPI**: Machine-readable API specification

## Testing

The test suite includes:
- Unit tests for individual components
- Integration tests with OpenAPI validation
- End-to-end workflow testing
- Database and file system integration

All tests ensure both business logic correctness and API specification compliance. # Test pre-commit hook
