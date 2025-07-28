from fastapi import FastAPI, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
from fastapi.openapi.utils import get_openapi
from sqlalchemy.orm import Session
import uuid
import os
import hashlib
from pathlib import Path
import magic
from PIL import Image as PILImage
import io
from app.database import get_db, Image

app = FastAPI(
    title="Image Analysis Service",
    description="A web service for analyzing images with support for arbitrary analysis types",
    version="1.0.0"
)

# Ensure upload directory exists
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Supported image formats
SUPPORTED_FORMATS = {
    'image/jpeg': '.jpg',
    'image/png': '.png',
    'image/gif': '.gif',
    'image/bmp': '.bmp',
    'image/tiff': '.tiff',
    'image/webp': '.webp'
}

@app.post("/images/upload", 
    responses={
        200: {
            "description": "Image uploaded successfully",
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "image_id": {"type": "string", "description": "SHA256 hash identifier for the uploaded image"},
                            "original_filename": {"type": "string", "description": "Original filename as uploaded"},
                            "content_type": {"type": "string", "description": "MIME type of the image"},
                            "size_bytes": {"type": "integer", "description": "Size of the uploaded file in bytes"},
                            "uploaded_at": {"type": "string", "format": "date-time", "description": "Upload timestamp"}
                        }
                    }
                }
            }
        },
        400: {
            "description": "Bad request - invalid file type or corrupted image",
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "detail": {"type": "string", "description": "Error message"}
                        }
                    }
                }
            }
        },
        422: {
            "description": "Validation error - missing file"
        }
    }
)
async def upload_image(file: UploadFile, db: Session = Depends(get_db)):
    """
    Upload an image for analysis.
    
    Returns a SHA256 hash identifier for the uploaded image.
    """
    # Validate file type
    if not file.content_type or file.content_type not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Supported types: {list(SUPPORTED_FORMATS.keys())}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate it's actually an image using magic numbers
    mime_type = magic.from_buffer(content, mime=True)
    if mime_type not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"File content does not match declared type. Detected: {mime_type}"
        )
    
    # Check if detected MIME type matches declared content type
    if mime_type != file.content_type:
        raise HTTPException(
            status_code=400,
            detail=f"File content does not match declared type. Declared: {file.content_type}, Detected: {mime_type}"
        )
    
    # Validate image can be opened
    try:
        image = PILImage.open(io.BytesIO(content))
        image.verify()  # Verify the image
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image file: {str(e)}"
        )
    
    # Generate SHA256 hash
    image_hash = hashlib.sha256(content).hexdigest()
    
    # Check if image already exists
    existing_image = db.query(Image).filter(Image.id == image_hash).first()
    if existing_image:
        return {
            "image_id": existing_image.id,
            "original_filename": existing_image.original_filename,
            "content_type": existing_image.content_type,
            "size_bytes": existing_image.size_bytes,
            "uploaded_at": existing_image.uploaded_at.isoformat()
        }
    
    # Save file to disk
    file_extension = SUPPORTED_FORMATS[file.content_type]
    filename = f"{image_hash}{file_extension}"
    file_path = UPLOAD_DIR / filename
    
    with open(file_path, "wb") as f:
        f.write(content)
    
    # Save to database
    db_image = Image(
        id=image_hash,
        original_filename=file.filename,
        file_extension=file_extension,
        content_type=file.content_type,
        size_bytes=len(content),
        file_path=str(file_path)
    )
    
    db.add(db_image)
    db.commit()
    db.refresh(db_image)
    
    return {
        "image_id": db_image.id,
        "original_filename": db_image.original_filename,
        "content_type": db_image.content_type,
        "size_bytes": db_image.size_bytes,
        "uploaded_at": db_image.uploaded_at.isoformat()
    }

@app.get("/openapi.json")
async def get_openapi_spec():
    """
    Get the OpenAPI specification for the API.
    """
    return app.openapi()

@app.get("/")
async def root():
    """
    Root endpoint with basic service information.
    """
    return {
        "service": "Image Analysis Service",
        "version": "1.0.0",
        "endpoints": {
            "upload_image": "/images/upload",
            "openapi_spec": "/openapi.json",
            "docs": "/docs"
        }
    } 