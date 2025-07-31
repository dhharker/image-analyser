from fastapi import HTTPException, Depends
from sqlalchemy.orm import Session
from app.database import get_db, Image
from fastapi import APIRouter
import re

router = APIRouter()

@router.get("/{image_id}")
async def get_image(
    image_id: str,
    db: Session = Depends(get_db)
):
    """
    Retrieve information about an uploaded image using its SHA256 hash identifier.
    
    Args:
        image_id: SHA256 hash identifier of the image (64 character hex string)
        db: Database session
    
    Returns:
        JSON object containing image information
    
    Raises:
        HTTPException: 404 if image not found, 422 if invalid image_id format
    """
    # Validate image_id format (64 character hex string)
    if not re.match(r'^[a-f0-9]{64}$', image_id):
        raise HTTPException(
            status_code=422,
            detail=[
                {
                    "loc": ["path", "image_id"],
                    "msg": "Invalid image ID format. Must be a 64-character hexadecimal string.",
                    "type": "value_error"
                }
            ]
        )
    
    # Query database for image
    image = db.query(Image).filter(Image.id == image_id).first()
    
    if not image:
        raise HTTPException(
            status_code=404,
            detail=f"Image with ID '{image_id}' not found"
        )
    
    return {
        "image_id": image.id,
        "original_filename": image.original_filename,
        "content_type": image.content_type,
        "size_bytes": image.size_bytes,
        "uploaded_at": image.uploaded_at.isoformat(),
        "file_extension": image.file_extension
    } 