from fastapi import HTTPException, Depends, Response, APIRouter
from sqlalchemy.orm import Session
from app.database import get_db, Image
from pathlib import Path
from PIL import Image as PILImage
import re
import io
import os

router = APIRouter()

THUMB_SIZE = (500, 500)
THUMB_QUALITY = 50
UPLOAD_DIR = Path("uploads")

@router.get("/{image_id}/thumb.jpg", response_class=Response, responses={200: {"content": {"image/jpeg": {}}}})
async def get_image_thumbnail(
    image_id: str,
    db: Session = Depends(get_db)
):
    """
    Return a 400x400px crop-zoomed JPG thumbnail for the referenced image, caching the result.
    """
    # Validate image_id format
    if not re.match(r'^[a-f0-9]{64}$', image_id):
        raise HTTPException(status_code=422, detail=[{"loc": ["path", "image_id"], "msg": "Invalid image ID format. Must be a 64-character hexadecimal string.", "type": "value_error"}])

    # Check if image exists
    image = db.query(Image).filter(Image.id == image_id).first()
    if not image:
        raise HTTPException(status_code=404, detail=f"Image with ID '{image_id}' not found")

    thumb_path = UPLOAD_DIR / f"{image_id}_thumb.jpg"
    if thumb_path.exists():
        # Return cached thumbnail
        with open(thumb_path, "rb") as f:
            return Response(content=f.read(), media_type="image/jpeg")

    # Load original image
    orig_path = Path(image.file_path)
    if not orig_path.exists():
        raise HTTPException(status_code=404, detail=f"Original image file not found on disk")
    with open(orig_path, "rb") as f:
        pil_img = PILImage.open(f)
        pil_img = pil_img.convert("RGB")

    # Resize so largest dimension is 400px
    width, height = pil_img.size
    if width > height:
        # Landscape image - width is larger
        new_width = 500
        new_height = int(height * (500 / width))
    else:
        # Portrait or square image - height is larger or equal
        new_height = 500
        new_width = int(width * (500 / height))
    
    pil_img = pil_img.resize((new_width, new_height), PILImage.LANCZOS)

    # Save to buffer and disk
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=THUMB_QUALITY)
    thumb_bytes = buf.getvalue()
    with open(thumb_path, "wb") as f:
        f.write(thumb_bytes)

    return Response(content=thumb_bytes, media_type="image/jpeg") 