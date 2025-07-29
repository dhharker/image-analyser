from fastapi import Query, HTTPException, Depends
from enum import Enum
from sqlalchemy.orm import Session
from app.database import get_db, Image
from app.api.router import router

class SortOrder(str, Enum):
    ASC = "asc"
    DESC = "desc"

@router.get("/images")
async def list_images(
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    page_size: int = Query(20, ge=1, le=100, description="Number of items per page"),
    sort: SortOrder = Query(SortOrder.DESC, description="Sort order for images by upload time"),
    db: Session = Depends(get_db)
):
    """
    List images with pagination and sorting.
    """
    total = db.query(Image).count()
    
    # Calculate total pages
    total_pages = (total + page_size - 1) // page_size
    
    # Apply sorting
    if sort == SortOrder.ASC:
        order_by = Image.uploaded_at.asc()
    else:
        order_by = Image.uploaded_at.desc()
    
    images = (
        db.query(Image)
        .order_by(order_by)
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "images": [
            {
                "image_id": img.id,
                "original_filename": img.original_filename,
                "content_type": img.content_type,
                "size_bytes": img.size_bytes,
                "uploaded_at": img.uploaded_at.isoformat(),
            }
            for img in images
        ],
    } 