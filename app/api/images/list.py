from fastapi import Query, HTTPException, Depends
from enum import Enum
from sqlalchemy.orm import Session
from app.database import get_db, Image, Result
from app.api.router import router

class SortOrder(str, Enum):
    ASC = "asc"
    DESC = "desc"

@router.get("/images")
async def list_images(
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    page_size: int = Query(20, ge=1, le=100, description="Number of items per page"),
    sort: SortOrder = Query(SortOrder.DESC, description="Sort order for images by upload time"),
    include_results: bool = Query(False, description="When true, returns only image IDs and completed analysis results"),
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
    
    if include_results:
        # Return image IDs with completed analysis results
        image_data = []
        for img in images:
            # Get completed or failed results for this image
            results = (
                db.query(Result)
                .filter(Result.image_id == img.id)
                .filter(Result.completed_successfully.in_([True, False]))
                .all()
            )
            
            result_data = []
            for result in results:
                result_item = {
                    "analysis_name": result.analysis_name,
                    "status": "completed" if result.completed_successfully else "failed"
                }
                
                if result.completed_successfully:
                    result_item["result"] = result.document
                else:
                    result_item["error"] = result.error
                
                result_data.append(result_item)
            
            image_data.append({
                "image_id": img.id,
                "results": result_data
            })
    else:
        # Return full image metadata
        image_data = [
            {
                "image_id": img.id,
                "original_filename": img.original_filename,
                "content_type": img.content_type,
                "size_bytes": img.size_bytes,
                "uploaded_at": img.uploaded_at.isoformat(),
            }
            for img in images
        ]
    
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "images": image_data,
    } 