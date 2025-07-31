from fastapi import APIRouter

router = APIRouter()

@router.get("/")
async def get_root():
    """Get service information."""
    return {
        "service": "Image Analysis Service",
        "version": "1.0.0",
        "endpoints": {
            "upload_image": "/images",
            "get_image": "/images/{image_id}",
            "openapi_spec": "/openapi.json",
            "docs": "/docs"
        }
    } 