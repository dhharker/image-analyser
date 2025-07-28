from fastapi import APIRouter

router = APIRouter()

@router.get("/")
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