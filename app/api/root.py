from app.api.router import router

@router.get("/")
async def root():
    """
    Root endpoint with basic service information.
    """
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