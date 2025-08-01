from fastapi import APIRouter

# Single shared router for all API endpoints
router = APIRouter()

# Include all API modules
from app.api import images, openapi, root, queue, reset, schemas

# Include routers from each module
router.include_router(images.upload.router, prefix="/images", tags=["images"])
router.include_router(images.retrieve.router, prefix="/images", tags=["images"])
router.include_router(images.list.router, prefix="/images", tags=["images"])
router.include_router(images.results.router, prefix="/images", tags=["images"])
router.include_router(images.thumb.router, prefix="/images", tags=["images"])
router.include_router(openapi.router, tags=["openapi"])
router.include_router(root.router, tags=["root"])
router.include_router(queue.router, prefix="/queue", tags=["queue"])
router.include_router(reset.router, prefix="/reset", tags=["reset"])
router.include_router(schemas.router, prefix="/analyses", tags=["schemas"]) 