from fastapi import FastAPI
from app.api.images.upload import router as images_router
from app.api.openapi import router as openapi_router, load_openapi_spec
from app.api.root import router as root_router

# Create FastAPI app with external OpenAPI spec
app = FastAPI(
    title="Image Analysis Service",
    description="A service for uploading and analyzing images",
    version="1.0.0",
    openapi_url="/openapi.json"
)

# Override the default OpenAPI schema with our external one
app.openapi = lambda: load_openapi_spec()

# Include routers
app.include_router(root_router)
app.include_router(openapi_router)
app.include_router(images_router, prefix="/images", tags=["images"]) 