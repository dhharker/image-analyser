from fastapi import FastAPI
from app.api.router import router
from app.api.openapi import load_openapi_spec

# Import all endpoint modules to register their routes
import app.api.root
import app.api.openapi
import app.api.images.upload
import app.api.images.retrieve

# Create FastAPI app with external OpenAPI spec
app = FastAPI(
    title="Image Analysis Service",
    description="A service for uploading and analyzing images",
    version="1.0.0",
    openapi_url="/openapi.json"
)

# Override the default OpenAPI schema with our external one
app.openapi = lambda: load_openapi_spec()

# Include the single shared router
app.include_router(router) 