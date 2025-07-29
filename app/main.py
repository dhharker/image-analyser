from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import app.api.images.upload
import app.api.images.retrieve
import app.api.openapi
import app.api.root
from app.workflow.manager import WorkflowManager
import logging
import threading
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Create FastAPI app
app = FastAPI(
    title="Image Analysis Service",
    description="A service for analyzing images with various analysis types",
    version="1.0.0",
    openapi_url=None  # Disable auto-generated OpenAPI
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
from app.api.router import router
app.include_router(router)

# Global workflow manager
workflow_manager: WorkflowManager = None
workflow_thread: threading.Thread = None

@app.on_event("startup")
async def startup_event():
    """Startup event - initialize workflow engine and auto-populate database if enabled."""
    global workflow_manager, workflow_thread
    
    logging.info("Starting Image Analysis Service...")
    
    # Auto-populate database if enabled
    try:
        from app.database_populator import auto_populate_if_enabled
        auto_populate_if_enabled()
    except Exception as e:
        logging.error(f"Failed to auto-populate database: {e}")
    
    # Register all analysis modules
    try:
        from app.analysis_registry import register_analyses
        registration_results = register_analyses()
        logging.info(f"Analysis registration results: {registration_results}")
    except Exception as e:
        logging.error(f"Failed to register analyses: {e}")
    
    # Initialize workflow manager
    workflow_manager = WorkflowManager()
    
    # Start workflow engine in a separate thread
    def start_workflow():
        try:
            workflow_manager.start()
        except Exception as e:
            logging.error(f"Failed to start workflow engine: {e}")
    
    workflow_thread = threading.Thread(target=start_workflow, daemon=True)
    workflow_thread.start()
    
    # Wait a bit for workflow to initialize
    time.sleep(2)
    
    logging.info("Image Analysis Service started successfully")

@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event - stop workflow engine."""
    global workflow_manager
    
    logging.info("Stopping Image Analysis Service...")
    
    if workflow_manager:
        workflow_manager.stop()
    
    logging.info("Image Analysis Service stopped")

# Add workflow status endpoint
@app.get("/workflow/status")
async def get_workflow_status():
    """Get workflow engine status."""
    if workflow_manager:
        return workflow_manager.get_status()
    else:
        return {"error": "Workflow manager not initialized"}

@app.get("/workflow/analysis/{image_id}")
async def get_analysis_status(image_id: str):
    """Get analysis status for a specific image."""
    if workflow_manager:
        return workflow_manager.get_analysis_status(image_id)
    else:
        return {"error": "Workflow manager not initialized"}

@app.get("/analyses")
async def get_registered_analyses():
    """Get all registered analyses."""
    try:
        from app.analysis_registry import analysis_registry
        return {
            "analyses": analysis_registry.get_registered_analyses(),
            "count": len(analysis_registry.get_registered_analyses())
        }
    except Exception as e:
        return {"error": f"Failed to get registered analyses: {str(e)}"}

@app.get("/analyses/{analysis_name}")
async def get_analysis_info(analysis_name: str):
    """Get information about a specific analysis."""
    try:
        from app.analysis_registry import analysis_registry
        info = analysis_registry.get_analysis_info(analysis_name)
        if info:
            return info
        else:
            return {"error": f"Analysis '{analysis_name}' not found"}
    except Exception as e:
        return {"error": f"Failed to get analysis info: {str(e)}"} 