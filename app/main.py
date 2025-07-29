from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import app.api.images.upload
import app.api.images.retrieve
import app.api.openapi
import app.api.root
import app.api.queue
from app.workflow.manager import WorkflowManager
import logging
import threading
import time
from contextlib import asynccontextmanager
from app.api.openapi import load_openapi_spec

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Create FastAPI app
workflow_manager: WorkflowManager = None
workflow_thread: threading.Thread = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context for FastAPI startup and shutdown events."""
    global workflow_manager, workflow_thread
    # Startup logic
    logging.info("Starting Image Analysis Service...")
    try:
        from app.database_populator import auto_populate_if_enabled
        auto_populate_if_enabled()
    except Exception as e:
        logging.error(f"Failed to auto-populate database: {e}")
    try:
        from app.analysis_registry import register_analyses
        registration_results = register_analyses()
        logging.info(f"Analysis registration results: {registration_results}")
    except Exception as e:
        logging.error(f"Failed to register analyses: {e}")
    workflow_manager = WorkflowManager()
    app.state.workflow_manager = workflow_manager
    def start_workflow():
        try:
            workflow_manager.start()
        except Exception as e:
            logging.error(f"Failed to start workflow engine: {e}")
    workflow_thread = threading.Thread(target=start_workflow, daemon=True)
    workflow_thread.start()
    time.sleep(2)
    logging.info("Image Analysis Service started successfully")
    yield
    # Shutdown logic
    logging.info("Stopping Image Analysis Service...")
    if workflow_manager:
        workflow_manager.stop()
    logging.info("Image Analysis Service stopped")

app = FastAPI(
    lifespan=lifespan,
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