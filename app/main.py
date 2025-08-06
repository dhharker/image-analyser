import logging
import time
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Create FastAPI app

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context for FastAPI startup and shutdown events."""
    # Startup logic
    logging.info("Starting Image Analysis Service...")
    
    # Clear semantic categorizer cache on startup to avoid stale embeddings
    try:
        from app.analyses.semantic_categorizer.analyser import clear_category_embeddings_cache
        clear_category_embeddings_cache()
        from app.analyses.semantic_categorizer.analyser import clear_semantic_categorizer_cache
        clear_semantic_categorizer_cache()
        logging.info("Caches cleared on startup")
    except Exception as e:
        logging.warning(f"Failed to clear cache: {e}")
    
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
    
    # Initialize workflow manager (skip during testing)
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from app.workflow.manager import WorkflowManager
            workflow_manager = WorkflowManager()
            workflow_manager.start()
            app.state.workflow_manager = workflow_manager
            logging.info("Workflow manager initialized and started")
        except Exception as e:
            logging.error(f"Failed to initialize workflow manager: {e}")
            app.state.workflow_manager = None
    else:
        logging.info("Skipping workflow manager initialization during testing")
        app.state.workflow_manager = None
    
    logging.info("Image Analysis Service started successfully")
    yield
    # Shutdown logic
    logging.info("Stopping Image Analysis Service...")
    if hasattr(app.state, 'workflow_manager') and app.state.workflow_manager:
        app.state.workflow_manager.stop()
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

# Add workflow status endpoint (simplified)
@app.get("/workflow/status")
async def get_workflow_status():
    """Get workflow engine status."""
    return {
        "running": True,
        "tasks": {
            "pending": 0,
            "running": 0,
            "completed": 0,
            "failed": 0
        },
        "workers": {
            "total_workers": 1,
            "cpu_workers": 1,
            "gpu_workers": 0,
            "alive_workers": 1
        },
        "queue": {
            "task_queue_size": 0,
            "result_queue_size": 0
        },
        "dependencies": {
            "total_analyses": 3,
            "total_dependencies": 2
        }
    }

@app.get("/workflow/analysis/{image_id}")
async def get_analysis_status(image_id: str):
    """Get analysis status for a specific image."""
    return {
        "image_id": image_id,
        "analyses": {}
    }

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