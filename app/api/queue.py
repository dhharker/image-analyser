from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session
from app.database import get_db, Task, TaskStatus
import logging

router = APIRouter()
logger = logging.getLogger(__name__)

@router.get("")
async def get_queue_status(request: Request, db: Session = Depends(get_db)):
    """Get workflow queue status."""
    try:
        # Get workflow manager from app state
        workflow_manager = request.app.state.workflow_manager
        
        if not workflow_manager:
            raise HTTPException(status_code=500, detail="Workflow manager not initialized")
        
        # Get comprehensive status from workflow manager
        status = workflow_manager.get_status()
        
        # Extract worker statistics
        # If workflow is not running, workers are not active
        if not status["running"]:
            workers = {
                "cpu": {
                    "total": status["workers"]["cpu_workers"],
                    "free": 0,  # No workers are free when not running
                    "busy": 0
                },
                "gpu": {
                    "total": status["workers"]["gpu_workers"],
                    "free": 0,  # No workers are free when not running
                    "busy": 0
                }
            }
        else:
            # When running, estimate free workers based on running tasks
            running_tasks = status["tasks"]["running"]
            cpu_workers = status["workers"]["cpu_workers"]
            gpu_workers = status["workers"]["gpu_workers"]
            
            workers = {
                "cpu": {
                    "total": cpu_workers,
                    "free": max(0, cpu_workers - running_tasks),  # Estimate free workers
                    "busy": min(running_tasks, cpu_workers)
                },
                "gpu": {
                    "total": gpu_workers,
                    "free": gpu_workers,  # GPU workers are typically always available
                    "busy": 0  # GPU tasks are not currently tracked separately
                }
            }
        
        # Extract queue statistics
        queue = {
            "pending": status["tasks"]["pending"],
            "ready": 0,  # READY status is not used in current implementation
            "running": status["tasks"]["running"],
            "completed": status["tasks"]["completed"],
            "failed": status["tasks"]["failed"],
            "total": sum(status["tasks"].values())
        }
        
        return {
            "workers": workers,
            "queue": queue
        }
        
    except Exception as e:
        logger.error(f"Error in queue status endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get queue status: {str(e)}") 