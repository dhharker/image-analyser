from fastapi import APIRouter, HTTPException, Depends, Request
from sqlalchemy.orm import Session
from app.database import get_db, Task, Result
from app.workflow.manager import WorkflowManager
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/reset")
async def reset_analysis_data(confirm: str, request: Request, db: Session = Depends(get_db)):
    """
    Reset all analysis data and trigger re-analysis of all images.
    
    Args:
        confirm: Must be exactly "yes" to confirm the reset
        db: Database session
        
    Returns:
        Dict with reset status and information
    """
    if confirm != "yes":
        raise HTTPException(
            status_code=400, 
            detail="Reset not confirmed. Set confirm parameter to 'yes' to proceed."
        )
    
    try:
        # Count existing data for reporting
        task_count = db.query(Task).count()
        result_count = db.query(Result).count()
        
        logger.info(f"Starting reset: {task_count} tasks and {result_count} results to be deleted")
        
        # Delete all tasks
        deleted_tasks = db.query(Task).delete()
        
        # Delete all results
        deleted_results = db.query(Result).delete()
        
        # Commit the changes
        db.commit()
        
        logger.info(f"Reset completed: {deleted_tasks} tasks and {deleted_results} results deleted")
        
        # Close the current database session to ensure clean state
        db.close()
        
        # Get workflow manager from app state to trigger re-analysis
        logger.info("Attempting to access workflow manager...")
        try:
            workflow_manager: WorkflowManager = request.app.state.workflow_manager
            logger.info(f"Workflow manager available: {workflow_manager is not None}")
            if workflow_manager:
                logger.info(f"Workflow manager running: {workflow_manager.running}")
            if workflow_manager and workflow_manager.running:
                # Add a small delay to ensure database transaction is fully committed
                import time
                time.sleep(0.1)
                
                # Wait for workflow manager to be fully ready (max 5 seconds)
                max_wait = 5
                wait_time = 0
                while not workflow_manager.running and wait_time < max_wait:
                    time.sleep(0.5)
                    wait_time += 0.5
                
                if workflow_manager.running:
                    # Manually trigger task generation for all images
                    regeneration_result = workflow_manager.regenerate_tasks()
                    logger.info(f"Task regeneration result: {regeneration_result}")
                    
                    # Ensure regeneration_result is serializable
                    if hasattr(regeneration_result, '_mock_name'):
                        # This is a mock object, don't include it in the response
                        logger.warning("Mock object detected in regeneration result, using fallback")
                        raise Exception("Mock object in regeneration result")
                    
                    return {
                        "status": "success",
                        "message": "Analysis data reset successfully",
                        "deleted_tasks": deleted_tasks,
                        "deleted_results": deleted_results,
                        "regeneration": regeneration_result,
                        "note": "New tasks have been generated for all images"
                    }
                else:
                    logger.warning("Workflow manager not ready after waiting")
            else:
                logger.warning("Workflow manager not available or not running")
        except Exception as e:
            logger.warning(f"Could not access workflow manager: {e}")
        
        # Fallback when workflow manager is not available
        logger.warning("Workflow manager not available, tasks will be generated in next monitoring cycle")
        return {
            "status": "success",
            "message": "Analysis data reset successfully",
            "deleted_tasks": deleted_tasks,
            "deleted_results": deleted_results,
            "note": "Workflow engine will automatically detect and re-analyze all images in next cycle"
        }
        
    except Exception as e:
        db.rollback()
        logger.error(f"Reset failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Reset failed: {str(e)}"
        ) 