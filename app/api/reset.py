from fastapi import APIRouter, HTTPException, Depends, Request
from sqlalchemy.orm import Session
from app.database import get_db, Task, Result
from app.workflow.manager import WorkflowManager
import logging
import time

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
                logger.info(f"Workflow manager type: {type(workflow_manager)}")
                
                # Check if workflow manager is running, if not start it
                if not workflow_manager.running:
                    logger.info("Workflow manager not running, starting it...")
                    try:
                        workflow_manager.start()
                        # Wait a bit for the workflow to initialize
                        time.sleep(1)
                        logger.info("Workflow manager started successfully")
                    except Exception as e:
                        logger.error(f"Failed to start workflow manager: {e}")
                        # Continue with fallback approach
                
                # Now try to regenerate tasks
                if workflow_manager.running:
                    logger.info("Workflow manager is running, regenerating tasks...")
                    try:
                        regeneration_result = workflow_manager.regenerate_tasks()
                        logger.info(f"Task regeneration result: {regeneration_result}")
                        
                        return {
                            "status": "success",
                            "message": "Analysis data reset successfully",
                            "deleted_tasks": deleted_tasks,
                            "deleted_results": deleted_results,
                            "regeneration": regeneration_result,
                            "note": "New tasks have been generated for all images"
                        }
                    except Exception as e:
                        logger.error(f"Error calling regenerate_tasks: {e}")
                        # Fall back to automatic detection
                        return {
                            "status": "success",
                            "message": "Analysis data reset successfully",
                            "deleted_tasks": deleted_tasks,
                            "deleted_results": deleted_results,
                            "note": "Tasks will be automatically generated in the next monitoring cycle"
                        }
                else:
                    logger.warning("Workflow manager failed to start")
                    return {
                        "status": "success",
                        "message": "Analysis data reset successfully",
                        "deleted_tasks": deleted_tasks,
                        "deleted_results": deleted_results,
                        "note": "Workflow engine will automatically detect and re-analyze all images in next cycle"
                    }
            else:
                logger.warning("Workflow manager not available")
                return {
                    "status": "success",
                    "message": "Analysis data reset successfully",
                    "deleted_tasks": deleted_tasks,
                    "deleted_results": deleted_results,
                    "note": "Workflow engine will automatically detect and re-analyze all images in next cycle"
                }
                
        except Exception as e:
            logger.warning(f"Could not access workflow manager: {e}")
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