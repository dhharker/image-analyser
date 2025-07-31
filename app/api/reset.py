from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from app.database import get_db, Task, Result
from app.workflow.manager import WorkflowManager
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/reset")
async def reset_analysis_data(confirm: str, db: Session = Depends(get_db)):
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
        
        # Get workflow manager from app state to trigger re-analysis
        # Note: This will be handled by the workflow manager's periodic task generation
        # The workflow manager will detect that images exist but have no tasks/results
        # and will automatically generate new tasks for re-analysis
        
        return {
            "status": "success",
            "message": "Analysis data reset successfully",
            "deleted_tasks": deleted_tasks,
            "deleted_results": deleted_results,
            "note": "Workflow engine will automatically detect and re-analyze all images"
        }
        
    except Exception as e:
        db.rollback()
        logger.error(f"Reset failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Reset failed: {str(e)}"
        ) 