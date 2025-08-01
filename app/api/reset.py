from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from app.database import get_db, Task, Result, Image
from app.task_processor import TaskProcessor
import logging

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("")
async def reset_analysis_data(confirm: str = None, db: Session = Depends(get_db)):
    """Reset all analysis data by deleting all tasks and results."""
    if confirm != "yes":
        raise HTTPException(
            status_code=400, 
            detail="Must include confirm=yes parameter to confirm reset operation"
        )
    
    try:
        # Count existing data
        task_count = db.query(Task).count()
        result_count = db.query(Result).count()
        
        logger.info(f"Starting reset: {task_count} tasks and {result_count} results to be deleted")
        
        # Delete all tasks and results
        deleted_tasks = db.query(Task).delete()
        deleted_results = db.query(Result).delete()
        
        # Regenerate tasks for all images
        processor = TaskProcessor()
        images = db.query(Image).all()
        tasks_created = 0
        
        for image in images:
            created = processor.generate_missing_tasks(db, image.id)
            tasks_created += created
        
        db.commit()
        
        logger.info(f"Reset completed: {deleted_tasks} tasks and {deleted_results} results deleted, {tasks_created} new tasks created")
        
        return {
            "status": "success",
            "message": "Analysis data reset successfully",
            "deleted_tasks": deleted_tasks,
            "deleted_results": deleted_results,
            "regeneration": {
                "deleted_tasks": deleted_tasks,
                "created_tasks": tasks_created,
                "total_images": len(images)
            },
            "note": "New tasks have been generated for all images"
        }
        
    except Exception as e:
        db.rollback()
        logger.error(f"Reset failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Reset operation failed: {str(e)}") 