from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database import get_db, Task, TaskStatus
from app.task_processor import TaskProcessor

router = APIRouter()

@router.get("")
async def get_queue_status(db: Session = Depends(get_db)):
    """Get workflow queue status."""
    # Process any pending tasks first
    processor = TaskProcessor()
    processing_result = processor.process_pending_tasks(db)
    
    # Get task statistics from database
    queue = processor.get_task_statistics(db)
    
    return {
        "queue": queue
        # "processing": processing_result
    } 