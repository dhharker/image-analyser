from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.database import get_db, Task, Worker, TaskStatus, WorkerStatus, WorkerType

router = APIRouter()

@router.get("/")
async def get_queue_status(db: Session = Depends(get_db)):
    """Get workflow queue status."""
    # Get worker statistics
    workers = {
        "cpu": {
            "total": db.query(Worker).filter(Worker.worker_type == WorkerType.CPU).count(),
            "free": db.query(Worker).filter(
                Worker.worker_type == WorkerType.CPU,
                Worker.status == WorkerStatus.IDLE
            ).count(),
            "busy": db.query(Worker).filter(
                Worker.worker_type == WorkerType.CPU,
                Worker.status == WorkerStatus.ACTIVE
            ).count()
        },
        "gpu": {
            "total": db.query(Worker).filter(Worker.worker_type == WorkerType.GPU).count(),
            "free": db.query(Worker).filter(
                Worker.worker_type == WorkerType.GPU,
                Worker.status == WorkerStatus.IDLE
            ).count(),
            "busy": db.query(Worker).filter(
                Worker.worker_type == WorkerType.GPU,
                Worker.status == WorkerStatus.ACTIVE
            ).count()
        }
    }
    
    # Get task statistics
    queue = {
        "pending": db.query(Task).filter(Task.status == TaskStatus.PENDING).count(),
        "ready": db.query(Task).filter(Task.status == TaskStatus.READY).count(),
        "running": db.query(Task).filter(Task.status == TaskStatus.RUNNING).count(),
        "completed": db.query(Task).filter(Task.status == TaskStatus.COMPLETED).count(),
        "failed": db.query(Task).filter(Task.status == TaskStatus.FAILED).count(),
        "total": db.query(Task).count()
    }
    
    return {
        "workers": workers,
        "queue": queue
    } 