from fastapi import Request, Depends
from sqlalchemy.orm import Session
from app.database import get_db, Task, TaskStatus, Worker, WorkerStatus, WorkerType
from app.api.router import router

@router.get("/queue")
async def get_queue_status(request: Request, db: Session = Depends(get_db)):
    """
    Get real-time workflow queue status including worker counts and task statistics.
    """
    # Get worker statistics
    cpu_workers = db.query(Worker).filter(Worker.worker_type == WorkerType.CPU).all()
    gpu_workers = db.query(Worker).filter(Worker.worker_type == WorkerType.GPU).all()
    
    cpu_total = len(cpu_workers)
    cpu_busy = len([w for w in cpu_workers if w.status == WorkerStatus.ACTIVE])
    cpu_free = cpu_total - cpu_busy
    
    gpu_total = len(gpu_workers)
    gpu_busy = len([w for w in gpu_workers if w.status == WorkerStatus.ACTIVE])
    gpu_free = gpu_total - gpu_busy
    
    # Get task statistics
    pending_count = db.query(Task).filter(Task.status == TaskStatus.PENDING).count()
    ready_count = db.query(Task).filter(Task.status == TaskStatus.READY).count()
    running_count = db.query(Task).filter(Task.status == TaskStatus.RUNNING).count()
    completed_count = db.query(Task).filter(Task.status == TaskStatus.COMPLETED).count()
    failed_count = db.query(Task).filter(Task.status == TaskStatus.FAILED).count()
    total_count = db.query(Task).count()
    
    return {
        "workers": {
            "cpu": {
                "total": cpu_total,
                "free": cpu_free,
                "busy": cpu_busy
            },
            "gpu": {
                "total": gpu_total,
                "free": gpu_free,
                "busy": gpu_busy
            }
        },
        "queue": {
            "pending": pending_count,
            "ready": ready_count,
            "running": running_count,
            "completed": completed_count,
            "failed": failed_count,
            "total": total_count
        }
    } 