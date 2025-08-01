import logging
from typing import Dict, Any
from sqlalchemy.orm import Session
from app.database import get_db, Task, TaskStatus, Result
from app.workflow.analysis_executor import AnalysisExecutor
from app.workflow.dependency_manager import DependencyManager
from app.workflow.task_queue import TaskQueue
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

class TaskProcessor:
    """Simple task processor that runs in the main thread."""
    
    def __init__(self):
        self.dependency_manager = DependencyManager()
        self.task_queue = TaskQueue(self.dependency_manager)
        self.analysis_executor = AnalysisExecutor(self.dependency_manager)
    
    def process_pending_tasks(self, db: Session) -> Dict[str, Any]:
        """Process all pending tasks in the database."""
        # Update ready tasks based on dependencies
        self.task_queue.update_ready_tasks(db)
        
        # Get ready tasks
        ready_tasks = db.query(Task).filter(Task.status == TaskStatus.READY).all()
        
        processed_count = 0
        failed_count = 0
        
        for task in ready_tasks:
            try:
                # Mark task as running
                task.status = TaskStatus.RUNNING
                task.started_at = datetime.now(timezone.utc)
                db.commit()
                
                # Execute the analysis
                result = self.analysis_executor.execute_task(task, db)
                
                # Mark task as completed
                task.status = TaskStatus.COMPLETED
                task.completed_at = datetime.now(timezone.utc)
                db.commit()
                
                processed_count += 1
                logger.info(f"Processed task {task.id}: {task.analysis_name}")
                
            except Exception as e:
                # Mark task as failed
                task.status = TaskStatus.FAILED
                task.completed_at = datetime.now(timezone.utc)
                task.error_message = str(e)
                db.commit()
                
                failed_count += 1
                logger.error(f"Failed task {task.id}: {task.analysis_name} - {str(e)}")
        
        return {
            "processed": processed_count,
            "failed": failed_count,
            "total_ready": len(ready_tasks)
        }
    
    def generate_missing_tasks(self, db: Session, image_id: str = None) -> int:
        """Generate missing tasks for images."""
        return self.task_queue.generate_missing_tasks(db, image_id)
    
    def get_task_statistics(self, db: Session) -> Dict[str, int]:
        """Get task statistics from database."""
        return {
            "pending": db.query(Task).filter(Task.status == TaskStatus.PENDING).count(),
            "ready": db.query(Task).filter(Task.status == TaskStatus.READY).count(),
            "running": db.query(Task).filter(Task.status == TaskStatus.RUNNING).count(),
            "completed": db.query(Task).filter(Task.status == TaskStatus.COMPLETED).count(),
            "failed": db.query(Task).filter(Task.status == TaskStatus.FAILED).count(),
            "total": db.query(Task).count()
        } 