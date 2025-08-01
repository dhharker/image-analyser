import threading
from typing import Dict, List, Optional, Any
from sqlalchemy.orm import Session
from app.database import Task, TaskStatus, ResourceType, get_db
from app.workflow.dependency_manager import DependencyManager
import logging

logger = logging.getLogger(__name__)

class TaskQueue:
    """Manages the queue of tasks to be executed."""
    
    def __init__(self, dependency_manager: DependencyManager):
        self.dependency_manager = dependency_manager
    
    def generate_missing_tasks(self, db: Session, image_id: str = None) -> int:
        """Generate missing tasks for all images or a specific image."""
        from app.database import Image, Analysis, Task
        
        # Get all enabled analyses
        analyses = db.query(Analysis).filter(Analysis.enabled == True).all()
        
        if image_id:
            # Generate tasks for specific image
            images = db.query(Image).filter(Image.id == image_id).all()
        else:
            # Generate tasks for all images
            images = db.query(Image).all()
        
        tasks_created = 0
        
        for image in images:
            for analysis in analyses:
                # Check if task already exists
                existing_task = db.query(Task).filter(
                    Task.image_id == image.id,
                    Task.analysis_name == analysis.name
                ).first()
                
                if not existing_task:
                    # Create new task
                    resource_type = self._determine_resource_type(analysis.name)
                    priority = self._calculate_priority(analysis.name)
                    
                    task = Task(
                        image_id=image.id,
                        analysis_name=analysis.name,
                        status=TaskStatus.PENDING,
                        priority=priority,
                        resource_type=resource_type
                    )
                    db.add(task)
                    tasks_created += 1
        
        db.commit()
        return tasks_created
    
    def _determine_resource_type(self, analysis_name: str) -> ResourceType:
        """Determine the resource type for an analysis."""
        # For now, all analyses use CPU
        # This could be made configurable in the future
        return ResourceType.CPU
    
    def _calculate_priority(self, analysis_name: str) -> int:
        """Calculate priority for an analysis."""
        # Base priority is 0
        # This could be made configurable in the future
        return 0
    
    def update_ready_tasks(self, db: Session):
        """Update task status based on dependencies."""
        # Get all pending tasks
        pending_tasks = db.query(Task).filter(Task.status == TaskStatus.PENDING).all()
        
        ready_count = 0
        for task in pending_tasks:
            # Check if task is ready (all dependencies completed)
            if self.dependency_manager.is_task_ready(task.image_id, task.analysis_name, db):
                task.status = TaskStatus.READY
                db.add(task)
                ready_count += 1
                logger.debug(f"Task {task.id} ({task.analysis_name}) marked READY")
            else:
                logger.debug(f"Task {task.id} ({task.analysis_name}) waiting for dependencies")

        if ready_count:
            db.commit()
            logger.info(f"Marked {ready_count} tasks READY")
    
    def recover_running_tasks(self, db: Session):
        """Recover tasks that were running when the system restarted."""
        logger.info("Recovering running tasks...")
        
        running_tasks = db.query(Task).filter(Task.status == TaskStatus.RUNNING).all()
        
        for task in running_tasks:
            task.status = TaskStatus.PENDING
            task.worker_id = None
            task.started_at = None
            db.add(task)
        
        db.commit()
        logger.info(f"Recovered {len(running_tasks)} running tasks")
    
    def get_queue_stats(self) -> Dict[str, int]:
        """Get queue statistics."""
        db = next(get_db())
        try:
            from app.database import Task, TaskStatus, ResourceType
            
            cpu_ready = db.query(Task).filter(
                Task.status.in_([TaskStatus.PENDING, TaskStatus.READY]),
                Task.resource_type == ResourceType.CPU
            ).count()
            
            gpu_ready = db.query(Task).filter(
                Task.status.in_([TaskStatus.PENDING, TaskStatus.READY]),
                Task.resource_type == ResourceType.GPU
            ).count()
            
            running = db.query(Task).filter(Task.status == TaskStatus.RUNNING).count()
            
            return {
                "cpu_ready": cpu_ready,
                "gpu_ready": gpu_ready,
                "running": running
            }
        finally:
            db.close()

    def fetch_task_by_id(self, task_id: int, db: Session):
        """Fetch a Task by its ID using the provided session."""
        return db.query(Task).filter(Task.id == task_id).first() 