from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from app.database import Task, TaskStatus, ResourceType, Image, Analysis
from app.workflow.dependency_manager import DependencyManager
import logging

logger = logging.getLogger(__name__)

class TaskQueue:
    """Manages task queue with dependency-aware scheduling."""
    
    def __init__(self, dependency_manager: DependencyManager):
        self.dependency_manager = dependency_manager
        self.ready_tasks: Dict[ResourceType, List[int]] = {
            ResourceType.CPU: [],
            ResourceType.GPU: []
        }
        self.running_tasks: Dict[int, bool] = {}
    
    def generate_missing_tasks(self, db: Session) -> int:
        """Generate tasks for all image-analysis combinations not in results."""
        logger.info("Generating missing tasks...")
        
        # Get all images and analyses
        images = db.query(Image).all()
        analyses = db.query(Analysis).filter(Analysis.enabled == True).all()
        
        logger.info(f"Found {len(images)} images and {len(analyses)} analyses")
        
        tasks_created = 0
        tasks_skipped = 0
        
        for image in images:
            for analysis in analyses:
                try:
                    # Check if result already exists
                    from app.database import Result
                    existing_result = db.query(Result).filter(
                        Result.image_id == image.id,
                        Result.analysis_name == analysis.name
                    ).first()
                    
                    if not existing_result:
                        # Check if task already exists for this image+analysis combination
                        existing_task = db.query(Task).filter(
                            Task.image_id == image.id,
                            Task.analysis_name == analysis.name
                        ).first()
                        
                        if not existing_task:
                            # Create new task
                            task = Task(
                                image_id=image.id,
                                analysis_name=analysis.name,
                                status=TaskStatus.PENDING,
                                resource_type=self._determine_resource_type(analysis.name),
                                priority=self._calculate_priority(analysis.name)
                            )
                            db.add(task)
                            tasks_created += 1
                        else:
                            tasks_skipped += 1
                            logger.debug(f"Task already exists for image {image.id} and analysis {analysis.name}")
                    else:
                        tasks_skipped += 1
                        logger.debug(f"Result already exists for image {image.id} and analysis {analysis.name}")
                        
                except Exception as e:
                    logger.error(f"Error creating task for image {image.id} and analysis {analysis.name}: {e}")
                    continue
        
        try:
            db.commit()
            logger.info(f"Created {tasks_created} new tasks, skipped {tasks_skipped} existing tasks/results")
        except Exception as e:
            logger.error(f"Error committing tasks: {e}")
            db.rollback()
            raise
        
        return tasks_created
    
    def _determine_resource_type(self, analysis_name: str) -> ResourceType:
        """Determine resource type for an analysis based on name."""
        # Simple heuristic - can be enhanced with configuration
        gpu_keywords = ['gpu', 'cuda', 'tensorflow', 'pytorch', 'deep', 'neural', 'ml']
        analysis_lower = analysis_name.lower()
        
        for keyword in gpu_keywords:
            if keyword in analysis_lower:
                return ResourceType.GPU
        
        return ResourceType.CPU
    
    def _calculate_priority(self, analysis_name: str) -> int:
        """Calculate priority for an analysis."""
        # Simple priority calculation - can be enhanced
        # Higher priority for independent analyses
        return 0
    
    def update_ready_tasks(self, db: Session):
        """Update the ready task queues based on dependency completion. Store only task IDs in the queues."""
        logger.debug("Updating ready task queues...")
        
        # Clear existing ready queues
        self.ready_tasks[ResourceType.CPU].clear()
        self.ready_tasks[ResourceType.GPU].clear()
        
        # Get all pending tasks and check if they're ready
        pending_tasks = db.query(Task).filter(Task.status == TaskStatus.PENDING).all()
        
        # Batch updates to avoid disk I/O errors
        tasks_to_update = []
        for task in pending_tasks:
            if self.dependency_manager.is_task_ready(task.image_id, task.analysis_name, db):
                tasks_to_update.append(task.id)
        
        # Update tasks in batches
        if tasks_to_update:
            batch_size = 10  # Process in smaller batches
            for i in range(0, len(tasks_to_update), batch_size):
                batch = tasks_to_update[i:i + batch_size]
                try:
                    db.query(Task).filter(Task.id.in_(batch)).update(
                        {Task.status: TaskStatus.READY},
                        synchronize_session=False
                    )
                    db.commit()
                except Exception as e:
                    logger.error(f"Failed to update task batch {i//batch_size + 1}: {str(e)}")
                    db.rollback()
                    # Continue with next batch instead of failing completely
                    continue
        
        # Get all ready tasks (including newly promoted ones)
        ready_tasks = db.query(Task).filter(Task.status == TaskStatus.READY).all()
        
        for task in ready_tasks:
            # Add only the task ID to the appropriate ready queue
            self.ready_tasks[task.resource_type].append(task.id)
        
        cpu_count = len(self.ready_tasks[ResourceType.CPU])
        gpu_count = len(self.ready_tasks[ResourceType.GPU])
        if cpu_count > 0 or gpu_count > 0:
            logger.info(f"Ready tasks: CPU={cpu_count}, GPU={gpu_count}")
    
    def get_next_task(self, resource_type: ResourceType, db: Session = None):
        """Get the next ready task for the given resource type. Fetches the Task from the DB using the current session."""
        if not self.ready_tasks[resource_type]:
            return None
        task_id = self.ready_tasks[resource_type].pop(0)
        # Always require a session to fetch the Task
        if db is None:
            raise ValueError("A database session must be provided to fetch the next task.")
        return db.query(Task).get(task_id)
    
    def mark_task_running(self, task_id: int, worker_id: str, db: Session):
        """Mark a task as running."""
        try:
            task = db.query(Task).filter(Task.id == task_id).first()
            if not task:
                logger.error(f"Task {task_id} not found")
                return
            task.status = TaskStatus.RUNNING
            task.worker_id = worker_id
            from datetime import datetime, timezone
            task.started_at = datetime.now(timezone.utc)
            db.add(task)
            db.commit()
            self.running_tasks[task.id] = True
        except Exception as e:
            logger.error(f"Failed to mark task {task_id} as running: {str(e)}")
            try:
                db.rollback()
            except:
                pass
            raise
    
    def mark_task_completed(self, task_id: int, result_document: Dict[str, Any], db: Session):
        """Mark a task as completed with results."""
        try:
            task = db.query(Task).filter(Task.id == task_id).first()
            if not task:
                logger.error(f"Task {task_id} not found")
                return
            
            task.status = TaskStatus.COMPLETED
            from datetime import datetime, timezone
            task.completed_at = datetime.now(timezone.utc)
            
            # Check if result already exists
            from app.database import Result
            existing_result = db.query(Result).filter(
                Result.image_id == task.image_id,
                Result.analysis_name == task.analysis_name
            ).first()
            
            if existing_result:
                # Update existing result
                existing_result.document = result_document
                existing_result.completed_successfully = True
                existing_result.completed_at = task.completed_at
                db.add(existing_result)
                logger.info(f"Updated existing result for task {task_id}")
            else:
                # Create new result record
                result = Result(
                    image_id=task.image_id,
                    analysis_name=task.analysis_name,
                    document=result_document,
                    completed_successfully=True,
                    started_at=task.started_at,
                    completed_at=task.completed_at
                )
                db.add(result)
                logger.info(f"Created new result for task {task_id}")
            
            db.commit()
            
            # Update dependency manager
            self.dependency_manager.mark_task_completed(task.image_id, task.analysis_name)
            
            # Remove from running tasks
            if task.id in self.running_tasks:
                del self.running_tasks[task.id]
            
            logger.info(f"Task {task_id} completed successfully")
        except Exception as e:
            logger.error(f"Failed to mark task {task_id} as completed: {str(e)}")
            try:
                db.rollback()
            except:
                pass
            raise
    
    def mark_task_failed(self, task_id: int, error_message: str, db: Session):
        """Mark a task as failed with error."""
        try:
            task = db.query(Task).filter(Task.id == task_id).first()
            if not task:
                logger.error(f"Task {task_id} not found")
                return
            
            task.status = TaskStatus.FAILED
            from datetime import datetime, timezone
            task.completed_at = datetime.now(timezone.utc)
            task.error_message = error_message
            
            # Create result record
            from app.database import Result
            result = Result(
                image_id=task.image_id,
                analysis_name=task.analysis_name,
                document=None,
                completed_successfully=False,
                error=error_message,
                started_at=task.started_at,
                completed_at=task.completed_at
            )
            db.add(result)
            db.commit()
            
            # Remove from running tasks
            if task.id in self.running_tasks:
                del self.running_tasks[task.id]
            
            logger.error(f"Task {task_id} failed: {error_message}")
        except Exception as e:
            logger.error(f"Failed to mark task {task_id} as failed: {str(e)}")
            try:
                db.rollback()
            except:
                pass
            raise
    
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
        return {
            "cpu_ready": len(self.ready_tasks[ResourceType.CPU]),
            "gpu_ready": len(self.ready_tasks[ResourceType.GPU]),
            "running": len(self.running_tasks)
        } 

    def fetch_task_by_id(self, task_id: int, db: Session):
        """Fetch a Task by its ID using the provided session."""
        return db.query(Task).get(task_id) 