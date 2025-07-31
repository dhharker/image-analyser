import threading
import time
from typing import Dict, Any, Optional, List, Tuple
from sqlalchemy.orm import Session
from app.database import get_db, Worker, WorkerStatus, WorkerType
from app.workflow.config import WorkflowConfig
from app.workflow.dependency_manager import DependencyManager
from app.workflow.task_queue import TaskQueue
from app.workflow.analysis_executor import AnalysisExecutor
from app.workflow.worker import WorkerPool
import logging

logger = logging.getLogger(__name__)

class WorkflowManager:
    """Main workflow manager that orchestrates all components."""
    
    def __init__(self, config_path: str = "config/workflow.yaml"):
        self.config = WorkflowConfig(config_path)
        self.dependency_manager = DependencyManager()
        self.task_queue = TaskQueue(self.dependency_manager)
        self.analysis_executor = AnalysisExecutor(self.dependency_manager)
        self.worker_pool = WorkerPool(self.task_queue, self.analysis_executor, self.config)
        
        self.running = False
        self.monitor_thread: Optional[threading.Thread] = None
        
    def start(self):
        """Start the workflow engine."""
        if self.running:
            return
        
        logger.info("Starting workflow engine...")
        
        # Ensure database tables are created
        from app.database import Base, engine
        Base.metadata.create_all(bind=engine)
        
        # Initialize database
        db = next(get_db())
        try:
            # Build dependency graph
            self.dependency_manager.build_dependency_graph(db)
            
            # Check for circular dependencies
            cycles = self.dependency_manager.detect_circular_dependencies()
            if cycles:
                logger.error(f"Circular dependencies detected: {cycles}")
                raise ValueError("Circular dependencies detected in analysis graph")
            
            # Recover running tasks
            self.task_queue.recover_running_tasks(db)
            
            # Generate missing tasks
            tasks_created = self.task_queue.generate_missing_tasks(db)
            logger.info(f"Generated {tasks_created} tasks")
            
            # Update ready tasks
            self.task_queue.update_ready_tasks(db)
            
            # Register workers in database
            self._register_workers(db)
            
        finally:
            db.close()
        
        # Start worker pool
        self.worker_pool.start()
        
        # Start monitoring thread
        self.running = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        
        logger.info("Workflow engine started successfully")
    
    def stop(self):
        """Stop the workflow engine."""
        if not self.running:
            return
        
        logger.info("Stopping workflow engine...")
        
        self.running = False
        
        # Stop worker pool
        self.worker_pool.stop()
        
        # Wait for monitor thread
        if self.monitor_thread:
            self.monitor_thread.join()
        
        logger.info("Workflow engine stopped")
    
    def _register_workers(self, db: Session):
        """Register workers in the database."""
        # Clear existing workers
        db.query(Worker).delete()
        
        # Register CPU workers
        for i in range(self.config.max_cpu_workers):
            worker = Worker(
                id=f"cpu-worker-{i}",
                worker_type=WorkerType.CPU,
                status=WorkerStatus.IDLE
            )
            db.add(worker)
        
        # Register GPU workers
        for i in range(self.config.max_gpu_workers):
            worker = Worker(
                id=f"gpu-worker-{i}",
                worker_type=WorkerType.GPU,
                status=WorkerStatus.IDLE
            )
            db.add(worker)
        
        db.commit()
        logger.info(f"Registered {self.config.max_cpu_workers} CPU and {self.config.max_gpu_workers} GPU workers")
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.running:
            try:
                db = next(get_db())
                try:
                    # Update ready tasks
                    self.task_queue.update_ready_tasks(db)
                    # Clean up dead workers
                    self.worker_pool.cleanup_dead_workers(db)
                    # Log statistics
                    self._log_statistics(db)
                    # No need to fetch tasks here, workers will fetch using session
                finally:
                    db.close()
                # Sleep before next check
                time.sleep(self.config.dependency_check_interval)
            except Exception as e:
                logger.error(f"Monitor loop error: {str(e)}")
                time.sleep(10)  # Wait before retrying
    
    def _log_statistics(self, db: Session):
        """Log workflow statistics."""
        # Get queue stats
        queue_stats = self.task_queue.get_queue_stats()
        
        # Get worker stats
        worker_stats = self.worker_pool.get_worker_stats()
        
        # Get task counts
        from app.database import Task, TaskStatus
        pending_count = db.query(Task).filter(Task.status == TaskStatus.PENDING).count()
        running_count = db.query(Task).filter(Task.status == TaskStatus.RUNNING).count()
        completed_count = db.query(Task).filter(Task.status == TaskStatus.COMPLETED).count()
        failed_count = db.query(Task).filter(Task.status == TaskStatus.FAILED).count()
        
        logger.info(f"Stats: Pending={pending_count}, Running={running_count}, "
                   f"Completed={completed_count}, Failed={failed_count}, "
                   f"CPU Ready={queue_stats['cpu_ready']}, GPU Ready={queue_stats['gpu_ready']}")
    
    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive workflow status."""
        db = next(get_db())
        try:
            from app.database import Task, TaskStatus
            
            # Task statistics
            task_stats = {
                "pending": db.query(Task).filter(Task.status == TaskStatus.PENDING).count(),
                "running": db.query(Task).filter(Task.status == TaskStatus.RUNNING).count(),
                "completed": db.query(Task).filter(Task.status == TaskStatus.COMPLETED).count(),
                "failed": db.query(Task).filter(Task.status == TaskStatus.FAILED).count()
            }
            
            # Worker statistics
            worker_stats = self.worker_pool.get_worker_stats()
            
            # Queue statistics
            queue_stats = self.task_queue.get_queue_stats()
            
            # Dependency statistics
            dependency_stats = {
                "total_analyses": len(self.dependency_manager.dependency_map),
                "total_dependencies": sum(len(deps) for deps in self.dependency_manager.dependency_map.values())
            }
            
            return {
                "running": self.running,
                "tasks": task_stats,
                "workers": worker_stats,
                "queue": queue_stats,
                "dependencies": dependency_stats
            }
            
        finally:
            db.close()
    
    def add_analysis(self, name: str, input_schema: Dict[str, Any], 
                    output_schema: Dict[str, Any], dependencies: List[str] = None):
        """Add a new analysis to the system."""
        db = next(get_db())
        try:
            from app.database import Analysis, AnalysisDependency
            
            # Create analysis
            analysis = Analysis(
                name=name,
                input_schema=input_schema,
                output_schema=output_schema,
                enabled=True
            )
            db.add(analysis)
            
            # Add dependencies
            if dependencies:
                for dep_name in dependencies:
                    dep = AnalysisDependency(
                        dependent_name=name,
                        dependency_name=dep_name
                    )
                    db.add(dep)
            
            db.commit()
            
            # Rebuild dependency graph
            self.dependency_manager.build_dependency_graph(db)
            
            # Generate tasks for new analysis
            self.task_queue.generate_missing_tasks(db)
            
            logger.info(f"Added analysis {name}")
            
        finally:
            db.close()
    
    def get_analysis_status(self, image_id: str) -> Dict[str, Any]:
        """Get analysis status for a specific image."""
        db = next(get_db())
        try:
            from app.database import Task, TaskStatus, Result
            
            # Get all tasks for this image
            tasks = db.query(Task).filter(Task.image_id == image_id).all()
            
            # Get all results for this image
            results = db.query(Result).filter(Result.image_id == image_id).all()
            
            status = {}
            for task in tasks:
                key = f"{task.analysis_name}"
                status[key] = {
                    "status": task.status.value,
                    "started_at": task.started_at.isoformat() if task.started_at else None,
                    "completed_at": task.completed_at.isoformat() if task.completed_at else None,
                    "error": task.error_message
                }
            
            return status
            
        finally:
            db.close()
    
    def regenerate_tasks(self) -> Dict[str, Any]:
        """Manually trigger task generation for all images."""
        db = next(get_db())
        try:
            # Log current state before regeneration
            from app.database import Image, Analysis, Task, Result
            image_count = db.query(Image).count()
            analysis_count = db.query(Analysis).filter(Analysis.enabled == True).count()
            task_count_before = db.query(Task).count()
            result_count_before = db.query(Result).count()
            
            logger.info(f"Regenerating tasks: {image_count} images, {analysis_count} analyses")
            logger.info(f"Current state: {task_count_before} tasks, {result_count_before} results")
            
            # Generate missing tasks
            tasks_created = self.task_queue.generate_missing_tasks(db)
            
            # Log final state
            task_count_after = db.query(Task).count()
            logger.info(f"Task regeneration complete: {tasks_created} tasks created, {task_count_after} total tasks")
            
            # Verify we have the expected number of tasks
            expected_tasks = image_count * analysis_count
            if task_count_after != expected_tasks:
                logger.warning(f"Task count mismatch: expected {expected_tasks}, got {task_count_after}")
            
            return {
                "status": "success",
                "message": f"Generated {tasks_created} new tasks",
                "tasks_created": tasks_created,
                "total_tasks": task_count_after,
                "expected_tasks": expected_tasks,
                "image_count": image_count,
                "analysis_count": analysis_count
            }
        finally:
            db.close() 