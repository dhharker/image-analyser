import multiprocessing as mp
import time
from typing import Dict, Any, Optional, List
from sqlalchemy.orm import Session
from app.database import get_db, Worker, WorkerStatus, WorkerType
from app.workflow.config import WorkflowConfig
from app.workflow.dependency_manager import DependencyManager
from app.workflow.task_queue import TaskQueue
from app.workflow.analysis_executor import AnalysisExecutor
import logging

logger = logging.getLogger(__name__)

class WorkflowManager:
    """Main workflow manager using multiprocessing for better isolation."""
    
    def __init__(self, config_path: str = "config/workflow.yaml"):
        self.config = WorkflowConfig(config_path)
        self.dependency_manager = DependencyManager()
        self.task_queue = TaskQueue(self.dependency_manager)
        self.analysis_executor = AnalysisExecutor(self.dependency_manager)
        
        # Multiprocessing components
        self.task_queue_mp = None
        self.result_queue_mp = None
        self.worker_processes = []
        self.running = False
        self.monitor_process = None
        
        # Set multiprocessing start method (only if not already set)
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            # Start method already set, continue
            pass
        
    def start(self):
        """Start the workflow engine using multiprocessing."""
        if self.running:
            logger.warning("Workflow engine is already running")
            return
        
        logger.info("Starting workflow engine with multiprocessing...")
        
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
        
        # Create multiprocessing queues
        self.task_queue_mp = mp.Queue()
        self.result_queue_mp = mp.Queue()
        
        # Start worker processes
        self._start_worker_processes()
        
        # Start monitoring process
        self.running = True
        self.monitor_process = mp.Process(target=self._monitor_loop, daemon=True)
        self.monitor_process.start()
        
        logger.info("Workflow engine started successfully with multiprocessing")
    
    def stop(self):
        """Stop the workflow engine."""
        if not self.running:
            logger.warning("Workflow engine is not running")
            return
        
        logger.info("Stopping workflow engine...")
        
        self.running = False
        
        # Stop worker processes
        self._stop_worker_processes()
        
        # Stop monitor process
        if self.monitor_process:
            self.monitor_process.terminate()
            self.monitor_process.join(timeout=5)
            if self.monitor_process.is_alive():
                self.monitor_process.kill()
        
        # Close queues
        if self.task_queue_mp:
            self.task_queue_mp.close()
        if self.result_queue_mp:
            self.result_queue_mp.close()
        
        logger.info("Workflow engine stopped")
    
    def _start_worker_processes(self):
        """Start worker processes using multiprocessing."""
        logger.info(f"Starting {self.config.max_cpu_workers} CPU workers and {self.config.max_gpu_workers} GPU workers")
        
        # Start CPU worker processes
        for i in range(self.config.max_cpu_workers):
            worker_id = f"cpu-worker-{i}"
            try:
                process = mp.Process(
                    target=self._worker_process,
                    args=(worker_id, WorkerType.CPU, self.task_queue_mp, self.result_queue_mp),
                    name=worker_id
                )
                process.start()
                self.worker_processes.append(process)
                logger.info(f"Started {worker_id} process (PID: {process.pid})")
            except Exception as e:
                logger.error(f"Failed to start {worker_id}: {str(e)}")
        
        # Start GPU worker processes
        for i in range(self.config.max_gpu_workers):
            worker_id = f"gpu-worker-{i}"
            try:
                process = mp.Process(
                    target=self._worker_process,
                    args=(worker_id, WorkerType.GPU, self.task_queue_mp, self.result_queue_mp),
                    name=worker_id
                )
                process.start()
                self.worker_processes.append(process)
                logger.info(f"Started {worker_id} process (PID: {process.pid})")
            except Exception as e:
                logger.error(f"Failed to start {worker_id}: {str(e)}")
        
        logger.info(f"Started {len(self.worker_processes)} worker processes")
        
        # Check if all processes are alive
        alive_count = len([p for p in self.worker_processes if p.is_alive()])
        logger.info(f"Worker processes alive: {alive_count}/{len(self.worker_processes)}")
    
    def _stop_worker_processes(self):
        """Stop all worker processes."""
        for process in self.worker_processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
                logger.info(f"Stopped {process.name} process")
        
        self.worker_processes.clear()
    
    def _worker_process(self, worker_id: str, worker_type: WorkerType, task_queue: mp.Queue, 
                       result_queue: mp.Queue):
        """Worker process function that runs in separate processes."""
        import logging
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(f"worker-{worker_id}")
        
        logger.info(f"Worker {worker_id} ({worker_type.value}) started")
        
        # Create database session for this process
        from app.database import SessionLocal
        db = SessionLocal()
        
        # Create analysis executor for this process
        from app.workflow.analysis_executor import AnalysisExecutor
        from app.workflow.dependency_manager import DependencyManager
        dependency_manager = DependencyManager()
        analysis_executor = AnalysisExecutor(dependency_manager)
        
        try:
            while True:
                try:
                    # Get task from queue (non-blocking)
                    try:
                        task_data = task_queue.get(timeout=1)
                    except:
                        # No tasks available, continue
                        continue
                    
                    if task_data is None:  # Shutdown signal
                        break
                    
                    # Process the task
                    _process_task_in_worker(task_data, worker_id, db, result_queue, analysis_executor)
                    
                except Exception as e:
                    logger.error(f"Worker {worker_id} error: {str(e)}")
                    time.sleep(1)  # Brief pause before retrying
                    
        except KeyboardInterrupt:
            logger.info(f"Worker {worker_id} received interrupt signal")
        finally:
            db.close()
            logger.info(f"Worker {worker_id} stopped")


def _process_task_in_worker(task_data: Dict, worker_id: str, db: Session, result_queue: mp.Queue, analysis_executor):
    """Process a single task in the worker process."""
    import logging
    logger = logging.getLogger(f"worker-{worker_id}")
    
    task_id = task_data['task_id']
    image_id = task_data['image_id']
    analysis_name = task_data['analysis_name']
    
    logger.info(f"Worker {worker_id} processing task {task_id}: {analysis_name}")
    
    try:
        # Mark task as running
        from app.database import Task, TaskStatus
        task = db.query(Task).filter(Task.id == task_id).first()
        if not task:
            logger.error(f"Task {task_id} not found")
            return
        
        task.status = TaskStatus.RUNNING
        task.worker_id = worker_id
        from datetime import datetime, timezone
        task.started_at = datetime.now(timezone.utc)
        db.commit()
        
        # Execute the analysis
        result = analysis_executor.execute_task(task, db)
        
        # Mark task as completed
        task.status = TaskStatus.COMPLETED
        task.completed_at = datetime.now(timezone.utc)
        db.commit()
        
        # Send result back to main process
        result_queue.put({
            'task_id': task_id,
            'worker_id': worker_id,
            'result': result,
            'status': 'completed'
        })
        
        logger.info(f"Worker {worker_id} completed task {task_id}")
        
    except Exception as e:
        logger.error(f"Worker {worker_id} failed task {task_id}: {str(e)}")
        
        # Mark task as failed
        task.status = TaskStatus.FAILED
        task.completed_at = datetime.now(timezone.utc)
        task.error_message = str(e)
        db.commit()
        
        # Send error result back to main process
        result_queue.put({
            'task_id': task_id,
            'worker_id': worker_id,
            'error': str(e),
            'status': 'failed'
        })
    
    def _monitor_loop(self):
        """Monitor loop that runs in a separate process."""
        import logging
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger("monitor")
        
        logger.info("Monitor process started")
        
        # Create database session for this process
        from app.database import SessionLocal
        db = SessionLocal()
        
        # Create task queue and dependency manager for this process
        from app.workflow.task_queue import TaskQueue
        from app.workflow.dependency_manager import DependencyManager
        dependency_manager = DependencyManager()
        task_queue = TaskQueue(dependency_manager)
        
        try:
            while self.running:
                try:
                    # Process results from workers
                    while not self.result_queue_mp.empty():
                        result_data = self.result_queue_mp.get_nowait()
                        self._handle_worker_result(result_data)
                    
                    # Update ready tasks and distribute to workers
                    self._distribute_tasks()
                    
                    # Log statistics
                    self._log_statistics()
                    
                    time.sleep(self.config.dependency_check_interval)
                    
                except Exception as e:
                    logger.error(f"Monitor loop error: {str(e)}")
                    time.sleep(10)
        finally:
            db.close()
        
        logger.info("Monitor process stopped")
    
    def _handle_worker_result(self, result_data: Dict):
        """Handle result from worker process."""
        task_id = result_data['task_id']
        worker_id = result_data['worker_id']
        status = result_data['status']
        
        if status == 'completed':
            result = result_data['result']
            # Store result in database
            db = next(get_db())
            try:
                from app.database import Task, Result
                task = db.query(Task).filter(Task.id == task_id).first()
                if task:
                    # Create or update result
                    existing_result = db.query(Result).filter(
                        Result.image_id == task.image_id,
                        Result.analysis_name == task.analysis_name
                    ).first()
                    
                    if existing_result:
                        existing_result.document = result
                        existing_result.completed_successfully = True
                        existing_result.completed_at = task.completed_at
                        db.add(existing_result)
                    else:
                        result_obj = Result(
                            image_id=task.image_id,
                            analysis_name=task.analysis_name,
                            document=result,
                            completed_successfully=True,
                            started_at=task.started_at,
                            completed_at=task.completed_at
                        )
                        db.add(result_obj)
                    
                    db.commit()
                    
                    # Update dependency manager
                    self.dependency_manager.mark_task_completed(task.image_id, task.analysis_name)
                    
            finally:
                db.close()
        else:
            # Handle failed task
            error = result_data['error']
            db = next(get_db())
            try:
                from app.database import Task, Result
                task = db.query(Task).filter(Task.id == task_id).first()
                if task:
                    result_obj = Result(
                        image_id=task.image_id,
                        analysis_name=task.analysis_name,
                        document=None,
                        completed_successfully=False,
                        error=error,
                        started_at=task.started_at,
                        completed_at=task.completed_at
                    )
                    db.add(result_obj)
                    db.commit()
            finally:
                db.close()
    
    def _distribute_tasks(self):
        """Distribute ready tasks to worker processes."""
        db = next(get_db())
        try:
            # Create local task queue and dependency manager
            from app.workflow.task_queue import TaskQueue
            from app.workflow.dependency_manager import DependencyManager
            dependency_manager = DependencyManager()
            task_queue = TaskQueue(dependency_manager)
            
            # Update ready tasks
            task_queue.update_ready_tasks(db)
            
            # Get ready tasks and distribute to workers
            from app.database import Task, TaskStatus, ResourceType
            
            # Get CPU ready tasks
            cpu_tasks = db.query(Task).filter(
                Task.status == TaskStatus.PENDING,
                Task.resource_type == ResourceType.CPU
            ).limit(self.config.max_cpu_workers).all()
            
            # Get GPU ready tasks
            gpu_tasks = db.query(Task).filter(
                Task.status == TaskStatus.PENDING,
                Task.resource_type == ResourceType.GPU
            ).limit(self.config.max_gpu_workers).all()
            
            # Distribute CPU tasks
            for task in cpu_tasks:
                task_data = {
                    'task_id': task.id,
                    'image_id': task.image_id,
                    'analysis_name': task.analysis_name
                }
                self.task_queue_mp.put(task_data)
            
            # Distribute GPU tasks
            for task in gpu_tasks:
                task_data = {
                    'task_id': task.id,
                    'image_id': task.image_id,
                    'analysis_name': task.analysis_name
                }
                self.task_queue_mp.put(task_data)
                
        finally:
            db.close()
    
    def _log_statistics(self):
        """Log workflow statistics."""
        db = next(get_db())
        try:
            from app.database import Task, TaskStatus
            
            pending_count = db.query(Task).filter(Task.status == TaskStatus.PENDING).count()
            running_count = db.query(Task).filter(Task.status == TaskStatus.RUNNING).count()
            completed_count = db.query(Task).filter(Task.status == TaskStatus.COMPLETED).count()
            failed_count = db.query(Task).filter(Task.status == TaskStatus.FAILED).count()
            
            logger.info(f"Stats: Pending={pending_count}, Running={running_count}, "
                       f"Completed={completed_count}, Failed={failed_count}")
        finally:
            db.close()
    
    def _register_workers(self, db: Session):
        """Register workers in the database."""
        # Clear existing workers to prevent duplicates
        db.query(Worker).delete()
        db.commit()
        
        # Register CPU workers with consistent IDs
        for i in range(self.config.max_cpu_workers):
            worker = Worker(
                id=f"cpu-worker-{i}",
                worker_type=WorkerType.CPU,
                status=WorkerStatus.IDLE
            )
            db.add(worker)
        
        # Register GPU workers with consistent IDs
        for i in range(self.config.max_gpu_workers):
            worker = Worker(
                id=f"gpu-worker-{i}",
                worker_type=WorkerType.GPU,
                status=WorkerStatus.IDLE
            )
            db.add(worker)
        
        db.commit()
        logger.info(f"Registered {self.config.max_cpu_workers} CPU and {self.config.max_gpu_workers} GPU workers")
    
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
            worker_stats = {
                "total_workers": len(self.worker_processes),
                "cpu_workers": len([p for p in self.worker_processes if "cpu-worker" in p.name]),
                "gpu_workers": len([p for p in self.worker_processes if "gpu-worker" in p.name]),
                "alive_workers": len([p for p in self.worker_processes if p.is_alive()])
            }
            
            # Queue statistics
            queue_stats = {
                "task_queue_size": self.task_queue_mp.qsize() if self.task_queue_mp else 0,
                "result_queue_size": self.result_queue_mp.qsize() if self.result_queue_mp else 0
            }
            
            return {
                "running": self.running,
                "tasks": task_stats,
                "workers": worker_stats,
                "queue": queue_stats,
                "dependencies": {
                    "total_analyses": len(self.dependency_manager.dependency_map),
                    "total_dependencies": sum(len(deps) for deps in self.dependency_manager.dependency_map.values())
                }
            }
        finally:
            db.close()
    
    def add_analysis(self, name: str, input_schema: Dict[str, Any], 
                    output_schema: Dict[str, Any], dependencies: List[str] = None):
        """Add a new analysis type to the workflow."""
        db = next(get_db())
        try:
            from app.database import Analysis, AnalysisDependency
            
            # Create analysis record
            analysis = Analysis(
                name=name,
                input_schema=input_schema,
                output_schema=output_schema,
                enabled=True
            )
            db.add(analysis)
            
            # Add dependencies if specified
            if dependencies:
                for dep_name in dependencies:
                    dependency = AnalysisDependency(
                        dependent_name=name,
                        dependency_name=dep_name
                    )
                    db.add(dependency)
            
            db.commit()
            logger.info(f"Added analysis: {name}")
            
            # Rebuild dependency graph
            self.dependency_manager.build_dependency_graph(db)
            
        except Exception as e:
            db.rollback()
            logger.error(f"Failed to add analysis {name}: {str(e)}")
            raise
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
            
            # Build status dictionary
            status = {}
            for task in tasks:
                status[task.analysis_name] = {
                    "task_status": task.status.value,
                    "task_id": task.id,
                    "worker_id": task.worker_id,
                    "created_at": task.created_at.isoformat() if task.created_at else None,
                    "started_at": task.started_at.isoformat() if task.started_at else None,
                    "completed_at": task.completed_at.isoformat() if task.completed_at else None,
                    "error": task.error_message
                }
            
            # Add result information
            for result in results:
                if result.analysis_name in status:
                    status[result.analysis_name]["result"] = {
                        "completed_successfully": result.completed_successfully,
                        "started_at": result.started_at.isoformat() if result.started_at else None,
                        "completed_at": result.completed_at.isoformat() if result.completed_at else None,
                        "error": result.error
                    }
            
            return {
                "image_id": image_id,
                "analyses": status
            }
        finally:
            db.close()
    
    def regenerate_tasks(self) -> Dict[str, Any]:
        """Regenerate all tasks for all images."""
        db = next(get_db())
        try:
            from app.database import Task, Image
            
            # Delete all existing tasks
            deleted_count = db.query(Task).delete()
            
            # Get all images
            images = db.query(Image).all()
            
            # Generate new tasks for each image
            tasks_created = 0
            for image in images:
                created = self.task_queue.generate_missing_tasks(db, image_id=image.id)
                tasks_created += created
            
            db.commit()
            
            return {
                "deleted_tasks": deleted_count,
                "created_tasks": tasks_created,
                "total_images": len(images)
            }
        except Exception as e:
            db.rollback()
            logger.error(f"Failed to regenerate tasks: {str(e)}")
            raise
        finally:
            db.close() 