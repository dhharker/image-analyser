import threading
import time
from typing import Optional, Dict
from sqlalchemy.orm import Session
from app.database import Worker, WorkerStatus, WorkerType, Task, TaskStatus, ResourceType, get_db, SessionLocal
from app.workflow.task_queue import TaskQueue
from app.workflow.analysis_executor import AnalysisExecutor
from app.workflow.dependency_manager import DependencyManager
import logging

logger = logging.getLogger(__name__)

class WorkerProcess:
    """A worker process that executes tasks."""
    
    def __init__(self, worker_id: str, worker_type: WorkerType, task_queue: TaskQueue, 
                 analysis_executor: AnalysisExecutor, config):
        self.worker_id = worker_id
        self.worker_type = worker_type
        self.task_queue = task_queue
        self.analysis_executor = analysis_executor
        self.config = config
        self.running = False
        self.current_task: Optional[Task] = None
        self.thread: Optional[threading.Thread] = None
        self.db_session: Optional[Session] = None
        self._task_lock = threading.Lock()
        
    def start(self):
        """Start the worker process."""
        if self.running:
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._work_loop, daemon=True)
        self.thread.start()
        logger.info(f"Worker {self.worker_id} ({self.worker_type.value}) started")
    
    def stop(self):
        """Stop the worker process."""
        self.running = False
        if self.thread:
            self.thread.join()
        if self.db_session:
            self.db_session.close()
        logger.info(f"Worker {self.worker_id} stopped")
    
    def _get_db_session(self) -> Session:
        """Get a database session for this worker thread."""
        if self.db_session is None:
            self.db_session = SessionLocal()
        return self.db_session
    
    def _work_loop(self):
        """Main work loop for the worker."""
        while self.running:
            try:
                # Get next task
                resource_type = ResourceType.CPU if self.worker_type == WorkerType.CPU else ResourceType.GPU
                db = self._get_db_session()
                
                try:
                    task = self.task_queue.get_next_task(resource_type, db)
                    if task:
                        self._execute_task(task)
                    else:
                        # No tasks available, try to update ready tasks
                        self.task_queue.update_ready_tasks(db)
                        # Check again after update
                        task = self.task_queue.get_next_task(resource_type, db)
                        if task:
                            self._execute_task(task)
                        else:
                            # Still no tasks, sleep briefly
                            time.sleep(1)
                except Exception as e:
                    logger.error(f"Worker {self.worker_id} error: {str(e)}")
                    # Rollback any pending transaction
                    try:
                        db.rollback()
                    except:
                        pass
                    time.sleep(5)  # Wait before retrying
            except Exception as e:
                logger.error(f"Worker {self.worker_id} critical error: {str(e)}")
                time.sleep(5)  # Wait before retrying
    
    def _execute_task(self, task: Task):
        """Execute a single task."""
        with self._task_lock:
            db = self._get_db_session()
            try:
                # Mark task as running
                self.current_task = task
                self.task_queue.mark_task_running(task.id, self.worker_id, db)
                
                # Update worker status
                self._update_worker_status(WorkerStatus.ACTIVE, task.id, db)
                
                # Execute the task
                result = self.analysis_executor.execute_task(task, db)
                
                # Mark task as completed
                self.task_queue.mark_task_completed(task.id, result, db)
                
                # Update worker status
                self._update_worker_status(WorkerStatus.IDLE, None, db)
                
                logger.info(f"Worker {self.worker_id} completed task {task.id}")
                
            except Exception as e:
                logger.error(f"Worker {self.worker_id} failed task {task.id}: {str(e)}")
                
                # Mark task as failed
                self.task_queue.mark_task_failed(task.id, str(e), db)
                
                # Update worker status
                self._update_worker_status(WorkerStatus.IDLE, None, db)
                
            finally:
                self.current_task = None
    
    def _update_worker_status(self, status: WorkerStatus, current_task_id: Optional[int], db: Session):
        """Update worker status in database."""
        try:
            from datetime import datetime, timezone
            
            worker = db.query(Worker).filter(Worker.id == self.worker_id).first()
            if worker:
                worker.status = status
                worker.last_heartbeat = datetime.now(timezone.utc)
                worker.current_task_id = current_task_id
                db.add(worker)
                db.commit()
        except Exception as e:
            logger.error(f"Failed to update worker status: {str(e)}")
            try:
                db.rollback()
            except:
                pass

class WorkerPool:
    """Manages a pool of worker processes."""
    
    def __init__(self, task_queue: TaskQueue, analysis_executor: AnalysisExecutor, config):
        self.task_queue = task_queue
        self.analysis_executor = analysis_executor
        self.config = config
        self.workers: Dict[str, WorkerProcess] = {}
        self.running = False
        self._pool_lock = threading.Lock()
        
    def start(self):
        """Start the worker pool."""
        with self._pool_lock:
            if self.running:
                logger.warning("Worker pool is already running")
                return
            
            self.running = True
            
            # Start CPU workers with consistent IDs
            for i in range(self.config.max_cpu_workers):
                worker_id = f"cpu-worker-{i}"
                worker = WorkerProcess(worker_id, WorkerType.CPU, self.task_queue, 
                                    self.analysis_executor, self.config)
                worker.start()
                self.workers[worker_id] = worker
            
            # Start GPU workers with consistent IDs
            for i in range(self.config.max_gpu_workers):
                worker_id = f"gpu-worker-{i}"
                worker = WorkerProcess(worker_id, WorkerType.GPU, self.task_queue, 
                                    self.analysis_executor, self.config)
                worker.start()
                self.workers[worker_id] = worker
            
            logger.info(f"Worker pool started: {self.config.max_cpu_workers} CPU, {self.config.max_gpu_workers} GPU workers")
    
    def stop(self):
        """Stop the worker pool."""
        with self._pool_lock:
            if not self.running:
                logger.warning("Worker pool is not running")
                return
            
            self.running = False
            
            # Stop all workers
            for worker in self.workers.values():
                worker.stop()
            
            self.workers.clear()
            logger.info("Worker pool stopped")
    
    def get_worker_stats(self) -> Dict[str, any]:
        """Get statistics about workers."""
        stats = {
            "total_workers": len(self.workers),
            "cpu_workers": len([w for w in self.workers.values() if w.worker_type == WorkerType.CPU]),
            "gpu_workers": len([w for w in self.workers.values() if w.worker_type == WorkerType.GPU]),
            "running_tasks": len([w for w in self.workers.values() if w.current_task is not None])
        }
        return stats
    
    def cleanup_dead_workers(self, db: Session):
        """Clean up workers that haven't sent heartbeats."""
        from datetime import datetime, timezone, timedelta
        
        timeout = timedelta(seconds=self.config.worker_heartbeat_interval * 2)
        cutoff_time = datetime.now(timezone.utc) - timeout
        
        dead_workers = db.query(Worker).filter(
            Worker.last_heartbeat < cutoff_time,
            Worker.status != WorkerStatus.OFFLINE
        ).all()
        
        for worker in dead_workers:
            worker.status = WorkerStatus.OFFLINE
            db.add(worker)
            
            # Reset any tasks assigned to dead workers
            if worker.current_task_id:
                task = db.query(Task).filter(Task.id == worker.current_task_id).first()
                if task and task.status == TaskStatus.RUNNING:
                    task.status = TaskStatus.PENDING
                    task.worker_id = None
                    task.started_at = None
                    db.add(task)
        
        db.commit()
        
        if dead_workers:
            logger.warning(f"Cleaned up {len(dead_workers)} dead workers") 