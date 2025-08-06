import logging
import concurrent.futures
import importlib
import os
import threading
import time
import signal
import atexit
from typing import Dict, Any

from sqlalchemy.orm import Session
from app.database import get_db, Task, TaskStatus, Result
from app.workflow.analysis_executor import AnalysisExecutor
from app.workflow.dependency_manager import DependencyManager
from app.workflow.task_queue import TaskQueue
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Background worker helper (executed in separate process)
# ---------------------------------------------------------------------------

def _run_analysis(analysis_name: str, inputs: dict):
    """Import the analyser module and run analyse_image.

    This function is picklable and executed inside a *separate process* via
    `concurrent.futures.ProcessPoolExecutor`. It must therefore avoid any
    non-picklable state (e.g. DB sessions).
    """
    module_path = f"app.analyses.{analysis_name}.analyser"
    module = importlib.import_module(module_path)
    if not hasattr(module, "analyse_image"):
        raise RuntimeError(f"analyse_image not found in {module_path}")
    return module.analyse_image(inputs)

class TaskProcessor:
    """Simple task processor that runs in the main thread.
    Uses a shared DependencyManager so the graph is built **only once** per
    application run, regardless of how many TaskProcessor instances are
    created (e.g. on every `/queue` request).
    """

    # Shared resources (class-level singletons)
    _dependency_manager = DependencyManager()
    _graph_built = False
    _executor: concurrent.futures.ProcessPoolExecutor | None = None
    _bg_thread: threading.Thread | None = None
    _stop_event: threading.Event | None = None
    _futures: dict = {}
    _shutdown_registered = False

    def __init__(self):
        # Reuse the shared manager/graph
        self.dependency_manager = TaskProcessor._dependency_manager
        self.task_queue = TaskQueue(self.dependency_manager)
        self.analysis_executor = AnalysisExecutor(self.dependency_manager)

        # Ensure background processing infrastructure is running
        self._ensure_background_workers()

        # Build the dependency graph only the first time a TaskProcessor is
        # instantiated. Subsequent instances skip this step, preventing the
        # repeated log entries you observed.
        if not TaskProcessor._graph_built:
            db = next(get_db())
            try:
                self.dependency_manager.build_dependency_graph(db)
                TaskProcessor._graph_built = True
            finally:
                db.close()
    
    def process_pending_tasks(self, db: Session) -> Dict[str, Any]:
        """Process tasks until no READY tasks remain.

        The function repeatedly:
        1. Marks PENDING tasks whose dependencies are satisfied as READY.
        2. Dispatches READY tasks to background workers.
        3. Returns current queue status.
        """
        # Promote PENDING → READY where possible
        self.task_queue.update_ready_tasks(db)

        # Dispatch any READY tasks to background workers (non-blocking)
        self._dispatch_ready_tasks(db)

        return {
            "queued": db.query(Task).filter(Task.status == TaskStatus.READY).count(),
            "running": db.query(Task).filter(Task.status == TaskStatus.RUNNING).count(),
            "pending": db.query(Task).filter(Task.status == TaskStatus.PENDING).count(),
        }

    # ------------------------------------------------------------------
    # Background execution infrastructure
    # ------------------------------------------------------------------
    def _ensure_background_workers(self):
        """Start the executor and dispatcher thread on first use."""
        if TaskProcessor._executor is None:
            
            # Use workflow configuration for max workers
            # Don't exceed the total number of cores
            from app.workflow.config import WorkflowConfig
            config = WorkflowConfig()
            cpu_cores = os.cpu_count() or 2
            max_workers = min(config.max_cpu_workers, cpu_cores // 2)
            
            TaskProcessor._executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=None,  # Use default multiprocessing context
            )
            TaskProcessor._stop_event = threading.Event()
            TaskProcessor._bg_thread = threading.Thread(
                target=self._background_loop, daemon=True
            )
            TaskProcessor._bg_thread.start()
            
            # Register shutdown handlers
            if not TaskProcessor._shutdown_registered:
                atexit.register(self._shutdown)
                signal.signal(signal.SIGINT, self._signal_handler)
                signal.signal(signal.SIGTERM, self._signal_handler)
                TaskProcessor._shutdown_registered = True

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        self._shutdown()
        # Re-raise the signal to allow normal shutdown
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    def _shutdown(self):
        """Gracefully shutdown background workers."""
        if TaskProcessor._stop_event:
            TaskProcessor._stop_event.set()
        
        if TaskProcessor._bg_thread and TaskProcessor._bg_thread.is_alive():
            TaskProcessor._bg_thread.join(timeout=5.0)
            if TaskProcessor._bg_thread.is_alive():
                logger.warning("Background thread did not stop gracefully")
        
        if TaskProcessor._executor:
            # Cancel all pending futures
            for fut in list(TaskProcessor._futures.keys()):
                if not fut.done():
                    fut.cancel()
            
            # Shutdown executor gracefully
            TaskProcessor._executor.shutdown(wait=True)
            TaskProcessor._executor = None
            TaskProcessor._futures.clear()

    def _dispatch_ready_tasks(self, db: Session):
        """Dispatch READY tasks to background workers."""
        # Check capacity
        max_parallel = TaskProcessor._executor._max_workers  # type: ignore[attr-defined]
        running = db.query(Task).filter(Task.status == TaskStatus.RUNNING).count()
        capacity = max(0, max_parallel - running)
        
        if capacity == 0:
            return  # pool saturated
        
        ready_tasks = (
            db.query(Task)
            .filter(Task.status == TaskStatus.READY)
            .limit(capacity)
            .all()
        )
        
        for task in ready_tasks:
            # Check if we already have a future for this task
            existing_future = None
            for fut, (img_id, analysis_name, task_id) in TaskProcessor._futures.items():
                if task_id == task.id:
                    existing_future = fut
                    break
            
            if existing_future and not existing_future.done():
                continue  # Task already running
            
            # Get inputs for this task
            inputs = self.analysis_executor.get_task_inputs(db, task)
            if inputs is None:
                logger.error(f"Could not get inputs for task {task.id}")
                continue
            
            try:
                # Mark task as RUNNING
                task.status = TaskStatus.RUNNING
                task.started_at = datetime.now(timezone.utc)
                db.add(task)
                db.commit()
                
                # Submit to executor
                future = TaskProcessor._executor.submit(_run_analysis, task.analysis_name, inputs)
                TaskProcessor._futures[future] = (task.image_id, task.analysis_name, task.id)
                
            except Exception as e:
                db.rollback()
                logger.error(f"Failed to dispatch task {task.id}: {e}")
                continue

    def _background_loop(self):
        """Monitor futures, update database when completed."""
        while not TaskProcessor._stop_event.is_set():
            try:
                done = [f for f in list(TaskProcessor._futures.keys()) if f.done()]
                if not done:
                    time.sleep(0.5)
                    continue
                
                # Process each completed future separately to avoid long transactions
                for fut in done:
                    image_id, analysis_name, task_id = TaskProcessor._futures.pop(fut)
                    self._process_completed_future(fut, image_id, analysis_name, task_id)
            except Exception as e:
                logger.error(f"Error in background loop: {e}")
                time.sleep(1.0)  # Wait before retrying
        
        # Cleanup executor on exit
        if TaskProcessor._executor:
            TaskProcessor._executor.shutdown(wait=True)

    def _process_completed_future(self, fut, image_id: str, analysis_name: str, task_id: int):
        """Process a single completed future with retry logic."""
        from app.database import get_db_with_retry
        import sqlalchemy.exc
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                db = get_db_with_retry(max_retries=1, delay=0.5)
                try:
                    task = db.query(Task).filter(Task.id == task_id).first()
                    if task is None:
                        return
                    
                    now = datetime.now(timezone.utc)
                    try:
                        result = fut.result()
                        task.status = TaskStatus.COMPLETED
                        task.completed_at = now
                        db.add(task)
                        self._save_result(db, task, result_document=result, completed_at=now, success=True)
                        self.dependency_manager.mark_task_completed(image_id, analysis_name)
                    except Exception as e:
                        task.status = TaskStatus.FAILED
                        task.completed_at = now
                        task.error_message = str(e)
                        db.add(task)
                        self._save_result(db, task, result_document=str(e), completed_at=now, success=False, error=str(e))
                    
                    db.commit()
                    break  # Success, exit retry loop
                    
                except sqlalchemy.exc.OperationalError as e:
                    if "database is locked" in str(e) and attempt < max_retries - 1:
                        db.rollback()
                        time.sleep(0.5 * (2 ** attempt))  # Exponential backoff
                        continue
                    else:
                        db.rollback()
                        raise e
                finally:
                    db.close()
                    
            except Exception as e:
                if attempt == max_retries - 1:
                    # Log the final failure
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.error(f"Failed to process completed future after {max_retries} attempts: {e}")
                else:
                    time.sleep(0.5 * (2 ** attempt))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _save_result(
        self,
        db: Session,
        task: Task,
        *,
        result_document: Any,
        completed_at: datetime,
        success: bool,
        error: str | None = None,
    ) -> None:
        """Insert or update a Result row corresponding to `task`."""
        existing = (
            db.query(Result)
            .filter(Result.image_id == task.image_id, Result.analysis_name == task.analysis_name)
            .first()
        )
        if existing:
            existing.document = None if error else result_document
            existing.completed_successfully = success
            existing.error = error
            existing.completed_at = completed_at
            db.add(existing)
        else:
            db.add(
                Result(
                    image_id=task.image_id,
                    analysis_name=task.analysis_name,
                    document=None if error else result_document,
                    completed_successfully=success,
                    error=error,
                    started_at=task.started_at or completed_at,
                    completed_at=completed_at,
                )
            )
        # Flush but don't commit – caller commits/rollbacks around this function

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