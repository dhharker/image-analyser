import logging
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Dict, Any, List

from sqlalchemy.orm import Session

from app.workflow.config import WorkflowConfig
from app.workflow.dependency_manager import DependencyManager
from app.workflow.task_queue import TaskQueue
from app.workflow.analysis_executor import AnalysisExecutor
from app.database import (
    get_db,
    TaskStatus,
    WorkerStatus,
    WorkerType,
    Worker,
    Task,
    Result,
)

logger = logging.getLogger(__name__)


class WorkflowManager:
    """Simplified workflow manager that executes tasks in-thread (no multiprocessing)."""

    def __init__(self, config_path: str = "config/workflow.yaml") -> None:
        # Core components
        self.config = WorkflowConfig(config_path)
        self.dependency_manager = DependencyManager()
        self.task_queue = TaskQueue(self.dependency_manager)
        self.analysis_executor = AnalysisExecutor(self.dependency_manager)

        # Runtime state
        self.running: bool = False
        self.monitor_thread: threading.Thread | None = None

        # Placeholder pool for backward-compatibility with older tests/code
        # Using SimpleNamespace allows dynamic attribute assignment in tests
        self.worker_pool = SimpleNamespace()

    # ---------------------------------------------------------------------
    # Public lifecycle methods
    # ---------------------------------------------------------------------

    def start(self) -> None:
        """Start the workflow engine in a background thread."""
        if self.running:
            logger.warning("Workflow engine is already running")
            return

        logger.info("Starting workflow engine (in-thread execution)…")
        self._initialise_database()

        # Perform startup bookkeeping using a dedicated DB session
        db = next(get_db())
        try:
            self._initialise_workflow_state(db)
        finally:
            db.close()

        # Kick-off monitor loop in a separate daemon thread so that `start()`
        # returns immediately while actual task execution happens in-thread.
        self.running = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="workflow-monitor",
            daemon=True,
        )
        self.monitor_thread.start()
        logger.info("Workflow engine started")

    def stop(self) -> None:
        """Stop the workflow engine and wait for the background thread."""
        if not self.running:
            logger.warning("Workflow engine is not running")
            return

        logger.info("Stopping workflow engine…")
        self.running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
            self.monitor_thread = None
        logger.info("Workflow engine stopped")

    # ---------------------------------------------------------------------
    # Public helper APIs (status & management)
    # ---------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Return a high-level snapshot of engine, task and worker state."""
        db = next(get_db())
        try:
            task_stats = {
                "pending": db.query(Task).filter(Task.status == TaskStatus.PENDING).count(),
                "running": db.query(Task).filter(Task.status == TaskStatus.RUNNING).count(),
                "completed": db.query(Task).filter(Task.status == TaskStatus.COMPLETED).count(),
                "failed": db.query(Task).filter(Task.status == TaskStatus.FAILED).count(),
            }

            worker_stats = {
                "total_workers": 1,
                "alive_workers": 1 if self.running else 0,
            }

            queue_stats = {
                "task_queue_size": task_stats["pending"],
            }

            return {
                "running": self.running,
                "tasks": task_stats,
                "workers": worker_stats,
                "queue": queue_stats,
                "dependencies": {
                    "total_analyses": len(self.dependency_manager.dependency_map),
                    "total_dependencies": sum(len(v) for v in self.dependency_manager.dependency_map.values()),
                },
            }
        finally:
            db.close()

    def add_analysis(
        self,
        name: str,
        input_schema: Dict[str, Any],
        output_schema: Dict[str, Any],
        dependencies: List[str] | None = None,
    ) -> None:
        """Dynamically add a new analysis definition to the system."""
        db = next(get_db())
        try:
            from app.database import Analysis, AnalysisDependency

            analysis = Analysis(
                name=name,
                input_schema=input_schema,
                output_schema=output_schema,
                enabled=True,
            )
            db.add(analysis)

            if dependencies:
                for dep_name in dependencies:
                    db.add(
                        AnalysisDependency(
                            dependent_name=name,
                            dependency_name=dep_name,
                        )
                    )

            db.commit()
            logger.info("Added analysis: %s", name)

            # Rebuild dependency graph so that future tasks are aware of the new analysis
            self.dependency_manager.build_dependency_graph(db)

        except Exception:
            db.rollback()
            logger.exception("Failed to add analysis %s", name)
            raise
        finally:
            db.close()

    def get_analysis_status(self, image_id: str) -> Dict[str, Any]:
        """Return per-analysis task/result information for a given image."""
        db = next(get_db())
        try:
            from app.database import Result

            # Fetch tasks & results for this image
            tasks = {
                (t.analysis_name): t for t in db.query(Task).filter(Task.image_id == image_id).all()
            }
            results = {
                (r.analysis_name): r for r in db.query(Result).filter(Result.image_id == image_id).all()
            }

            status: Dict[str, Any] = {}
            for analysis_name, task in tasks.items():
                task_info = {
                    "task_status": task.status.value,
                    "task_id": task.id,
                    "worker_id": task.worker_id,
                    "created_at": task.created_at.isoformat() if task.created_at else None,
                    "started_at": task.started_at.isoformat() if task.started_at else None,
                    "completed_at": task.completed_at.isoformat() if task.completed_at else None,
                    "error": task.error_message,
                }

                if analysis_name in results:
                    res = results[analysis_name]
                    task_info["result"] = {
                        "completed_successfully": res.completed_successfully,
                        "started_at": res.started_at.isoformat() if res.started_at else None,
                        "completed_at": res.completed_at.isoformat() if res.completed_at else None,
                        "error": res.error,
                    }

                status[analysis_name] = task_info

            return {"image_id": image_id, "analyses": status}
        finally:
            db.close()

    def regenerate_tasks(self) -> Dict[str, Any]:
        """Delete all tasks and recreate them for every image."""
        db = next(get_db())
        try:
            from app.database import Image

            deleted = db.query(Task).delete()
            images = db.query(Image).all()
            created = 0
            for image in images:
                created += self.task_queue.generate_missing_tasks(db, image_id=image.id)

            db.commit()
            return {"deleted_tasks": deleted, "created_tasks": created, "total_images": len(images)}
        except Exception:
            db.rollback()
            logger.exception("Failed to regenerate tasks")
            raise
        finally:
            db.close()

    # ------------------------------------------------------------------
    # Internal helper methods
    # ------------------------------------------------------------------

    def _initialise_database(self) -> None:
        from app.database import Base, engine

        Base.metadata.create_all(bind=engine)

    def _initialise_workflow_state(self, db: Session) -> None:
        """Prepare graphs, tasks and register a logical worker."""
        # Build dependency graph & run sanity checks
        self.dependency_manager.build_dependency_graph(db)
        cycles = self.dependency_manager.detect_circular_dependencies()
        if cycles:
            raise ValueError(f"Circular dependencies detected: {cycles}")

        # Reset/prepare tasks
        self.task_queue.recover_running_tasks(db)
        self.task_queue.generate_missing_tasks(db)
        self.task_queue.update_ready_tasks(db)

        # Register a single logical worker for observability purposes
        self._register_worker(db)

    # --------------------------- Execution loop ------------------------

    def _monitor_loop(self) -> None:  # runs in background thread
        logger.info("Monitor loop started")
        
        # Wait for cache clearing to complete before processing tasks
        cache_clearing_wait_time = 0
        max_wait_time = 30  # Maximum 30 seconds to wait
        
        while self.running and cache_clearing_wait_time < max_wait_time:
            try:
                # Check if cache clearing is complete by testing write access
                from app.analyses.semantic_categorizer.analyser import verify_cache_clearing_complete
                if verify_cache_clearing_complete():
                    logger.info("Cache clearing verified - starting task processing")
                    break
                else:
                    logger.info(f"Waiting for cache clearing to complete... ({cache_clearing_wait_time}s)")
                    time.sleep(1)
                    cache_clearing_wait_time += 1
            except Exception as e:
                logger.warning(f"Error checking cache clearing status: {e}")
                time.sleep(1)
                cache_clearing_wait_time += 1
        
        if cache_clearing_wait_time >= max_wait_time:
            logger.warning("Cache clearing timeout - proceeding with task processing anyway")
        
        while self.running:
            db = next(get_db())
            try:
                self._process_ready_tasks(db)
            except Exception:
                logger.exception("Error in monitor loop")
            finally:
                db.close()

            time.sleep(self.config.dependency_check_interval)
        logger.info("Monitor loop stopped")

    def _process_ready_tasks(self, db: Session) -> None:
        """Find ready tasks and execute them synchronously (in-thread)."""
        self.task_queue.update_ready_tasks(db)

        # Only handle tasks that have been marked READY by TaskQueue
        ready_tasks: List[Task] = db.query(Task).filter(Task.status == TaskStatus.READY).all()

        for task in ready_tasks:
            if not self.dependency_manager.is_task_ready(task.image_id, task.analysis_name, db):
                continue
            self._execute_task(task, db)

    def _execute_task(self, task: Task, db: Session) -> None:
        """Execute a single task and handle bookkeeping."""
        logger.debug("Executing task %s (%s)" % (task.id, task.analysis_name))
        try:
            # Mark as running
            task.status = TaskStatus.RUNNING
            task.started_at = datetime.now(timezone.utc)
            task.worker_id = "thread-worker-0"
            db.add(task)
            db.commit()

            # Perform the actual analysis
            result_document = self.analysis_executor.execute_task(task, db)

            # Persist result & task completion
            now = datetime.now(timezone.utc)
            self._save_result(db, task, result_document, now, success=True)

            # Notify dependency manager
            self.dependency_manager.mark_task_completed(task.image_id, task.analysis_name)
        except Exception as exc:
            logger.error("Task %s failed: %s", task.id, exc)
            db.rollback()
            now = datetime.now(timezone.utc)
            self._save_result(db, task, str(exc), now, success=False, error=str(exc))
        finally:
            db.commit()

    def _save_result(
        self,
        db: Session,
        task: Task,
        document: Any,
        completed_at: datetime,
        *,
        success: bool,
        error: str | None = None,
    ) -> None:
        """Persist a Result row and update the Task row."""
        # Update task row first
        task.status = TaskStatus.COMPLETED if success else TaskStatus.FAILED
        task.completed_at = completed_at
        if error:
            task.error_message = error
        db.add(task)

        # Upsert result row
        existing_result: Result | None = (
            db.query(Result)
            .filter(Result.image_id == task.image_id, Result.analysis_name == task.analysis_name)
            .first()
        )
        if existing_result:
            existing_result.document = None if error else document
            existing_result.completed_successfully = success
            existing_result.error = error
            existing_result.completed_at = completed_at
            db.add(existing_result)
        else:
            db.add(
                Result(
                    image_id=task.image_id,
                    analysis_name=task.analysis_name,
                    document=None if error else document,
                    completed_successfully=success,
                    error=error,
                    started_at=task.started_at or completed_at,
                    completed_at=completed_at,
                )
            )

    # --------------------------- Worker bookkeeping --------------------

    def _register_worker(self, db: Session) -> None:
        """Create a single logical 'thread worker' entry for observability."""
        # Remove any existing thread workers to avoid duplicates
        db.query(Worker).filter(Worker.id == "thread-worker-0").delete()
        db.commit()

        db.add(
            Worker(
                id="thread-worker-0",
                worker_type=WorkerType.CPU,
                status=WorkerStatus.IDLE,
            )
        )
        db.commit()
