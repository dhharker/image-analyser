"""
Worker module stub for backward compatibility with tests.

The current implementation uses in-thread execution rather than separate worker processes,
but some tests still expect this module to exist.
"""

import logging
from typing import Dict, Any, Optional
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class WorkerProcess:
    """Stub worker process class for backward compatibility."""
    
    def __init__(self, worker_id: str, worker_type: str = "cpu"):
        self.worker_id = worker_id
        self.worker_type = worker_type
        self.running = False
        self.last_heartbeat = datetime.now(timezone.utc)
    
    def start(self):
        """Start the worker process (stub)."""
        self.running = True
        logger.info(f"Worker {self.worker_id} started")
    
    def stop(self):
        """Stop the worker process (stub)."""
        self.running = False
        logger.info(f"Worker {self.worker_id} stopped")
    
    def execute_task(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a task (stub)."""
        logger.info(f"Worker {self.worker_id} executing task")
        return {"status": "completed", "result": "stub_result"}


class WorkerPool:
    """Stub worker pool class for backward compatibility."""
    
    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self.workers = []
        self.running = False
    
    def start(self):
        """Start the worker pool (stub)."""
        self.running = True
        logger.info("Worker pool started")
    
    def stop(self):
        """Stop the worker pool (stub)."""
        self.running = False
        logger.info("Worker pool stopped")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get worker pool statistics (stub)."""
        return {
            "total_workers": len(self.workers),
            "running_workers": len([w for w in self.workers if w.running]),
            "pool_running": self.running
        } 