from typing import Dict, List, Set, Tuple, Optional
from sqlalchemy.orm import Session
from app.database import Analysis, AnalysisDependency, Task, TaskStatus, Result
import logging

logger = logging.getLogger(__name__)

class DependencyManager:
    """Manages analysis dependencies and task readiness."""
    
    def __init__(self):
        self.dependency_map: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
        self.reverse_map: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
        self.task_status: Dict[Tuple[str, str, str], TaskStatus] = {}
        self.ready_queue: Set[Tuple[str, str, str]] = set()
        
    def build_dependency_graph(self, db: Session):
        """Build the dependency graph from database."""
        logger.info("Building dependency graph...")
        
        # Clear existing maps
        self.dependency_map.clear()
        self.reverse_map.clear()
        
        # Load all analyses
        analyses = db.query(Analysis).filter(Analysis.enabled == True).all()
        
        # Initialize maps
        for analysis in analyses:
            key = (analysis.name, analysis.version)
            self.dependency_map[key] = []
            self.reverse_map[key] = []
        
        # Load dependencies
        dependencies = db.query(AnalysisDependency).all()
        for dep in dependencies:
            dependent_key = (dep.dependent_name, dep.dependent_version)
            dependency_key = (dep.dependency_name, dep.dependency_version)
            
            # Add to dependency map
            if dependent_key in self.dependency_map:
                self.dependency_map[dependent_key].append(dependency_key)
            
            # Add to reverse map
            if dependency_key in self.reverse_map:
                self.reverse_map[dependency_key].append(dependent_key)
        
        logger.info(f"Dependency graph built: {len(self.dependency_map)} analyses, {len(dependencies)} dependencies")
    
    def get_dependencies(self, analysis_name: str, analysis_version: str) -> List[Tuple[str, str]]:
        """Get dependencies for an analysis."""
        key = (analysis_name, analysis_version)
        return self.dependency_map.get(key, [])
    
    def get_dependents(self, analysis_name: str, analysis_version: str) -> List[Tuple[str, str]]:
        """Get dependents for an analysis."""
        key = (analysis_name, analysis_version)
        return self.reverse_map.get(key, [])
    
    def is_task_ready(self, image_id: str, analysis_name: str, analysis_version: str, db: Session) -> bool:
        """Check if a task is ready to run (all dependencies completed)."""
        dependencies = self.get_dependencies(analysis_name, analysis_version)
        
        # If no dependencies, task is ready
        if not dependencies:
            return True
        
        # Check if all dependencies are completed
        for dep_name, dep_version in dependencies:
            result = db.query(Result).filter(
                Result.image_id == image_id,
                Result.analysis_name == dep_name,
                Result.analysis_version == dep_version,
                Result.completed_successfully == True
            ).first()
            
            if not result:
                return False
        
        return True
    
    def mark_task_completed(self, image_id: str, analysis_name: str, analysis_version: str):
        """Mark a task as completed and update dependent tasks."""
        task_key = (image_id, analysis_name, analysis_version)
        self.task_status[task_key] = TaskStatus.COMPLETED
        
        # Check dependents
        dependents = self.get_dependents(analysis_name, analysis_version)
        for dep_name, dep_version in dependents:
            dependent_key = (image_id, dep_name, dep_version)
            if dependent_key in self.task_status:
                # Recalculate readiness for dependent
                # This will be checked when the task is next evaluated
                pass
    
    def get_ready_tasks(self, db: Session) -> List[Tuple[str, str, str]]:
        """Get all tasks that are ready to run."""
        ready_tasks = []
        
        # Get all pending tasks
        pending_tasks = db.query(Task).filter(Task.status == TaskStatus.PENDING).all()
        
        for task in pending_tasks:
            if self.is_task_ready(task.image_id, task.analysis_name, task.analysis_version, db):
                ready_tasks.append((task.image_id, task.analysis_name, task.analysis_version))
        
        return ready_tasks
    
    def update_task_status(self, image_id: str, analysis_name: str, analysis_version: str, status: TaskStatus):
        """Update task status in memory."""
        task_key = (image_id, analysis_name, analysis_version)
        self.task_status[task_key] = status
    
    def get_dependency_inputs(self, image_id: str, analysis_name: str, analysis_version: str, db: Session) -> Dict[str, any]:
        """Get dependency inputs for a task."""
        dependencies = self.get_dependencies(analysis_name, analysis_version)
        inputs = {}
        
        for dep_name, dep_version in dependencies:
            result = db.query(Result).filter(
                Result.image_id == image_id,
                Result.analysis_name == dep_name,
                Result.analysis_version == dep_version,
                Result.completed_successfully == True
            ).first()
            
            if result and result.document:
                inputs[dep_name] = result.document
        
        return inputs
    
    def detect_circular_dependencies(self) -> List[List[Tuple[str, str]]]:
        """Detect circular dependencies in the graph."""
        visited = set()
        rec_stack = set()
        cycles = []
        
        def dfs(node: Tuple[str, str], path: List[Tuple[str, str]]):
            if node in rec_stack:
                # Found a cycle
                cycle_start = path.index(node)
                cycles.append(path[cycle_start:] + [node])
                return
            
            if node in visited:
                return
            
            visited.add(node)
            rec_stack.add(node)
            path.append(node)
            
            for neighbor in self.dependency_map.get(node, []):
                dfs(neighbor, path.copy())
            
            rec_stack.remove(node)
            path.pop()
        
        for node in self.dependency_map:
            if node not in visited:
                dfs(node, [])
        
        return cycles 