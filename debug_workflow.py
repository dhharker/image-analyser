#!/usr/bin/env python3
"""
Debug script to investigate workflow issues.
"""

import sqlite3
from app.database import get_db, Task, TaskStatus, Result
from app.workflow.dependency_manager import DependencyManager

def check_task_status():
    """Check the current status of tasks."""
    db = next(get_db())
    
    try:
        # Check all tasks
        tasks = db.query(Task).all()
        print(f"Total tasks: {len(tasks)}")
        
        for task in tasks:
            print(f"Task {task.id}: {task.analysis_name} - {task.status}")
        
        # Check results
        results = db.query(Result).all()
        print(f"Total results: {len(results)}")
        
        for result in results:
            print(f"Result: {result.analysis_name} - {result.completed_successfully}")
        
        # Check dependency manager
        dep_manager = DependencyManager()
        dep_manager.build_dependency_graph(db)
        
        print(f"Dependencies for brightness: {dep_manager.get_dependencies('brightness')}")
        print(f"Dependents for colors: {dep_manager.get_dependents('colors')}")
        
        # Check if brightness tasks should be ready
        brightness_tasks = db.query(Task).filter(Task.analysis_name == 'brightness').all()
        print(f"Brightness tasks: {len(brightness_tasks)}")
        
        for task in brightness_tasks:
            is_ready = dep_manager.is_task_ready(task.image_id, task.analysis_name, db)
            print(f"Brightness task {task.id} ready: {is_ready}")
            
            # Check if colors result exists
            colors_result = db.query(Result).filter(
                Result.image_id == task.image_id,
                Result.analysis_name == 'colors',
                Result.completed_successfully == True
            ).first()
            
            print(f"  Colors result exists: {colors_result is not None}")
            
    finally:
        db.close()

if __name__ == "__main__":
    check_task_status() 