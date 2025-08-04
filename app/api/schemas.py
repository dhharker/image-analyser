from fastapi import APIRouter, HTTPException, Depends
from pathlib import Path
import json
import logging
from sqlalchemy.orm import Session
from app.database import get_db, Task, Result, Image
from app.task_processor import TaskProcessor
from app.workflow.dependency_manager import DependencyManager

logger = logging.getLogger(__name__)

router = APIRouter()

@router.get("/{analysis_name}/schema.json")
async def get_analysis_schema(analysis_name: str):
    """
    Get the output schema for a specific analysis.
    
    Args:
        analysis_name: Name of the analysis (e.g., 'colors', 'brightness')
        
    Returns:
        JSON schema for the analysis output
    """
    # Validate analysis name (basic security check)
    if not analysis_name.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=400,
            detail="Invalid analysis name. Only alphanumeric characters, underscores, and hyphens are allowed."
        )
    
    # Look for schema file
    schema_path = Path(f"app/analyses/{analysis_name}/schema.json")
    
    if not schema_path.exists():
        # Try to get schema from analysis metadata
        try:
            from app.analysis_registry import analysis_registry
            analysis_info = analysis_registry.get_analysis_info(analysis_name)
            
            if analysis_info and analysis_info.get("output_schema"):
                return analysis_info["output_schema"]
            else:
                raise HTTPException(
                    status_code=404,
                    detail=f"Schema not found for analysis '{analysis_name}'"
                )
        except Exception as e:
            logger.error(f"Failed to get schema for {analysis_name}: {e}")
            raise HTTPException(
                status_code=404,
                detail=f"Schema not found for analysis '{analysis_name}'"
            )
    
    try:
        with open(schema_path, "r") as f:
            schema = json.load(f)
        return schema
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in schema file for {analysis_name}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Invalid schema format for analysis '{analysis_name}'"
        )
    except Exception as e:
        logger.error(f"Failed to read schema file for {analysis_name}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read schema for analysis '{analysis_name}'"
        )

@router.post("/{analysis_name}/reset")
async def reset_analysis_data(analysis_name: str, confirm: str = None, db: Session = Depends(get_db)):
    """Reset analysis data for a specific analysis type and its dependencies."""
    if confirm != "yes":
        raise HTTPException(
            status_code=400, 
            detail="Must include confirm=yes parameter to confirm reset operation"
        )
    
    # Validate analysis name (basic security check)
    if not analysis_name.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=400,
            detail="Invalid analysis name. Only alphanumeric characters, underscores, and hyphens are allowed."
        )
    
    try:
        # Build dependency graph
        dependency_manager = DependencyManager()
        dependency_manager.build_dependency_graph(db)
        
        # Get all analyses that depend on this analysis (including the analysis itself)
        analyses_to_delete = set([analysis_name])
        analyses_to_delete.update(dependency_manager.get_dependents(analysis_name))
        
        # Count existing data for these analyses
        task_count = db.query(Task).filter(Task.analysis_name.in_(analyses_to_delete)).count()
        result_count = db.query(Result).filter(Result.analysis_name.in_(analyses_to_delete)).count()
        
        logger.info(f"Starting reset for {analysis_name}: {task_count} tasks and {result_count} results to be deleted")
        logger.info(f"Analyses affected: {list(analyses_to_delete)}")
        
        # Delete tasks and results for the specified analysis and its dependents
        deleted_tasks = db.query(Task).filter(Task.analysis_name.in_(analyses_to_delete)).delete(synchronize_session=False)
        deleted_results = db.query(Result).filter(Result.analysis_name.in_(analyses_to_delete)).delete(synchronize_session=False)
        
        # Regenerate tasks for all images
        processor = TaskProcessor()
        images = db.query(Image).all()
        tasks_created = 0
        
        for image in images:
            created = processor.generate_missing_tasks(db, image.id)
            tasks_created += created
        
        db.commit()
        
        logger.info(f"Reset completed for {analysis_name}: {deleted_tasks} tasks and {deleted_results} results deleted, {tasks_created} new tasks created")
        
        return {
            "status": "success",
            "message": f"Analysis data reset successfully for '{analysis_name}' and its dependencies",
            "analysis_name": analysis_name,
            "affected_analyses": list(analyses_to_delete),
            "deleted_tasks": deleted_tasks,
            "deleted_results": deleted_results,
            "regeneration": {
                "deleted_tasks": deleted_tasks,
                "created_tasks": tasks_created,
                "total_images": len(images)
            },
            "note": "New tasks have been generated for all images"
        }
        
    except Exception as e:
        db.rollback()
        logger.error(f"Reset failed for {analysis_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Reset operation failed: {str(e)}") 