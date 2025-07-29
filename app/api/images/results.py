from fastapi import HTTPException, Depends
from sqlalchemy.orm import Session
from app.database import get_db, Image, Result, Task, TaskStatus
from app.api.router import router
import re

@router.get("/images/{image_id}/results")
async def get_image_results(image_id: str, db: Session = Depends(get_db)):
    """
    Get analysis results for an image.
    
    Args:
        image_id: SHA256 hash identifier of the image (64 character hex string)
        db: Database session
    
    Returns:
        JSON object containing analysis results
    
    Raises:
        HTTPException: 404 if image not found, 422 if invalid image_id format
    """
    # Validate image_id format (64 character hex string)
    if not re.match(r'^[a-f0-9]{64}$', image_id):
        raise HTTPException(
            status_code=422,
            detail=[
                {
                    "loc": ["path", "image_id"],
                    "msg": "Invalid image ID format. Must be a 64-character hexadecimal string.",
                    "type": "value_error"
                }
            ]
        )
    
    # Check if image exists
    image = db.query(Image).filter(Image.id == image_id).first()
    if not image:
        raise HTTPException(
            status_code=404,
            detail=f"Image with ID '{image_id}' not found"
        )
    
    # Get all results for this image
    results = db.query(Result).filter(Result.image_id == image_id).all()
    
    # Get all tasks for this image to include status information
    tasks = db.query(Task).filter(Task.image_id == image_id).all()
    task_map = {task.analysis_name: task for task in tasks}
    
    # Build results response
    results_data = []
    for result in results:
        task = task_map.get(result.analysis_name)
        result_data = {
            "analysis_name": result.analysis_name,
            "status": task.status.value if task else "unknown",
            "started_at": result.started_at.isoformat() if result.started_at else None,
            "completed_at": result.completed_at.isoformat() if result.completed_at else None,
        }
        
        if result.completed_successfully and result.document:
            result_data["result"] = result.document
        elif result.error:
            result_data["error"] = result.error
        
        results_data.append(result_data)
    
    # Add tasks that don't have results yet
    for task in tasks:
        if not any(r.analysis_name == task.analysis_name for r in results):
            result_data = {
                "analysis_name": task.analysis_name,
                "status": task.status.value,
                "started_at": task.started_at.isoformat() if task.started_at else None,
                "completed_at": task.completed_at.isoformat() if task.completed_at else None,
            }
            if task.error_message:
                result_data["error"] = task.error_message
            results_data.append(result_data)
    
    return {
        "image_id": image_id,
        "results": results_data
    } 