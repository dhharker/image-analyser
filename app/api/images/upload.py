from fastapi import UploadFile, HTTPException, Depends, Request
from sqlalchemy.orm import Session
from app.database import get_db, Image
from app.api.router import router
import hashlib
import magic
from PIL import Image as PILImage
import io
from pathlib import Path

# Create uploads directory
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Supported image formats
SUPPORTED_FORMATS = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "image/webp": ".webp"
}

@router.post("/images")
async def upload_image(file: UploadFile, db: Session = Depends(get_db), request: Request = None):
    """
    Upload an image for analysis.
    
    Returns a SHA256 hash identifier for the uploaded image.
    """
    # Validate file type
    if not file.content_type or file.content_type not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Supported types: {list(SUPPORTED_FORMATS.keys())}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate it's actually an image using magic numbers
    mime_type = magic.from_buffer(content, mime=True)
    if mime_type not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"File content does not match declared type. Detected: {mime_type}"
        )
    
    # Check if detected MIME type matches declared content type
    if mime_type != file.content_type:
        raise HTTPException(
            status_code=400,
            detail=f"File content does not match declared type. Declared: {file.content_type}, Detected: {mime_type}"
        )
    
    # Validate image can be opened
    try:
        image = PILImage.open(io.BytesIO(content))
        image.verify()  # Verify the image
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image file: {str(e)}"
        )
    
    # Generate SHA256 hash
    image_hash = hashlib.sha256(content).hexdigest()
    
    # Check if image already exists
    existing_image = db.query(Image).filter(Image.id == image_hash).first()
    if existing_image:
        return {
            "image_id": existing_image.id,
            "original_filename": existing_image.original_filename,
            "content_type": existing_image.content_type,
            "size_bytes": existing_image.size_bytes,
            "uploaded_at": existing_image.uploaded_at.isoformat()
        }
    
    # Save file to disk
    file_extension = SUPPORTED_FORMATS[file.content_type]
    filename = f"{image_hash}{file_extension}"
    file_path = UPLOAD_DIR / filename
    
    with open(file_path, "wb") as f:
        f.write(content)
    
    # Save to database
    db_image = Image(
        id=image_hash,
        original_filename=file.filename,
        file_extension=file_extension,
        content_type=file.content_type,
        size_bytes=len(content),
        file_path=str(file_path)
    )
    
    db.add(db_image)
    db.commit()
    db.refresh(db_image)

    # Immediately create analysis tasks for this image
    workflow_manager = request.app.state.workflow_manager if request else None
    if workflow_manager is not None:
        db2 = get_db()
        session = next(db2)
        try:
            analyses = session.query(__import__('app.database', fromlist=['Analysis']).Analysis).filter_by(enabled=True).all()
            Task = __import__('app.database', fromlist=['Task']).Task
            TaskStatus = __import__('app.database', fromlist=['TaskStatus']).TaskStatus
            for analysis in analyses:
                existing_task = session.query(Task).filter(Task.image_id == db_image.id, Task.analysis_name == analysis.name).first()
                if not existing_task:
                    task = Task(
                        image_id=db_image.id,
                        analysis_name=analysis.name,
                        status=TaskStatus.PENDING,
                        resource_type=workflow_manager.task_queue._determine_resource_type(analysis.name),
                        priority=workflow_manager.task_queue._calculate_priority(analysis.name)
                    )
                    session.add(task)
            session.commit()
            workflow_manager.task_queue.update_ready_tasks(session)
        finally:
            session.close()

    return {
        "image_id": db_image.id,
        "original_filename": db_image.original_filename,
        "content_type": db_image.content_type,
        "size_bytes": db_image.size_bytes,
        "uploaded_at": db_image.uploaded_at.isoformat()
    } 