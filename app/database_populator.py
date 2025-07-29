import os
import hashlib
import magic
from pathlib import Path
from sqlalchemy.orm import Session
from app.database import Image, get_db
from PIL import Image as PILImage
import io
import logging

logger = logging.getLogger(__name__)

def is_database_empty(db: Session) -> bool:
    """Check if the images table is empty."""
    count = db.query(Image).count()
    return count == 0

def get_sample_images() -> list[Path]:
    """Get all image files from the sample_images directory."""
    sample_dir = Path("sample_images")
    if not sample_dir.exists():
        logger.warning("sample_images directory not found")
        return []
    
    # Supported image formats
    supported_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'}
    
    image_files = []
    for file_path in sample_dir.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            image_files.append(file_path)
    
    return image_files

def determine_content_type(file_path: Path) -> str:
    """Determine the MIME content type of an image file."""
    # Map file extensions to MIME types
    extension_to_mime = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.bmp': 'image/bmp',
        '.tiff': 'image/tiff',
        '.webp': 'image/webp'
    }
    
    return extension_to_mime.get(file_path.suffix.lower(), 'image/jpeg')

def validate_image_file(file_path: Path) -> bool:
    """Validate that a file is actually a valid image."""
    try:
        with open(file_path, 'rb') as f:
            content = f.read()
        
        # Check magic numbers
        mime_type = magic.from_buffer(content, mime=True)
        if not mime_type.startswith('image/'):
            return False
        
        # Validate with PIL
        image = PILImage.open(io.BytesIO(content))
        image.verify()
        
        return True
    except Exception as e:
        logger.warning(f"Failed to validate {file_path}: {e}")
        return False

def populate_database_with_samples(db: Session) -> int:
    """
    Populate the database with sample images from the sample_images directory.
    
    Returns:
        int: Number of images successfully added to the database
    """
    sample_images = get_sample_images()
    if not sample_images:
        logger.warning("No sample images found")
        return 0
    
    added_count = 0
    
    for image_path in sample_images:
        try:
            # Validate the image
            if not validate_image_file(image_path):
                logger.warning(f"Skipping invalid image: {image_path}")
                continue
            
            # Read file content
            with open(image_path, 'rb') as f:
                content = f.read()
            
            # Generate SHA256 hash
            image_hash = hashlib.sha256(content).hexdigest()
            
            # Check if image already exists in database
            existing_image = db.query(Image).filter(Image.id == image_hash).first()
            if existing_image:
                logger.info(f"Image {image_path.name} already exists in database")
                continue
            
            # Determine content type and file extension
            content_type = determine_content_type(image_path)
            file_extension = image_path.suffix.lower()
            
            # Create uploads directory if it doesn't exist
            upload_dir = Path("uploads")
            upload_dir.mkdir(exist_ok=True)
            
            # Copy file to uploads directory
            filename = f"{image_hash}{file_extension}"
            upload_path = upload_dir / filename
            
            with open(upload_path, 'wb') as f:
                f.write(content)
            
            # Create database record
            db_image = Image(
                id=image_hash,
                original_filename=image_path.name,
                file_extension=file_extension,
                content_type=content_type,
                size_bytes=len(content),
                file_path=str(upload_path)
            )
            
            db.add(db_image)
            added_count += 1
            
            logger.info(f"Added sample image: {image_path.name} -> {image_hash}")
            
        except Exception as e:
            logger.error(f"Failed to process {image_path}: {e}")
            continue
    
    # Commit all changes
    if added_count > 0:
        db.commit()
        logger.info(f"Successfully added {added_count} sample images to database")
    
    return added_count

def auto_populate_if_enabled() -> bool:
    """
    Auto-populate the database with sample images if enabled and database is empty.
    
    Returns:
        bool: True if population was attempted, False if skipped
    """
    # Check if we're in a test environment
    if os.environ.get('PYTEST_CURRENT_TEST') or os.environ.get('TESTING'):
        logger.info("Skipping auto-populate in test environment")
        return False
    
    # Import here to avoid circular imports
    from app.config import AppConfig
    
    config = AppConfig()
    if not config.auto_populate_database:
        logger.info("Auto-populate database is disabled")
        return False
    
    logger.info("Auto-populate database is enabled, checking database...")
    
    # Get database session
    db = next(get_db())
    try:
        if is_database_empty(db):
            logger.info("Database is empty, populating with sample images...")
            count = populate_database_with_samples(db)
            if count > 0:
                logger.info(f"Successfully populated database with {count} sample images")
            else:
                logger.warning("No sample images were added to the database")
            return True
        else:
            logger.info("Database already contains images, skipping auto-populate")
            return False
    finally:
        db.close() 