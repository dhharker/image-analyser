import pytest
import asyncio
from fastapi.testclient import TestClient
from app.main import app
import tempfile
import os
from pathlib import Path
from PIL import Image as PILImage
import io
from app.workflow.manager import WorkflowManager

@pytest.fixture
def client():
    """Test client for the FastAPI application."""
    # Ensure database tables are created
    from app.database import Base, engine
    Base.metadata.create_all(bind=engine)
    
    # Always create a fresh workflow manager for each test
    # Register analyses first
    from app.analysis_registry import register_analyses
    register_analyses()
    
    # Stop existing workflow manager if it exists
    if hasattr(app.state, 'workflow_manager'):
        app.state.workflow_manager.stop()
    
    # Start workflow manager
    workflow_manager = WorkflowManager()
    workflow_manager.start()
    app.state.workflow_manager = workflow_manager
    
    return TestClient(app)

@pytest.fixture
def sample_images():
    """Load sample test images from the sample_images folder."""
    images = {}
    sample_images_dir = Path("sample_images")
    
    if not sample_images_dir.exists():
        raise RuntimeError("sample_images directory not found. Please create it and add some test images.")
    
    # Load all image files from the sample_images directory
    for image_file in sample_images_dir.glob("*"):
        if image_file.is_file() and image_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']:
            try:
                with open(image_file, "rb") as f:
                    images[image_file.name] = f.read()
            except Exception as e:
                print(f"Warning: Could not load {image_file.name}: {e}")
    
    if not images:
        raise RuntimeError("No valid image files found in sample_images directory. Please add some test images.")
    
    return images

@pytest.fixture
def invalid_files():
    """Create invalid test files."""
    files = {}
    
    # Text file
    files['test.txt'] = b'This is not an image file'
    
    # Truly corrupted JPEG (random bytes)
    files['corrupted.jpg'] = b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.\' ",#\x1c\x1c(7),01444\x1f\'9=82<.342\xff\xc0\x00\x11\x08\x00\x01\x00\x01\x01\x01\x11\x00\x02\x11\x01\x03\x11\x01\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x08\xff\xc4\x00\x14\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00\xaa'
    
    return files 