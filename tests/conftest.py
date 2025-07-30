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
from unittest.mock import Mock, patch, MagicMock
import sqlite3
from app.database import Base, engine, get_db, ResourceType, SessionLocal
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi import Depends

def pytest_configure(config):
    config.addinivalue_line("markers", "fast: marks tests as fast unit tests")
    config.addinivalue_line("markers", "unit: marks tests as unit tests")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")

# Use in-memory SQLite with proper thread safety and shared cache
@pytest.fixture(scope="function")
def test_engine():
    """Create an in-memory SQLite engine for testing with proper thread safety and shared cache."""
    engine = create_engine(
        "sqlite:///:memory:",
        echo=False,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    return engine

@pytest.fixture(scope="function")
def test_session_factory(test_engine):
    """Create a session factory for the test database."""
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    return TestingSessionLocal

@pytest.fixture(scope="function")
def test_session(test_session_factory):
    """Create a test database session."""
    session = test_session_factory()
    try:
        yield session
    finally:
        session.close()

@pytest.fixture(autouse=True)
def setup_database(test_session, test_engine, test_session_factory):
    """Setup and teardown database for each test using in-memory SQLite."""
    
    # Create a mock get_db function that returns our test session
    def mock_get_db():
        try:
            yield test_session
        finally:
            test_session.rollback()
    
    # Override the get_db dependency in the app
    app.dependency_overrides[get_db] = mock_get_db
    
    # Ensure tables are created in the test database
    Base.metadata.create_all(bind=test_engine)
    
    # Register analyses in the test database
    try:
        from app.analysis_registry import register_analyses
        result = register_analyses()
        print(f"Analysis registration result: {result}")
        
        # Verify analyses are registered
        analyses = test_session.query(__import__('app.database', fromlist=['Analysis']).Analysis).all()
        print(f"Registered analyses: {[a.name for a in analyses]}")
        
    except Exception as e:
        print(f"Warning: Failed to register analyses: {e}")
    
    yield
    
    # Clean up after each test
    test_session.rollback()
    app.dependency_overrides.clear()

@pytest.fixture
def client(test_session):
    """Test client for the FastAPI application with mocked workflow manager."""
    # Mock the workflow manager to avoid startup/shutdown overhead
    mock_workflow_manager = Mock()
    mock_workflow_manager.get_status.return_value = {
        'running': True,
        'tasks': [],
        'workers': []
    }
    mock_workflow_manager.start.return_value = None
    mock_workflow_manager.stop.return_value = None
    
    # Mock the task queue with proper return values
    mock_task_queue = Mock()
    mock_task_queue._determine_resource_type.return_value = ResourceType.CPU
    mock_task_queue._calculate_priority.return_value = 0
    mock_task_queue.update_ready_tasks.return_value = None
    
    # Set the task queue on the workflow manager
    mock_workflow_manager.task_queue = mock_task_queue
    
    # Set the workflow manager on app state
    app.state.workflow_manager = mock_workflow_manager
    
    return TestClient(app)

@pytest.fixture
def sample_images():
    """Load sample test images from the sample_images folder - cached for performance."""
    images = {}
    sample_images_dir = Path("sample_images")
    
    if not sample_images_dir.exists():
        raise RuntimeError("sample_images directory not found. Please create it and add some test images.")
    
    # Load all image files from the sample_images directory (cached)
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
def mock_sample_images():
    """Create mock sample images for faster unit tests."""
    # Create a small test image in memory
    img = PILImage.new('RGB', (100, 100), color='red')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_data = img_bytes.getvalue()
    
    return {
        'test.jpg': img_data,
        'test.png': img_data,  # Same data for simplicity
    }

@pytest.fixture
def invalid_files():
    """Create invalid test files."""
    files = {}
    
    # Text file
    files['test.txt'] = b'This is not an image file'
    
    # Truly corrupted JPEG (random bytes)
    files['corrupted.jpg'] = b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.\' ",#\x1c\x1c(7),01444\x1f\'9=82<.342\xff\xc0\x00\x11\x08\x00\x01\x00\x01\x01\x01\x11\x00\x02\x11\x01\x03\x11\x01\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x08\xff\xc4\x00\x14\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00\xaa'
    
    return files 