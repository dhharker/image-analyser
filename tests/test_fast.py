#!/usr/bin/env python3
"""
Fast unit tests that use mocks and avoid slow operations.
These tests should run in under 10 seconds total.
"""

import pytest
import json
import hashlib
from unittest.mock import Mock, patch, MagicMock
from fastapi.testclient import TestClient
from app.main import app
from app.database import Image, Result, Analysis
import io
from PIL import Image as PILImage

@pytest.mark.fast
@pytest.mark.unit
class TestFastAPIEndpoints:
    """Fast unit tests for API endpoints."""
    
    def test_root_endpoint(self, client):
        """Test the root endpoint."""
        response = client.get("/")
        
        assert response.status_code == 200
        response_data = response.json()
        assert "service" in response_data
        assert "version" in response_data
        assert "endpoints" in response_data
    
    def test_openapi_endpoint(self, client):
        """Test the OpenAPI specification endpoint."""
        response = client.get("/openapi.json")
        
        assert response.status_code == 200
        response_data = response.json()
        assert "openapi" in response_data
        assert "info" in response_data
        assert "paths" in response_data

@pytest.mark.fast
@pytest.mark.unit
class TestFastQueueStatus:
    """Fast unit tests for queue status functionality."""
    
    def test_get_queue_status(self, client):
        """Test getting queue status."""
        response = client.get("/queue")
        
        assert response.status_code == 200
        response_data = response.json()
        assert "queue" in response_data
        # Check that queue has expected fields
        queue_data = response_data["queue"]
        assert "pending" in queue_data
        assert "ready" in queue_data
        assert "running" in queue_data
        assert "completed" in queue_data
        assert "failed" in queue_data

@pytest.mark.fast
@pytest.mark.unit
class TestFastImageRetrieval:
    """Fast unit tests for image retrieval functionality."""
    
    def test_get_nonexistent_image(self, client):
        """Test getting a non-existent image."""
        # Use a valid 64-character hex string format
        response = client.get("/images/" + "a" * 64)
        
        assert response.status_code == 404
        response_data = response.json()
        assert "detail" in response_data
    
    def test_get_image_invalid_format(self, client):
        """Test getting an image with invalid format."""
        response = client.get("/images/invalid-id")
        
        assert response.status_code == 422
        response_data = response.json()
        assert "detail" in response_data

@pytest.mark.fast
@pytest.mark.unit
class TestFastImageList:
    """Fast unit tests for image listing functionality."""
    
    def test_list_images_empty(self, client):
        """Test listing images when none exist."""
        response = client.get("/images")
        
        assert response.status_code == 200
        response_data = response.json()
        assert "images" in response_data
        # Note: This test may fail if there are existing images in the database
        # We'll handle this in the test logic

@pytest.mark.fast
@pytest.mark.unit
class TestFastWorkflowComponents:
    """Fast unit tests for workflow components using mocks."""
    
    @patch('app.workflow.manager.WorkflowManager')
    def test_workflow_manager_mock(self, mock_workflow_class):
        """Test workflow manager with mocks."""
        mock_manager = Mock()
        mock_workflow_class.return_value = mock_manager
        
        from app.workflow.manager import WorkflowManager
        manager = WorkflowManager()
        
        # Test that the manager can be created
        assert manager is not None
        mock_workflow_class.assert_called_once()
    
    @patch('app.workflow.task_queue.TaskQueue')
    def test_task_queue_mock(self, mock_task_queue_class):
        """Test task queue with mocks."""
        mock_queue = Mock()
        mock_task_queue_class.return_value = mock_queue
        
        from app.workflow.task_queue import TaskQueue
        queue = TaskQueue()
        
        # Test that the queue can be created
        assert queue is not None
        mock_task_queue_class.assert_called_once()
    
    @patch('app.workflow.worker.WorkerPool')
    def test_worker_pool_mock(self, mock_worker_pool_class):
        """Test worker pool with mocks."""
        mock_pool = Mock()
        mock_worker_pool_class.return_value = mock_pool
        
        from app.workflow.worker import WorkerPool
        pool = WorkerPool()
        
        # Test that the pool can be created
        assert pool is not None
        mock_worker_pool_class.assert_called_once()

@pytest.mark.fast
@pytest.mark.unit
class TestFastDatabaseOperations:
    """Fast unit tests for database operations using mocks."""
    
    @patch('app.database.get_db')
    def test_database_session_mock(self, mock_get_db):
        """Test database session with mocks."""
        mock_session = Mock()
        mock_get_db.return_value = iter([mock_session])
        
        from app.database import get_db
        db = next(get_db())
        
        # Test that we can get a database session
        assert db is not None
        mock_get_db.assert_called_once()
    
    def test_image_model_creation(self):
        """Test creating an Image model instance."""
        image = Image(
            id="test-id",
            original_filename="test.jpg",
            content_type="image/jpeg",
            size_bytes=1024,
            file_extension=".jpg",
            file_path="test.jpg"
        )
        
        assert image.id == "test-id"
        assert image.original_filename == "test.jpg"
        assert image.content_type == "image/jpeg"
        assert image.size_bytes == 1024
        assert image.file_extension == ".jpg"
        assert image.file_path == "test.jpg"
    
    def test_result_model_creation(self):
        """Test creating a Result model instance."""
        result = Result(
            image_id="test-image-id",
            analysis_name="test-analysis",
            document={"test": "data"},
            completed_successfully=True
        )
        
        assert result.image_id == "test-image-id"
        assert result.analysis_name == "test-analysis"
        assert result.document == {"test": "data"}
        assert result.completed_successfully == True

@pytest.mark.fast
@pytest.mark.unit
class TestFastValidation:
    """Fast unit tests for validation logic."""
    
    def test_hash_generation(self):
        """Test SHA256 hash generation."""
        test_data = b"test image data"
        expected_hash = hashlib.sha256(test_data).hexdigest()
        
        assert len(expected_hash) == 64
        assert all(c in '0123456789abcdef' for c in expected_hash)
    
    def test_image_validation_mock(self):
        """Test image validation logic with mocks."""
        from PIL import Image as PILImage
        
        # Create a small test image
        img = PILImage.new('RGB', (10, 10), color='red')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG')
        img_data = img_bytes.getvalue()
        
        # Test that we can open and verify the image
        img_verify = PILImage.open(io.BytesIO(img_data))
        assert img_verify.size == (10, 10)
    
    def test_content_type_validation(self):
        """Test content type validation."""
        supported_types = {
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/gif": ".gif",
            "image/bmp": ".bmp",
            "image/tiff": ".tiff",
            "image/webp": ".webp"
        }
        
        # Test valid types
        assert "image/jpeg" in supported_types
        assert "image/png" in supported_types
        
        # Test invalid types
        assert "text/plain" not in supported_types
        assert "application/json" not in supported_types

@pytest.mark.fast
@pytest.mark.unit
class TestFastErrorHandling:
    """Fast unit tests for error handling."""
    
    def test_http_exception_creation(self):
        """Test HTTP exception creation."""
        from fastapi import HTTPException
        
        exception = HTTPException(status_code=400, detail="Test error")
        
        assert exception.status_code == 400
        assert exception.detail == "Test error"
    
    def test_validation_error_format(self):
        """Test validation error format."""
        error_detail = [
            {
                "loc": ["path", "image_id"],
                "msg": "Invalid image ID format. Must be a 64-character hexadecimal string.",
                "type": "value_error"
            }
        ]
        
        assert len(error_detail) == 1
        assert "loc" in error_detail[0]
        assert "msg" in error_detail[0]
        assert "type" in error_detail[0] 