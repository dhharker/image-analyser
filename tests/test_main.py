import pytest
import json
import hashlib
from fastapi.testclient import TestClient
from app.main import app
from app.database import get_db, Image, engine, Base
from tests.openapi_validator import OpenAPIValidator
import tempfile
import os
import time
from PIL import Image as PILImage
import io
import numpy as np
from unittest.mock import Mock, patch, MagicMock

@pytest.fixture
def validator(client):
    """OpenAPI validator for testing requests against specification."""
    return OpenAPIValidator(client)

class TestResetEndpoint:
    """Unit tests for the reset endpoint."""
    
    def test_reset_without_confirmation(self, client, validator):
        """Test reset endpoint without proper confirmation parameter."""
        # Test with no confirm parameter
        response = client.post("/reset")
        assert response.status_code == 422  # Validation error
        
        # Test with wrong confirm value
        response = client.post("/reset?confirm=no")
        assert response.status_code == 400
        response_data = response.json()
        assert "detail" in response_data
        assert "not confirmed" in response_data["detail"]
        
        # Test with empty confirm
        response = client.post("/reset?confirm=")
        assert response.status_code == 400
        
        # Test with confirm=yes (should work)
        with patch('app.api.reset.get_db') as mock_get_db:
            mock_db = Mock()
            mock_db.query.return_value.count.return_value = 0
            mock_db.query.return_value.delete.return_value = 0
            mock_get_db.return_value = mock_db
            
            response = client.post("/reset?confirm=yes")
            assert response.status_code == 200
            response_data = response.json()
            assert response_data["status"] == "success"
            assert "deleted_tasks" in response_data
            assert "deleted_results" in response_data
    
    def test_reset_with_proper_confirmation(self, client, validator):
        """Test reset endpoint with proper confirmation and mocked database."""
        with patch('app.api.reset.get_db') as mock_get_db:
            # Mock database session
            mock_db = Mock()
            
            # Mock Task query
            mock_task_query = Mock()
            mock_task_query.count.return_value = 5
            mock_task_query.delete.return_value = 5
            
            # Mock Result query
            mock_result_query = Mock()
            mock_result_query.count.return_value = 10
            mock_result_query.delete.return_value = 10
            
            # Set up the query chain - need to mock the actual model classes
            from app.database import Task, Result
            mock_db.query.side_effect = lambda model: {
                Task: mock_task_query,
                Result: mock_result_query
            }.get(model, Mock())
            
            mock_get_db.return_value = mock_db
            
            # Make the request
            response = client.post("/reset?confirm=yes")
            
            # Verify response
            assert response.status_code == 200
            response_data = response.json()
            assert response_data["status"] == "success"
            assert response_data["message"] == "Analysis data reset successfully"
            assert response_data["deleted_tasks"] == 5
            assert response_data["deleted_results"] == 10
            assert "note" in response_data
            
            # Verify database calls
            mock_db.query.assert_called()
            mock_db.commit.assert_called_once()
            mock_task_query.delete.assert_called_once()
            mock_result_query.delete.assert_called_once()
    
    def test_reset_database_error(self, client, validator):
        """Test reset endpoint when database operations fail."""
        with patch('app.api.reset.get_db') as mock_get_db:
            mock_db = Mock()
            from app.database import Task
            mock_db.query.side_effect = lambda model: Mock() if model == Task else Mock()
            mock_db.query.return_value.count.side_effect = Exception("Database error")
            mock_get_db.return_value = mock_db
            
            response = client.post("/reset?confirm=yes")
            
            assert response.status_code == 500
            response_data = response.json()
            assert "detail" in response_data
            assert "Reset failed" in response_data["detail"]
            
            # Verify rollback was called
            mock_db.rollback.assert_called_once()
    
    def test_reset_commit_error(self, client, validator):
        """Test reset endpoint when commit fails."""
        with patch('app.api.reset.get_db') as mock_get_db:
            mock_db = Mock()
            from app.database import Task, Result
            mock_task_query = Mock()
            mock_task_query.count.return_value = 1
            mock_task_query.delete.return_value = 1
            mock_result_query = Mock()
            mock_result_query.count.return_value = 1
            mock_result_query.delete.return_value = 1
            
            mock_db.query.side_effect = lambda model: {
                Task: mock_task_query,
                Result: mock_result_query
            }.get(model, Mock())
            mock_db.commit.side_effect = Exception("Commit failed")
            mock_get_db.return_value = mock_db
            
            response = client.post("/reset?confirm=yes")
            
            assert response.status_code == 500
            response_data = response.json()
            assert "detail" in response_data
            assert "Reset failed" in response_data["detail"]
            
            # Verify rollback was called
            mock_db.rollback.assert_called_once()
    
    def test_reset_openapi_validation(self, client, validator):
        """Test reset endpoint against OpenAPI specification."""
        with patch('app.api.reset.get_db') as mock_get_db:
            mock_db = Mock()
            mock_db.query.return_value.count.return_value = 0
            mock_db.query.return_value.delete.return_value = 0
            mock_get_db.return_value = mock_db
            
            # Test successful reset
            response = client.post("/reset?confirm=yes")
            assert response.status_code == 200
            
            # Validate response against OpenAPI spec
            # Note: We'd need to add OpenAPI validation for this endpoint
            # For now, just check the basic structure
            response_data = response.json()
            required_fields = ["status", "message", "deleted_tasks", "deleted_results", "note"]
            for field in required_fields:
                assert field in response_data
    
    def test_reset_logging(self, client):
        """Test that reset endpoint logs operations correctly."""
        with patch('app.api.reset.get_db') as mock_get_db, \
             patch('app.api.reset.logger') as mock_logger:
            
            mock_db = Mock()
            mock_db.query.return_value.count.return_value = 3
            mock_db.query.return_value.delete.return_value = 3
            mock_get_db.return_value = mock_db
            
            response = client.post("/reset?confirm=yes")
            
            assert response.status_code == 200
            
            # Verify logging calls
            mock_logger.info.assert_called()
            # Check that both start and completion logs were made
            assert mock_logger.info.call_count >= 2
    
    def test_reset_with_real_database_session(self, client, test_session):
        """Test reset endpoint with a real database session."""
        # First, create some test data
        from app.database import Task, Result, TaskStatus
        
        # Create a test task
        test_task = Task(
            image_id="test_image_123",
            analysis_name="colors",
            status=TaskStatus.COMPLETED,
            resource_type="cpu"
        )
        test_session.add(test_task)
        
        # Create a test result
        test_result = Result(
            image_id="test_image_123",
            analysis_name="colors",
            document={"test": "data"},
            completed_successfully=True
        )
        test_session.add(test_result)
        test_session.commit()
        
        # Verify data exists
        assert test_session.query(Task).count() == 1
        assert test_session.query(Result).count() == 1
        
        # Mock the get_db to return our test session
        with patch('app.api.reset.get_db') as mock_get_db:
            mock_get_db.return_value = test_session
            
            response = client.post("/reset?confirm=yes")
            
            assert response.status_code == 200
            response_data = response.json()
            assert response_data["status"] == "success"
            assert response_data["deleted_tasks"] == 1
            assert response_data["deleted_results"] == 1
            
            # Verify data was actually deleted
            assert test_session.query(Task).count() == 0
            assert test_session.query(Result).count() == 0 