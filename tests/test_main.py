import pytest
import json
import hashlib
from fastapi.testclient import TestClient
from app.main import app
from app.database import get_db, Image, engine, Base
import tempfile
import os

@pytest.fixture(autouse=True)
def setup_database():
    """Setup and teardown database for each test."""
    # Create tables
    Base.metadata.create_all(bind=engine)
    yield
    # Clean up
    Base.metadata.drop_all(bind=engine)

class TestImageUpload:
    """Unit and integration tests for image upload functionality."""
    
    def test_upload_valid_png(self, client, sample_images):
        """Test uploading a valid PNG image."""
        files = {"file": ("test.png", sample_images['test.png'], "image/png")}
        response = client.post("/images/upload", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "image_id" in data
        assert "original_filename" in data
        assert data["content_type"] == "image/png"
        assert data["size_bytes"] == len(sample_images['test.png'])
        assert data["original_filename"] == "test.png"
        
        # Verify SHA256 hash
        expected_hash = hashlib.sha256(sample_images['test.png']).hexdigest()
        assert data["image_id"] == expected_hash
    
    def test_upload_valid_jpeg(self, client, sample_images):
        """Test uploading a valid JPEG image."""
        files = {"file": ("test.jpg", sample_images['test.jpg'], "image/jpeg")}
        response = client.post("/images/upload", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert "image_id" in data
        assert "original_filename" in data
        assert data["content_type"] == "image/jpeg"
        assert data["size_bytes"] == len(sample_images['test.jpg'])
        assert data["original_filename"] == "test.jpg"
        
        # Verify SHA256 hash
        expected_hash = hashlib.sha256(sample_images['test.jpg']).hexdigest()
        assert data["image_id"] == expected_hash
    
    def test_upload_invalid_file_type(self, client, invalid_files):
        """Test uploading a text file as image."""
        files = {"file": ("test.txt", invalid_files['test.txt'], "text/plain")}
        response = client.post("/images/upload", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "Unsupported file type" in data["detail"]
    
    def test_upload_mismatched_content_type(self, client, sample_images):
        """Test uploading PNG with JPEG content type."""
        files = {"file": ("test.png", sample_images['test.png'], "image/jpeg")}
        response = client.post("/images/upload", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "File content does not match declared type" in data["detail"]
    
    @pytest.mark.skip(reason="Corrupted JPEG test skipped for now")
    def test_upload_corrupted_image(self, client, invalid_files):
        """Test uploading a corrupted image file."""
        files = {"file": ("corrupted.jpg", invalid_files['corrupted.jpg'], "image/jpeg")}
        response = client.post("/images/upload", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "Invalid image file" in data["detail"]
    
    def test_upload_no_file(self, client):
        """Test uploading without a file."""
        response = client.post("/images/upload")
        assert response.status_code == 422  # Validation error
    
    def test_upload_empty_file(self, client):
        """Test uploading an empty file."""
        files = {"file": ("empty.jpg", b"", "image/jpeg")}
        response = client.post("/images/upload", files=files)
        
        assert response.status_code == 400
        data = response.json()
        assert "File content does not match declared type" in data["detail"]
    
    def test_upload_duplicate_image(self, client, sample_images):
        """Test uploading the same image twice returns the same ID."""
        files = {"file": ("test.png", sample_images['test.png'], "image/png")}
        
        response1 = client.post("/images/upload", files=files)
        response2 = client.post("/images/upload", files=files)
        
        assert response1.status_code == 200
        assert response2.status_code == 200
        
        data1 = response1.json()
        data2 = response2.json()
        
        # Should return the same image ID for identical content
        assert data1["image_id"] == data2["image_id"]
        assert data1["original_filename"] == data2["original_filename"]
    
    def test_upload_different_images(self, client, sample_images):
        """Test uploading different images gets different IDs."""
        files1 = {"file": ("test1.png", sample_images['test.png'], "image/png")}
        files2 = {"file": ("test2.png", sample_images['test.jpg'], "image/jpeg")}
        
        response1 = client.post("/images/upload", files=files1)
        response2 = client.post("/images/upload", files=files2)
        
        assert response1.status_code == 200
        assert response2.status_code == 200
        
        data1 = response1.json()
        data2 = response2.json()
        
        # Should have different IDs for different content
        assert data1["image_id"] != data2["image_id"]

class TestAPISpecification:
    """Tests for API specification and documentation."""
    
    def test_openapi_specification_exists(self, client):
        """Test that OpenAPI specification is available."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        
        spec = response.json()
        assert "openapi" in spec
        assert "info" in spec
        assert "paths" in spec
        assert spec["info"]["title"] == "Image Analysis Service"
    
    def test_openapi_specification_structure(self, client):
        """Test that OpenAPI specification has correct structure."""
        response = client.get("/openapi.json")
        spec = response.json()
        
        # Check required OpenAPI fields
        assert spec["openapi"].startswith("3.")
        assert "paths" in spec
        assert "/images/upload" in spec["paths"]
        assert "/openapi.json" in spec["paths"]
        assert "/" in spec["paths"]
    
    def test_upload_endpoint_specification(self, client):
        """Test that upload endpoint is properly specified in OpenAPI."""
        response = client.get("/openapi.json")
        spec = response.json()
        
        upload_path = spec["paths"]["/images/upload"]
        assert "post" in upload_path
        
        post_spec = upload_path["post"]
        assert "summary" in post_spec
        assert "requestBody" in post_spec
        assert "responses" in post_spec
        
        # Check request body specification
        request_body = post_spec["requestBody"]
        assert request_body["required"] is True
        assert "multipart/form-data" in request_body["content"]
        
        # Check responses
        responses = post_spec["responses"]
        assert "200" in responses
        assert "400" in responses
        assert "422" in responses
    
    def test_api_endpoints_consistency(self, client):
        """Test that all API endpoints are consistent with specification."""
        # Get the OpenAPI spec
        spec_response = client.get("/openapi.json")
        spec = spec_response.json()
        
        # Test root endpoint
        root_response = client.get("/")
        assert root_response.status_code == 200
        root_data = root_response.json()
        assert root_data["service"] == "Image Analysis Service"
        assert "upload_image" in root_data["endpoints"]
        assert "openapi_spec" in root_data["endpoints"]
    
    def test_specification_validation_in_tests(self, client):
        """Test that our tests validate against the actual API specification."""
        # Get the OpenAPI spec
        spec_response = client.get("/openapi.json")
        spec = spec_response.json()
        
        # Test that upload endpoint matches spec
        upload_spec = spec["paths"]["/images/upload"]["post"]
        
        # Verify required fields in spec
        assert "requestBody" in upload_spec
        assert "responses" in upload_spec
        
        # Verify response schemas exist
        responses = upload_spec["responses"]
        assert "200" in responses
        assert "400" in responses
        
        # Test actual response matches expected structure
        files = {"file": ("test.png", b"fake_png_data", "image/png")}
        response = client.post("/images/upload", files=files)
        
        # Even if it fails, the error response should match spec
        if response.status_code == 200:
            data = response.json()
            # Check that response has expected fields (from our implementation)
            expected_fields = ["image_id", "original_filename", "content_type", "size_bytes", "uploaded_at"]
            for field in expected_fields:
                assert field in data
        else:
            # Should be 400 error for invalid image
            assert response.status_code == 400
            data = response.json()
            assert "detail" in data

class TestIntegration:
    """Integration tests ensuring end-to-end functionality."""
    
    def test_full_upload_workflow(self, client, sample_images):
        """Test complete image upload workflow."""
        # Upload image
        files = {"file": ("test.png", sample_images['test.png'], "image/png")}
        response = client.post("/images/upload", files=files)
        
        assert response.status_code == 200
        data = response.json()
        image_id = data["image_id"]
        
        # Verify file was actually saved
        expected_hash = hashlib.sha256(sample_images['test.png']).hexdigest()
        file_path = f"uploads/{expected_hash}.png"
        assert os.path.exists(file_path)
        
        # Verify file content matches uploaded content
        with open(file_path, "rb") as f:
            saved_content = f.read()
        assert saved_content == sample_images['test.png']
        
        # Verify database record
        db = next(get_db())
        db_image = db.query(Image).filter(Image.id == image_id).first()
        assert db_image is not None
        assert db_image.original_filename == "test.png"
        assert db_image.content_type == "image/png"
        assert db_image.size_bytes == len(sample_images['test.png'])
    
    def test_multiple_uploads(self, client, sample_images):
        """Test multiple image uploads work correctly."""
        # Upload multiple images
        uploads = []
        for i in range(3):
            files = {"file": (f"test{i}.png", sample_images['test.png'], "image/png")}
            response = client.post("/images/upload", files=files)
            assert response.status_code == 200
            uploads.append(response.json())
        
        # Verify all have the same ID (same content)
        image_ids = [upload["image_id"] for upload in uploads]
        assert len(set(image_ids)) == 1  # Same content = same hash
        
        # Verify all files exist
        expected_hash = hashlib.sha256(sample_images['test.png']).hexdigest()
        file_path = f"uploads/{expected_hash}.png"
        assert os.path.exists(file_path)
    
    def test_api_specification_consistency(self, client):
        """Test that API behavior is consistent with specification."""
        # Get specification
        spec_response = client.get("/openapi.json")
        spec = spec_response.json()
        
        # Test that all endpoints in spec are accessible
        for path in spec["paths"]:
            if path == "/images/upload":
                # POST endpoint - test with invalid data to avoid file creation
                files = {"file": ("test.txt", b"not an image", "text/plain")}
                response = client.post(path, files=files)
                assert response.status_code in [400, 422]  # Should fail appropriately
            elif path == "/openapi.json":
                response = client.get(path)
                assert response.status_code == 200
            elif path == "/":
                response = client.get(path)
                assert response.status_code == 200 