import pytest
import asyncio
from fastapi.testclient import TestClient
from app.main import app
import tempfile
import os
from pathlib import Path
from PIL import Image as PILImage
import io

@pytest.fixture
def client():
    """Test client for the FastAPI application."""
    return TestClient(app)

@pytest.fixture
def sample_images():
    """Create sample test images."""
    images = {}
    
    # Create a simple PNG image (1x1 pixel, red)
    png_img = PILImage.new('RGB', (1, 1), color='red')
    png_buffer = io.BytesIO()
    png_img.save(png_buffer, format='PNG')
    png_buffer.seek(0)
    images['test.png'] = png_buffer.getvalue()
    
    # Create a simple JPEG image (1x1 pixel, red)
    jpeg_img = PILImage.new('RGB', (1, 1), color='red')
    jpeg_buffer = io.BytesIO()
    jpeg_img.save(jpeg_buffer, format='JPEG')
    jpeg_buffer.seek(0)
    images['test.jpg'] = jpeg_buffer.getvalue()
    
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