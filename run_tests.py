#!/usr/bin/env python3
"""
Test runner script for the Image Analysis Service.

This script runs all tests with proper setup, reporting, and cleanup.
"""

import subprocess
import sys
import os
from pathlib import Path

def activate_venv():
    """Activate the virtual environment and return the modified environment."""
    venv_path = Path("venv")
    if not venv_path.exists():
        raise RuntimeError("Virtual environment not found. Run 'python3 -m venv venv' first.")
    
    # Get the current environment
    env = os.environ.copy()
    
    # Update PATH to include virtual environment
    venv_bin = venv_path / "bin"
    if venv_bin.exists():
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
        env["VIRTUAL_ENV"] = str(venv_path.absolute())
        
        # Remove PYTHONHOME if it exists to avoid conflicts
        if "PYTHONHOME" in env:
            del env["PYTHONHOME"]
    
    return env

def run_command(command, description, env=None):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {command}")
    print(f"{'='*60}")
    
    # Use the virtual environment if no specific env provided
    if env is None:
        env = activate_venv()
    
    result = subprocess.run(command, shell=True, capture_output=True, text=True, env=env)
    
    if result.stdout:
        print("STDOUT:")
        print(result.stdout)
    
    if result.stderr:
        print("STDERR:")
        print(result.stderr)
    
    if result.returncode != 0:
        print(f"\n❌ Command failed with exit code {result.returncode}")
        return False
    else:
        print(f"\n✅ Command completed successfully")
        return True

def check_environment():
    """Check if the environment is properly set up."""
    print("🔍 Checking environment...")
    
    # Check if we're in the right directory
    if not Path("app").exists():
        print("❌ Error: 'app' directory not found. Are you in the project root?")
        return False
    
    # Check if virtual environment exists
    if not Path("venv").exists():
        print("❌ Error: Virtual environment not found. Run 'python3 -m venv venv' first.")
        return False
    
    # Check if sample_images directory exists and has images
    if not Path("sample_images").exists():
        print("❌ Error: 'sample_images' directory not found.")
        return False
    
    image_files = list(Path("sample_images").glob("*"))
    image_files = [f for f in image_files if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']]
    
    if not image_files:
        print("❌ Error: No image files found in 'sample_images' directory.")
        return False
    
    print(f"✅ Found {len(image_files)} image files in sample_images/")
    
    # Check if requirements are installed by trying to import them
    try:
        # Temporarily modify sys.path to include the virtual environment
        venv_site_packages = Path("venv/lib/python3.12/site-packages")
        if venv_site_packages.exists():
            sys.path.insert(0, str(venv_site_packages))
        
        import fastapi
        import pytest
        import sqlalchemy
        print("✅ All required packages are installed")
    except ImportError as e:
        print(f"❌ Error: Missing required package: {e}")
        print("Run: source venv/bin/activate && pip install -r requirements.txt")
        return False
    
    return True

def run_tests():
    """Run all tests with proper setup."""
    print("\n🚀 Starting test suite...")
    
    # Get virtual environment
    env = activate_venv()
    
    # Run tests using the virtual environment python directly
    test_command = "python -m pytest tests/ -v --tb=short"
    
    success = run_command(test_command, "Running all tests", env)
    
    if success:
        print("\n🎉 All tests completed successfully!")
    else:
        print("\n💥 Some tests failed. Check the output above for details.")
    
    return success

def run_specific_tests():
    """Run specific test categories."""
    print("\n🔬 Running specific test categories...")
    
    # Get virtual environment
    env = activate_venv()
    
    test_categories = [
        ("Unit tests", "python -m pytest tests/test_main.py::TestImageUpload -v"),
        ("Integration tests", "python -m pytest tests/test_main.py::TestIntegration -v"),
        ("OpenAPI validation", "python -m pytest tests/test_main.py::TestIntegration::test_api_specification_consistency -v"),
    ]
    
    all_success = True
    
    for category, command in test_categories:
        success = run_command(command, category, env)
        if not success:
            all_success = False
    
    return all_success

def run_service_test():
    """Test that the service can start and respond."""
    print("\n🌐 Testing service startup...")
    
    # Get virtual environment
    env = activate_venv()
    
    # Start service in background
    start_command = "python -m uvicorn app.main:app --port 8001 --no-access-log &"
    success = run_command(start_command, "Starting service", env)
    
    if not success:
        return False
    
    # Wait for service to start
    import time
    time.sleep(3)
    
    # Test service endpoints
    test_commands = [
        ("Testing root endpoint", "curl -s http://localhost:8001/ | python -c \"import sys, json; data=json.load(sys.stdin); print('Service:', data.get('service')); print('Version:', data.get('version'))\""),
        ("Testing OpenAPI endpoint", "curl -s http://localhost:8001/openapi.json | python -c \"import sys, json; data=json.load(sys.stdin); print('OpenAPI version:', data.get('openapi')); print('Title:', data.get('info', {}).get('title'))\""),
    ]
    
    all_success = True
    for description, command in test_commands:
        success = run_command(command, description, env)
        if not success:
            all_success = False
    
    # Stop service
    run_command("pkill -f 'uvicorn app.main:app'", "Stopping service")
    
    return all_success

def main():
    """Main test runner function."""
    print("🧪 Image Analysis Service Test Runner")
    print("=" * 50)
    
    # Check environment
    if not check_environment():
        print("\n❌ Environment check failed. Please fix the issues above.")
        sys.exit(1)
    
    # Run all tests
    test_success = run_tests()
    
    # Run specific test categories
    specific_success = run_specific_tests()
    
    # Test service startup
    service_success = run_service_test()
    
    # Summary
    print("\n" + "="*60)
    print("📊 TEST SUMMARY")
    print("="*60)
    print(f"Main test suite: {'✅ PASSED' if test_success else '❌ FAILED'}")
    print(f"Specific tests: {'✅ PASSED' if specific_success else '❌ FAILED'}")
    print(f"Service test: {'✅ PASSED' if service_success else '❌ FAILED'}")
    
    if test_success and specific_success and service_success:
        print("\n🎉 All tests passed! The service is ready for use.")
        sys.exit(0)
    else:
        print("\n💥 Some tests failed. Please check the output above.")
        sys.exit(1)

if __name__ == "__main__":
    main() 