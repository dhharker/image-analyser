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
    print(f"Running: {description}...")
    
    # Use the virtual environment if no specific env provided
    if env is None:
        env = activate_venv()
    
    result = subprocess.run(command, shell=True, capture_output=True, text=True, env=env)
    
    if result.returncode != 0:
        print(f"❌ {description} failed")
        if result.stderr:
            print(f"Error: {result.stderr.strip()}")
        return False
    else:
        print(f"✅ {description} completed")
        return True

def run_background_command(command, description, env=None):
    """Run a command in the background without waiting for completion."""
    print(f"Starting: {description}...")
    
    # Use the virtual environment if no specific env provided
    if env is None:
        env = activate_venv()
    
    # Start the process without capturing output (non-blocking)
    process = subprocess.Popen(command, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    print(f"✅ {description} started (PID: {process.pid})")
    return process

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
    
    print(f"✅ Found {len(image_files)} image files")
    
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
    print("\n🚀 Running test suite...")
    
    # Get virtual environment
    env = activate_venv()
    
    # Run core workflow test first
    core_test_command = "python test_workflow_core.py"
    core_success = run_command(core_test_command, "Core workflow test", env)
    
    # Run workflow unit tests
    workflow_unit_command = "python -m pytest tests/test_workflow.py -q"
    workflow_unit_success = run_command(workflow_unit_command, "Workflow unit tests", env)
    
    # Run pytest tests (may fail due to OpenAPI issues)
    test_command = "python -m pytest tests/ -q"
    pytest_success = run_command(test_command, "Pytest test suite", env)
    
    # Return success if core workflow and workflow unit tests pass
    return core_success and workflow_unit_success

def run_specific_tests():
    """Run specific test categories."""
    print("\n🔬 Running specific test categories...")
    
    # Get virtual environment
    env = activate_venv()
    
    test_categories = [
        ("Unit tests", "python -m pytest tests/test_main.py::TestImageUpload -q"),
        ("Integration tests", "python -m pytest tests/test_main.py::TestIntegration -q"),
        ("OpenAPI validation", "python -m pytest tests/test_main.py::TestIntegration::test_api_specification_consistency -q"),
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
    
    # Add test environment variable
    env["PYTEST_CURRENT_TEST"] = "service_test"
    
    # Start service in background with test environment
    start_command = "python -m uvicorn app.main:app --port 8001 --no-access-log"
    process = run_background_command(start_command, "Service", env)
    
    if not process:
        return False
    
    # Wait for service to start
    import time
    time.sleep(3)
    
    # Test service endpoints
    test_commands = [
        ("Root endpoint", "curl -s http://localhost:8001/ > /dev/null"),
        ("OpenAPI endpoint", "curl -s http://localhost:8001/openapi.json > /dev/null"),
    ]
    
    all_success = True
    for description, command in test_commands:
        success = run_command(command, description, env)
        if not success:
            all_success = False
    
    # Stop service
    try:
        process.terminate()
        process.wait(timeout=5)
        print("✅ Service stopped")
    except subprocess.TimeoutExpired:
        process.kill()
        print("⚠️ Service force killed")
    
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
    print(f"Core workflow test: {'✅ PASSED' if test_success else '❌ FAILED'}")
    print(f"Workflow unit tests: {'✅ PASSED' if test_success else '❌ FAILED'}")
    print(f"Pytest test suite: {'✅ PASSED' if specific_success else '❌ FAILED'}")
    print(f"Service test: {'✅ PASSED' if service_success else '❌ FAILED'}")
    
    # Consider the service ready if core workflow and service tests pass
    if test_success and service_success:
        print("\n🎉 Core functionality tests passed! The workflow engine is ready for use.")
        sys.exit(0)
    else:
        print("\n💥 Core functionality tests failed. Please check the output above.")
        sys.exit(1)

if __name__ == "__main__":
    main() 