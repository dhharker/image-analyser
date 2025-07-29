#!/usr/bin/env python3
"""
Script to run the Image Analysis Service.

This script automatically activates the virtual environment and starts the FastAPI app.
"""

import os
import sys
import subprocess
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
    
    # Check if requirements are installed by trying to import them
    try:
        # Temporarily modify sys.path to include the virtual environment
        venv_site_packages = Path("venv/lib/python3.12/site-packages")
        if venv_site_packages.exists():
            sys.path.insert(0, str(venv_site_packages))
        
        # Try to import key dependencies
        import fastapi
        import uvicorn
        import sqlalchemy
        import yaml
        import numpy
        
        print("✅ All required packages are installed")
        return True
        
    except ImportError as e:
        print(f"❌ Error: Missing required package: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def run_app(host="127.0.0.1", port=8000, reload=True):
    """Run the FastAPI application."""
    print("🚀 Starting Image Analysis Service...")
    print(f"📍 Server will be available at: http://{host}:{port}")
    print("📚 API documentation will be available at: http://{host}:{port}/docs")
    print("🔧 OpenAPI specification at: http://{host}:{port}/openapi.json")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 60)
    
    # Get virtual environment
    env = activate_venv()
    
    # Build uvicorn command using virtual environment Python
    venv_python = Path("venv/bin/python")
    if not venv_python.exists():
        print("❌ Error: Virtual environment Python not found")
        return False
    
    cmd = [
        str(venv_python), "-m", "uvicorn", 
        "app.main:app",
        "--host", host,
        "--port", str(port)
    ]
    
    if reload:
        cmd.append("--reload")
    
    # Run the app
    try:
        subprocess.run(cmd, env=env, check=True)
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error starting server: {e}")
        return False
    
    return True

def main():
    """Main function to run the app."""
    print("🧪 Image Analysis Service")
    print("=" * 40)
    
    # Check environment
    if not check_environment():
        print("\n❌ Environment check failed. Please fix the issues above.")
        sys.exit(1)
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description="Run the Image Analysis Service")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to (default: 8000)")
    parser.add_argument("--no-reload", action="store_true", help="Disable auto-reload on file changes")
    
    args = parser.parse_args()
    
    # Run the app
    success = run_app(
        host=args.host,
        port=args.port,
        reload=not args.no_reload
    )
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main() 