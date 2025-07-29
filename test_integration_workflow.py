#!/usr/bin/env python3
"""
Integration test for the complete workflow system.
Tests the full pipeline from image loading to task completion.
"""

import os
import sys
import time
import sqlite3
import subprocess
import requests
from pathlib import Path

def check_database_state():
    """Check the current state of the database."""
    db_path = "image_analysis.db"
    if not os.path.exists(db_path):
        print("❌ Database file not found")
        return False
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Check images
    cursor.execute("SELECT COUNT(*) FROM images")
    image_count = cursor.fetchone()[0]
    print(f"📊 Images in database: {image_count}")
    
    # Check analyses
    cursor.execute("SELECT name, enabled FROM analyses")
    analyses = cursor.fetchall()
    print(f"📊 Analyses: {analyses}")
    
    # Check tasks
    cursor.execute("SELECT analysis_name, status, COUNT(*) FROM tasks GROUP BY analysis_name, status")
    tasks = cursor.fetchall()
    print(f"📊 Tasks: {tasks}")
    
    # Check results
    cursor.execute("SELECT analysis_name, COUNT(*) FROM results GROUP BY analysis_name")
    results = cursor.fetchall()
    print(f"📊 Results: {results}")
    
    conn.close()
    return True

def start_service():
    """Start the service in the background."""
    print("🚀 Starting service...")
    process = subprocess.Popen([
        sys.executable, "run_app.py", "--port", "8021", "--no-reload"
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    # Wait for service to start
    time.sleep(10)
    
    # Check if service is running
    try:
        response = requests.get("http://localhost:8021/", timeout=5)
        if response.status_code == 200:
            print("✅ Service started successfully")
            return process
        else:
            print(f"❌ Service returned status {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Service not responding: {e}")
        return None

def wait_for_completion(timeout=300):
    """Wait for all tasks to complete."""
    print(f"⏳ Waiting for completion (timeout: {timeout}s)...")
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            # Check workflow status
            response = requests.get("http://localhost:8021/workflow/status", timeout=5)
            if response.status_code == 200:
                status = response.json()
                pending = status.get("tasks", {}).get("pending", 0)
                running = status.get("tasks", {}).get("running", 0)
                completed = status.get("tasks", {}).get("completed", 0)
                failed = status.get("tasks", {}).get("failed", 0)
                
                print(f"📊 Status: Pending={pending}, Running={running}, Completed={completed}, Failed={failed}")
                
                if pending == 0 and running == 0:
                    print("✅ All tasks completed!")
                    return True
                
                if failed > 0:
                    print(f"❌ {failed} tasks failed!")
                    return False
            else:
                print(f"❌ Failed to get status: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Error checking status: {e}")
            return False
        
        time.sleep(5)
    
    print("❌ Timeout waiting for completion")
    return False

def verify_results():
    """Verify that all expected results are present."""
    print("🔍 Verifying results...")
    
    conn = sqlite3.connect("image_analysis.db")
    cursor = conn.cursor()
    
    # Get total images
    cursor.execute("SELECT COUNT(*) FROM images")
    total_images = cursor.fetchone()[0]
    
    # Get results by analysis
    cursor.execute("SELECT analysis_name, COUNT(*) FROM results GROUP BY analysis_name")
    results = dict(cursor.fetchall())
    
    # Get analyses
    cursor.execute("SELECT name FROM analyses WHERE enabled = 1")
    analyses = [row[0] for row in cursor.fetchall()]
    
    conn.close()
    
    print(f"📊 Total images: {total_images}")
    print(f"📊 Analyses: {analyses}")
    print(f"📊 Results: {results}")
    
    # Verify each analysis has results for all images
    success = True
    for analysis in analyses:
        expected_count = total_images
        actual_count = results.get(analysis, 0)
        
        if actual_count == expected_count:
            print(f"✅ {analysis}: {actual_count}/{expected_count} results")
        else:
            print(f"❌ {analysis}: {actual_count}/{expected_count} results")
            success = False
    
    return success

def cleanup():
    """Clean up test artifacts."""
    print("🧹 Cleaning up...")
    
    # Stop any running service
    try:
        subprocess.run(["pkill", "-f", "uvicorn.*app.main:app"], check=False)
    except:
        pass
    
    # Remove test database
    if os.path.exists("image_analysis.db"):
        os.remove("image_analysis.db")
        print("✅ Removed test database")

def main():
    """Run the integration test."""
    print("🧪 Integration Test: Complete Workflow")
    print("=" * 50)
    
    # Clean up first
    cleanup()
    
    # Check initial state
    print("\n📋 Initial database state:")
    check_database_state()
    
    # Start service
    process = start_service()
    if not process:
        print("❌ Failed to start service")
        return False
    
    try:
        # Wait for completion
        if not wait_for_completion():
            print("❌ Tasks did not complete successfully")
            return False
        
        # Verify results
        if not verify_results():
            print("❌ Results verification failed")
            return False
        
        print("\n🎉 Integration test passed!")
        return True
        
    finally:
        # Clean up
        if process:
            process.terminate()
            process.wait()
        cleanup()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 