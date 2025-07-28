#!/usr/bin/env python3
"""
Simple test to verify the workflow engine works with the FastAPI app.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import requests
import time
import json

def test_workflow_endpoints():
    """Test the workflow endpoints."""
    print("Testing workflow endpoints...")
    
    # Start the server (this would normally be done separately)
    # For now, we'll just test the workflow manager directly
    
    from app.workflow.manager import WorkflowManager
    
    try:
        # Create workflow manager
        workflow = WorkflowManager()
        
        # Start workflow
        workflow.start()
        
        # Wait for initialization
        time.sleep(3)
        
        # Get status
        status = workflow.get_status()
        print(f"Workflow status: {json.dumps(status, indent=2)}")
        
        # Test with a sample image
        from app.database import get_db, Image
        db = next(get_db())
        
        # Get first image if any exists
        image = db.query(Image).first()
        if image:
            print(f"Testing with image: {image.id}")
            analysis_status = workflow.get_analysis_status(image.id)
            print(f"Analysis status: {json.dumps(analysis_status, indent=2)}")
        else:
            print("No images found in database")
        
        db.close()
        
        # Stop workflow
        workflow.stop()
        
        print("✓ Workflow endpoints test completed successfully!")
        
    except Exception as e:
        print(f"✗ Workflow endpoints test failed: {e}")
        raise

if __name__ == "__main__":
    test_workflow_endpoints() 