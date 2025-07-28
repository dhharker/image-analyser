#!/usr/bin/env python3
"""
Simple test script to verify the workflow engine works.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.workflow.manager import WorkflowManager
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

def test_workflow():
    """Test the workflow engine."""
    print("Testing workflow engine...")
    
    try:
        # Create workflow manager
        workflow = WorkflowManager()
        
        # Start workflow
        workflow.start()
        
        # Wait a bit for initialization
        time.sleep(5)
        
        # Get status
        status = workflow.get_status()
        print(f"Workflow status: {status}")
        
        # Wait for some processing
        print("Waiting for task processing...")
        time.sleep(10)
        
        # Get updated status
        status = workflow.get_status()
        print(f"Updated workflow status: {status}")
        
        # Stop workflow
        workflow.stop()
        
        print("✓ Workflow test completed successfully!")
        
    except Exception as e:
        print(f"✗ Workflow test failed: {e}")
        raise

if __name__ == "__main__":
    test_workflow() 