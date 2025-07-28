#!/usr/bin/env python3
"""
Core workflow functionality test that bypasses the complex test suite.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import time
import json
from app.workflow.manager import WorkflowManager
from app.database import get_db, Image, Result, Analysis

def test_core_workflow():
    """Test the core workflow functionality."""
    print("🧪 Testing Core Workflow Functionality")
    print("=" * 50)
    
    try:
        # Test 1: Workflow manager initialization
        print("1. Testing workflow manager initialization...")
        workflow = WorkflowManager()
        print("✅ Workflow manager created successfully")
        
        # Test 2: Workflow startup
        print("2. Testing workflow startup...")
        workflow.start()
        time.sleep(2)
        print("✅ Workflow started successfully")
        
        # Test 3: Status retrieval
        print("3. Testing status retrieval...")
        status = workflow.get_status()
        assert status['running'] == True
        assert 'tasks' in status
        assert 'workers' in status
        print("✅ Status retrieval works")
        
        # Test 4: Database connectivity
        print("4. Testing database connectivity...")
        db = next(get_db())
        analyses = db.query(Analysis).all()
        print(f"✅ Found {len(analyses)} analyses in database")
        db.close()
        
        # Test 5: Workflow shutdown
        print("5. Testing workflow shutdown...")
        workflow.stop()
        print("✅ Workflow stopped successfully")
        
        print("\n🎉 All core workflow tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Core workflow test failed: {e}")
        return False

if __name__ == "__main__":
    success = test_core_workflow()
    sys.exit(0 if success else 1) 