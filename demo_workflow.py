#!/usr/bin/env python3
"""
Demonstration script showing the workflow engine in action.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import requests
import time
import json
import shutil
from pathlib import Path

def demo_workflow():
    """Demonstrate the workflow engine with an image upload."""
    print("🚀 Workflow Engine Demonstration")
    print("=" * 50)
    
    # Start the server (in a real scenario, this would be a separate process)
    from app.workflow.manager import WorkflowManager
    from app.database import get_db, Image
    
    try:
        # Initialize workflow
        workflow = WorkflowManager()
        workflow.start()
        
        print("✅ Workflow engine started")
        time.sleep(2)
        
        # Check initial status
        status = workflow.get_status()
        print(f"📊 Initial status: {status['tasks']['pending']} pending tasks")
        
        # Upload a sample image
        sample_image = "sample_images/0237-5917.jpg"
        if os.path.exists(sample_image):
            print(f"📤 Uploading sample image: {sample_image}")
            
            # Copy to uploads directory
            uploads_dir = "uploads"
            os.makedirs(uploads_dir, exist_ok=True)
            
            # Simulate image upload by copying to uploads
            upload_path = os.path.join(uploads_dir, "demo_image.jpg")
            shutil.copy2(sample_image, upload_path)
            
            # Create image record in database
            db = next(get_db())
            
            # Generate a simple hash for demo
            import hashlib
            with open(upload_path, 'rb') as f:
                image_hash = hashlib.sha256(f.read()).hexdigest()
            
            # Check if image already exists
            existing_image = db.query(Image).filter(Image.id == image_hash).first()
            
            if not existing_image:
                # Create image record
                image = Image(
                    id=image_hash,
                    original_filename="demo_image.jpg",
                    file_extension="jpg",
                    content_type="image/jpeg",
                    size_bytes=os.path.getsize(upload_path),
                    file_path=upload_path
                )
                db.add(image)
                db.commit()
                print(f"✅ Image uploaded with ID: {image_hash}")
            else:
                print(f"✅ Image already exists: {image_hash}")
            
            # Wait for task generation
            print("⏳ Waiting for task generation...")
            time.sleep(3)
            
            # Check workflow status
            status = workflow.get_status()
            print(f"📊 Status after upload: {status['tasks']['pending']} pending tasks")
            
            # Get analysis status for this image
            analysis_status = workflow.get_analysis_status(image_hash)
            print(f"🔍 Analysis status: {json.dumps(analysis_status, indent=2)}")
            
            # Wait for some processing
            print("⏳ Waiting for analysis processing...")
            time.sleep(10)
            
            # Check final status
            status = workflow.get_status()
            print(f"📊 Final status: {status['tasks']['completed']} completed tasks")
            
            # Get final analysis status
            analysis_status = workflow.get_analysis_status(image_hash)
            print(f"🔍 Final analysis status: {json.dumps(analysis_status, indent=2)}")
            
            db.close()
            
        else:
            print(f"❌ Sample image not found: {sample_image}")
        
        # Stop workflow
        workflow.stop()
        print("✅ Workflow engine stopped")
        
        print("\n🎉 Demonstration completed successfully!")
        
    except Exception as e:
        print(f"❌ Demonstration failed: {e}")
        raise

if __name__ == "__main__":
    demo_workflow() 