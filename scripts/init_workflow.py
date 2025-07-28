#!/usr/bin/env python3
"""
Initialize the workflow system with the color analysis.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database import get_db, Analysis, AnalysisDependency
import json

def load_schema(file_path: str) -> dict:
    """Load JSON schema from file."""
    with open(file_path, 'r') as f:
        return json.load(f)

def init_workflow():
    """Initialize the workflow system."""
    print("Initializing workflow system...")
    
    db = next(get_db())
    try:
        # Load color analysis schema
        color_schema_path = "app/analyses/colors/v1/schema.json"
        if os.path.exists(color_schema_path):
            color_schema = load_schema(color_schema_path)
        else:
            # Default schema if file doesn't exist
            color_schema = {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": [
                        {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"},
                        {"type": "number", "minimum": 0, "maximum": 1}
                    ],
                    "minItems": 2,
                    "maxItems": 2
                }
            }
        
        # Check if color analysis already exists
        existing_analysis = db.query(Analysis).filter(
            Analysis.name == "colors",
            Analysis.version == "1"
        ).first()
        
        if not existing_analysis:
            # Create color analysis
            color_analysis = Analysis(
                name="colors",
                version="1",
                input_schema=None,  # No input schema for color analysis
                output_schema=color_schema,
                enabled=True
            )
            db.add(color_analysis)
            db.commit()
            print("✓ Added color analysis v1")
        else:
            print("✓ Color analysis v1 already exists")
        
        # Check for any existing dependencies
        existing_deps = db.query(AnalysisDependency).filter(
            AnalysisDependency.dependent_name == "colors",
            AnalysisDependency.dependent_version == "1"
        ).all()
        
        if not existing_deps:
            print("✓ No dependencies for color analysis")
        else:
            print(f"✓ Found {len(existing_deps)} dependencies for color analysis")
        
        print("Workflow system initialized successfully!")
        
    except Exception as e:
        print(f"Error initializing workflow: {e}")
        db.rollback()
        raise
    finally:
        db.close()

if __name__ == "__main__":
    init_workflow() 