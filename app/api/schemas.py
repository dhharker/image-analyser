from fastapi import APIRouter, HTTPException
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

@router.get("/{analysis_name}/schema.json")
async def get_analysis_schema(analysis_name: str):
    """
    Get the output schema for a specific analysis.
    
    Args:
        analysis_name: Name of the analysis (e.g., 'colors', 'brightness')
        
    Returns:
        JSON schema for the analysis output
    """
    # Validate analysis name (basic security check)
    if not analysis_name.replace("_", "").replace("-", "").isalnum():
        raise HTTPException(
            status_code=400,
            detail="Invalid analysis name. Only alphanumeric characters, underscores, and hyphens are allowed."
        )
    
    # Look for schema file
    schema_path = Path(f"app/analyses/{analysis_name}/schema.json")
    
    if not schema_path.exists():
        # Try to get schema from analysis metadata
        try:
            from app.analysis_registry import analysis_registry
            analysis_info = analysis_registry.get_analysis_info(analysis_name)
            
            if analysis_info and analysis_info.get("output_schema"):
                return analysis_info["output_schema"]
            else:
                raise HTTPException(
                    status_code=404,
                    detail=f"Schema not found for analysis '{analysis_name}'"
                )
        except Exception as e:
            logger.error(f"Failed to get schema for {analysis_name}: {e}")
            raise HTTPException(
                status_code=404,
                detail=f"Schema not found for analysis '{analysis_name}'"
            )
    
    try:
        with open(schema_path, "r") as f:
            schema = json.load(f)
        return schema
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in schema file for {analysis_name}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Invalid schema format for analysis '{analysis_name}'"
        )
    except Exception as e:
        logger.error(f"Failed to read schema file for {analysis_name}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read schema for analysis '{analysis_name}'"
        ) 