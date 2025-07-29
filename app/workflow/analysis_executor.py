import importlib
import json
import os
from typing import Dict, Any, Optional
from sqlalchemy.orm import Session
from app.database import Analysis, Task
from app.workflow.dependency_manager import DependencyManager
import logging

logger = logging.getLogger(__name__)

class AnalysisExecutor:
    """Executes analysis modules with dependency inputs."""
    
    def __init__(self, dependency_manager: DependencyManager):
        self.dependency_manager = dependency_manager
        self.analysis_cache = {}  # Cache loaded analysis modules
    
    def execute_task(self, task: Task, db: Session) -> Dict[str, Any]:
        """Execute a task and return the result."""
        logger.info(f"Executing task {task.id}: {task.analysis_name}")
        
        try:
            # Get analysis configuration
            analysis = db.query(Analysis).filter(
                Analysis.name == task.analysis_name
            ).first()
            
            if not analysis:
                raise ValueError(f"Analysis {task.analysis_name} not found")
            
            # Get dependency inputs
            dependency_inputs = self.dependency_manager.get_dependency_inputs(
                task.image_id, task.analysis_name, db
            )
            
            # Prepare inputs
            inputs = self._prepare_inputs(task, dependency_inputs, db)
            
            # Validate inputs against schema if provided
            if analysis.input_schema:
                self._validate_inputs(inputs, analysis.input_schema)
            
            # Execute analysis
            result = self._execute_analysis(task.analysis_name, inputs)
            
            # Validate output against schema
            if analysis.output_schema:
                self._validate_output(result, analysis.output_schema)
            
            logger.info(f"Task {task.id} completed successfully")
            return result
            
        except Exception as e:
            logger.error(f"Task {task.id} failed: {str(e)}")
            raise
    
    def _prepare_inputs(self, task: Task, dependency_inputs: Dict[str, Any], db: Session) -> Dict[str, Any]:
        """Prepare inputs for analysis execution."""
        # Get image path
        from app.database import Image
        image = db.query(Image).filter(Image.id == task.image_id).first()
        if not image:
            raise ValueError(f"Image {task.image_id} not found")
        
        # Build inputs with image path and dependencies
        inputs = {
            "image_path": image.file_path
        }
        
        # Add dependency inputs with analysis names as keys
        inputs.update(dependency_inputs)
        
        return inputs
    
    def _execute_analysis(self, analysis_name: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Execute an analysis module."""
        # Load analysis module
        module_path = f"app.analyses.{analysis_name}.analyser"
        
        try:
            if module_path not in self.analysis_cache:
                module = importlib.import_module(module_path)
                self.analysis_cache[module_path] = module
            
            module = self.analysis_cache[module_path]
            
            # Look for the analysis function - try different naming patterns
            analysis_functions = [
                f'analyse_image_{analysis_name}',  # analyse_image_colors, analyse_image_brightness
                'analyse_image',  # Generic function
                'analyze_image',  # Alternative spelling
                'process_image'   # Generic processing function
            ]
            
            result = None
            for func_name in analysis_functions:
                if hasattr(module, func_name):
                    func = getattr(module, func_name)
                    if func_name == 'analyse_image':
                        # Generic function takes full inputs dict
                        result = func(inputs)
                    else:
                        # Specific functions take image_path
                        result = func(inputs["image_path"])
                    break
            
            if result is None:
                raise ValueError(f"No analysis function found in {module_path}. Expected one of: {analysis_functions}")
            
            # Handle error results
            if isinstance(result, dict) and "error" in result:
                raise ValueError(result["error"])
            
            return result
            
        except ImportError as e:
            raise ValueError(f"Could not load analysis module {module_path}: {str(e)}")
        except Exception as e:
            raise ValueError(f"Analysis execution failed: {str(e)}")
    
    def _validate_inputs(self, inputs: Dict[str, Any], schema: Dict[str, Any]):
        """Validate inputs against JSON schema."""
        # Simple validation for now - can be enhanced with jsonschema library
        if not isinstance(inputs, dict):
            raise ValueError("Inputs must be a dictionary")
        
        # Check required fields
        if "properties" in schema:
            for field_name, field_schema in schema["properties"].items():
                if field_name in schema.get("required", []):
                    if field_name not in inputs:
                        raise ValueError(f"Required field '{field_name}' missing from inputs")
    
    def _validate_output(self, output: Any, schema: Dict[str, Any]):
        """Validate output against JSON schema."""
        # Simple validation for now - can be enhanced with jsonschema library
        if schema.get("type") == "array" and not isinstance(output, list):
            raise ValueError("Output must be an array")
        
        if schema.get("type") == "object" and not isinstance(output, dict):
            raise ValueError("Output must be an object")
    
    def get_analysis_module_path(self, analysis_name: str) -> str:
        """Get the file path for an analysis module."""
        return f"app/analyses/{analysis_name}/analyser.py"
    
    def analysis_module_exists(self, analysis_name: str) -> bool:
        """Check if an analysis module exists."""
        module_path = self.get_analysis_module_path(analysis_name)
        return os.path.exists(module_path)
    
    def list_available_analyses(self) -> Dict[str, list]:
        """List all available analysis modules."""
        analyses = {}
        analyses_dir = "app/analyses"
        
        if not os.path.exists(analyses_dir):
            return analyses
        
        for analysis_name in os.listdir(analyses_dir):
            analysis_path = os.path.join(analyses_dir, analysis_name)
            if os.path.isdir(analysis_path):
                analyser_path = os.path.join(analysis_path, "analyser.py")
                if os.path.exists(analyser_path):
                    analyses[analysis_name] = ["latest"]
        
        return analyses 