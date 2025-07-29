import os
import importlib
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
from sqlalchemy.orm import Session
from app.database import Analysis, AnalysisDependency, get_db

logger = logging.getLogger(__name__)

class AnalysisRegistry:
    """Registry for managing analysis modules and their metadata."""
    
    def __init__(self):
        self.analyses_dir = Path("app/analyses")
        self.registered_analyses: Dict[str, Dict[str, Any]] = {}
    
    def discover_analyses(self) -> List[str]:
        """Discover all available analysis modules."""
        analyses = []
        
        if not self.analyses_dir.exists():
            logger.warning(f"Analyses directory not found: {self.analyses_dir}")
            return analyses
        
        for analysis_dir in self.analyses_dir.iterdir():
            if analysis_dir.is_dir():
                analyser_path = analysis_dir / "analyser.py"
                if analyser_path.exists():
                    analyses.append(analysis_dir.name)
        
        logger.info(f"Discovered {len(analyses)} analysis modules: {analyses}")
        return analyses
    
    def load_analysis_metadata(self, analysis_name: str) -> Optional[Dict[str, Any]]:
        """Load metadata for a specific analysis module."""
        try:
            # Import the analysis module
            module_path = f"app.analyses.{analysis_name}.analyser"
            module = importlib.import_module(module_path)
            
            # Get metadata from the module
            metadata = {
                "name": analysis_name,
                "input_schema": getattr(module, "input_schema", None),
                "output_schema": getattr(module, "output_schema", None),
                "dependencies": getattr(module, "dependencies", []),
                "enabled": getattr(module, "enabled", True),
                "description": getattr(module, "description", ""),
                "version": getattr(module, "version", "1.0.0"),
                "author": getattr(module, "author", ""),
                "tags": getattr(module, "tags", [])
            }
            
            logger.info(f"Loaded metadata for {analysis_name}: {metadata}")
            return metadata
            
        except ImportError as e:
            logger.error(f"Failed to import analysis module {analysis_name}: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to load metadata for {analysis_name}: {e}")
            return None
    
    def register_analysis(self, analysis_name: str, metadata: Dict[str, Any], db: Session) -> bool:
        """Register an analysis in the database."""
        try:
            # Check if analysis already exists
            existing = db.query(Analysis).filter(Analysis.name == analysis_name).first()
            
            if existing:
                # Update existing analysis
                existing.input_schema = metadata.get("input_schema")
                existing.output_schema = metadata.get("output_schema")
                existing.enabled = metadata.get("enabled", True)
                logger.info(f"Updated existing analysis: {analysis_name}")
            else:
                # Create new analysis
                analysis = Analysis(
                    name=analysis_name,
                    input_schema=metadata.get("input_schema"),
                    output_schema=metadata.get("output_schema"),
                    enabled=metadata.get("enabled", True)
                )
                db.add(analysis)
                logger.info(f"Registered new analysis: {analysis_name}")
            
            # Handle dependencies
            dependencies = metadata.get("dependencies", [])
            if dependencies:
                # Remove existing dependencies
                db.query(AnalysisDependency).filter(
                    AnalysisDependency.dependent_name == analysis_name
                ).delete()
                
                # Add new dependencies
                for dep_name in dependencies:
                    dependency = AnalysisDependency(
                        dependent_name=analysis_name,
                        dependency_name=dep_name
                    )
                    db.add(dependency)
                
                logger.info(f"Updated dependencies for {analysis_name}: {dependencies}")
            
            db.commit()
            return True
            
        except Exception as e:
            logger.error(f"Failed to register analysis {analysis_name}: {e}")
            db.rollback()
            return False
    
    def register_all_analyses(self) -> Dict[str, bool]:
        """Register all discovered analyses."""
        logger.info("Starting analysis registration...")
        
        # Discover analyses
        analysis_names = self.discover_analyses()
        results = {}
        
        # Get database session
        db = next(get_db())
        try:
            for analysis_name in analysis_names:
                # Load metadata
                metadata = self.load_analysis_metadata(analysis_name)
                if metadata:
                    # Register analysis
                    success = self.register_analysis(analysis_name, metadata, db)
                    results[analysis_name] = success
                    self.registered_analyses[analysis_name] = metadata
                else:
                    results[analysis_name] = False
                    logger.error(f"Failed to load metadata for {analysis_name}")
            
            logger.info(f"Analysis registration completed: {results}")
            return results
            
        finally:
            db.close()
    
    def get_registered_analyses(self) -> Dict[str, Dict[str, Any]]:
        """Get all registered analyses."""
        return self.registered_analyses.copy()
    
    def get_analysis_info(self, analysis_name: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific analysis."""
        return self.registered_analyses.get(analysis_name)

# Global registry instance
analysis_registry = AnalysisRegistry()

def register_analyses():
    """Register all analyses with the database."""
    return analysis_registry.register_all_analyses() 