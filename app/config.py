import yaml
import os
from typing import Dict, Any

class AppConfig:
    """Configuration management for the application."""
    
    def __init__(self, config_path: str = "config/app.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not os.path.exists(self.config_path):
            # Return default configuration
            return {
                "convenience": {
                    "auto_populate_database": False
                }
            }
        
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def get(self, key: str, default=None):
        """Get configuration value using dot notation."""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    @property
    def auto_populate_database(self) -> bool:
        """Get the auto_populate_database setting."""
        convenience = self.get("convenience", [])
        if isinstance(convenience, list):
            for item in convenience:
                if isinstance(item, dict) and item.get("auto_populate_database") is not None:
                    return item["auto_populate_database"]
        return False 