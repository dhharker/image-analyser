import yaml
import os
from typing import Dict, Any

class WorkflowConfig:
    """Configuration management for the workflow engine."""
    
    def __init__(self, config_path: str = "config/workflow.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not os.path.exists(self.config_path):
            # Return default configuration
            return {
                "workflow": {
                    "max_cpu_workers": 1,
                    "max_gpu_workers": 1,
                    "task_batch_size": 10,
                    "worker_heartbeat_interval": 30,
                    "task_timeout": 300,
                    "dependency_check_interval": 10
                },
                "resources": {
                    "cpu": {
                        "max_concurrent": 4,
                        "memory_limit": "2GB"
                    },
                    "gpu": {
                        "max_concurrent": 1,
                        "memory_limit": "4GB",
                        "device_ids": [0]
                    }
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
    
    def get_workflow_setting(self, key: str, default=None):
        """Get workflow-specific setting."""
        return self.get(f"workflow.{key}", default)
    
    def get_resource_setting(self, resource_type: str, key: str, default=None):
        """Get resource-specific setting."""
        return self.get(f"resources.{resource_type}.{key}", default)
    
    @property
    def max_cpu_workers(self) -> int:
        return self.get_workflow_setting("max_cpu_workers", 1)
    
    @property
    def max_gpu_workers(self) -> int:
        return self.get_workflow_setting("max_gpu_workers", 1)
    
    @property
    def task_batch_size(self) -> int:
        return self.get_workflow_setting("task_batch_size", 10)
    
    @property
    def worker_heartbeat_interval(self) -> int:
        return self.get_workflow_setting("worker_heartbeat_interval", 30)
    
    @property
    def task_timeout(self) -> int:
        return self.get_workflow_setting("task_timeout", 300)
    
    @property
    def dependency_check_interval(self) -> int:
        return self.get_workflow_setting("dependency_check_interval", 10) 