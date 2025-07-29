#!/usr/bin/env python3
"""
Comprehensive unit tests for the workflow engine components.
"""

import pytest
import tempfile
import os
import json
import time
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timezone

from app.workflow.config import WorkflowConfig
from app.workflow.dependency_manager import DependencyManager
from app.workflow.task_queue import TaskQueue
from app.workflow.analysis_executor import AnalysisExecutor
from app.workflow.worker import WorkerProcess, WorkerPool
from app.workflow.manager import WorkflowManager
from app.database import (
    Task, TaskStatus, ResourceType, Worker, WorkerStatus, WorkerType,
    Analysis, Image, Result, AnalysisDependency
)


class TestWorkflowConfig:
    """Test the workflow configuration management."""
    
    def test_default_config(self):
        """Test default configuration when no file exists."""
        with patch('os.path.exists', return_value=False):
            config = WorkflowConfig("nonexistent.yaml")
            
            assert config.max_cpu_workers == 4
            assert config.max_gpu_workers == 1
            assert config.task_batch_size == 10
            assert config.worker_heartbeat_interval == 30
            assert config.task_timeout == 300
            assert config.dependency_check_interval == 10
    
    def test_load_config_from_file(self):
        """Test loading configuration from YAML file."""
        config_data = {
            "workflow": {
                "max_cpu_workers": 8,
                "max_gpu_workers": 2,
                "task_batch_size": 20,
                "worker_heartbeat_interval": 60,
                "task_timeout": 600,
                "dependency_check_interval": 15
            },
            "resources": {
                "cpu": {
                    "max_concurrent": 8,
                    "memory_limit": "4GB"
                },
                "gpu": {
                    "max_concurrent": 2,
                    "memory_limit": "8GB",
                    "device_ids": [0, 1]
                }
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            import yaml
            yaml.dump(config_data, f)
            config_path = f.name
        
        try:
            config = WorkflowConfig(config_path)
            
            assert config.max_cpu_workers == 8
            assert config.max_gpu_workers == 2
            assert config.task_batch_size == 20
            assert config.worker_heartbeat_interval == 60
            assert config.task_timeout == 600
            assert config.dependency_check_interval == 15
            
            assert config.get_resource_setting("cpu", "max_concurrent") == 8
            assert config.get_resource_setting("gpu", "memory_limit") == "8GB"
            
        finally:
            os.unlink(config_path)
    
    def test_get_methods(self):
        """Test the get methods for configuration values."""
        config = WorkflowConfig()
        
        # Test dot notation access
        assert config.get("workflow.max_cpu_workers") == 4
        assert config.get("nonexistent.key", "default") == "default"
        
        # Test workflow-specific getters
        assert config.get_workflow_setting("max_cpu_workers") == 4
        assert config.get_workflow_setting("nonexistent", 10) == 10
        
        # Test resource-specific getters
        assert config.get_resource_setting("cpu", "max_concurrent") == 4
        assert config.get_resource_setting("gpu", "nonexistent", "default") == "default"


class TestDependencyManager:
    """Test the dependency management system."""
    
    def setup_method(self):
        """Set up test dependencies."""
        self.dependency_manager = DependencyManager()
        self.mock_db = Mock()
    
    def test_build_dependency_graph(self):
        """Test building the dependency graph from database."""
        # Mock analyses
        analysis1 = Mock()
        analysis1.name = "face-detector"
        analysis1.version = "1"
        
        analysis2 = Mock()
        analysis2.name = "species-classifier"
        analysis2.version = "1"
        
        # Mock dependency
        dependency = Mock()
        dependency.dependent_name = "species-classifier"
        dependency.dependent_version = "1"
        dependency.dependency_name = "face-detector"
        dependency.dependency_version = "1"
        
        # Setup mock queries
        self.mock_db.query.return_value.filter.return_value.all.return_value = [analysis1, analysis2]
        self.mock_db.query.return_value.all.return_value = [dependency]
        
        # Build graph
        self.dependency_manager.build_dependency_graph(self.mock_db)
        
        # Verify dependency map
        assert ("species-classifier", "1") in self.dependency_manager.dependency_map
        assert ("face-detector", "1") in self.dependency_manager.dependency_map
        
        # Verify dependencies
        deps = self.dependency_manager.get_dependencies("species-classifier", "1")
        assert len(deps) == 1
        assert deps[0] == ("face-detector", "1")
        
        # Verify reverse map
        dependents = self.dependency_manager.get_dependents("face-detector", "1")
        assert len(dependents) == 1
        assert dependents[0] == ("species-classifier", "1")
    
    def test_is_task_ready_no_dependencies(self):
        """Test task readiness when no dependencies exist."""
        # Setup dependency map
        self.dependency_manager.dependency_map[("colors", "1")] = []
        
        # Mock result query (no results needed for independent task)
        self.mock_db.query.return_value.filter.return_value.first.return_value = None
        
        # Test readiness
        ready = self.dependency_manager.is_task_ready("image1", "colors", "1", self.mock_db)
        assert ready == True
    
    def test_is_task_ready_with_dependencies(self):
        """Test task readiness when dependencies exist."""
        # Setup dependency map
        self.dependency_manager.dependency_map[("species-classifier", "1")] = [("face-detector", "1")]
        
        # Mock completed dependency result
        mock_result = Mock()
        mock_result.completed_successfully = True
        self.mock_db.query.return_value.filter.return_value.first.return_value = mock_result
        
        # Test readiness
        ready = self.dependency_manager.is_task_ready("image1", "species-classifier", "1", self.mock_db)
        assert ready == True
    
    def test_is_task_ready_dependency_not_completed(self):
        """Test task readiness when dependency is not completed."""
        # Setup dependency map
        self.dependency_manager.dependency_map[("species-classifier", "1")] = [("face-detector", "1")]
        
        # Mock no result (dependency not completed)
        self.mock_db.query.return_value.filter.return_value.first.return_value = None
        
        # Test readiness
        ready = self.dependency_manager.is_task_ready("image1", "species-classifier", "1", self.mock_db)
        assert ready == False
    
    def test_get_dependency_inputs(self):
        """Test getting dependency inputs for a task."""
        # Setup dependency map
        self.dependency_manager.dependency_map[("species-classifier", "1")] = [("face-detector", "1")]
        
        # Mock completed dependency result
        mock_result = Mock()
        mock_result.completed_successfully = True
        mock_result.document = {"faces": [[100, 120], [200, 100]]}
        self.mock_db.query.return_value.filter.return_value.first.return_value = mock_result
        
        # Get inputs
        inputs = self.dependency_manager.get_dependency_inputs("image1", "species-classifier", "1", self.mock_db)
        
        assert "face-detector" in inputs
        assert inputs["face-detector"] == {"faces": [[100, 120], [200, 100]]}
    
    def test_detect_circular_dependencies(self):
        """Test circular dependency detection."""
        # Setup circular dependency
        self.dependency_manager.dependency_map = {
            ("A", "1"): [("B", "1")],
            ("B", "1"): [("C", "1")],
            ("C", "1"): [("A", "1")]
        }
        
        cycles = self.dependency_manager.detect_circular_dependencies()
        assert len(cycles) > 0
        
        # Test no circular dependencies
        self.dependency_manager.dependency_map = {
            ("A", "1"): [("B", "1")],
            ("B", "1"): [("C", "1")],
            ("C", "1"): []
        }
        
        cycles = self.dependency_manager.detect_circular_dependencies()
        assert len(cycles) == 0


class TestTaskQueue:
    """Test the task queue management system."""
    
    def setup_method(self):
        """Set up test dependencies."""
        self.dependency_manager = Mock()
        self.task_queue = TaskQueue(self.dependency_manager)
        self.mock_db = Mock()
    
    def test_generate_missing_tasks(self):
        """Test generating missing tasks."""
        # Mock images and analyses
        mock_image = Mock()
        mock_image.id = "image1"
        
        mock_analysis = Mock()
        mock_analysis.name = "colors"
        mock_analysis.version = "1"
        
        # Mock database queries
        self.mock_db.query.return_value.all.return_value = [mock_image]
        self.mock_db.query.return_value.filter.return_value.all.return_value = [mock_analysis]
        self.mock_db.query.return_value.filter.return_value.first.return_value = None  # No existing result
        
        # Generate tasks
        tasks_created = self.task_queue.generate_missing_tasks(self.mock_db)
        
        assert tasks_created == 1
        self.mock_db.add.assert_called_once()
        self.mock_db.commit.assert_called_once()
    
    def test_determine_resource_type(self):
        """Test resource type determination."""
        # CPU analysis
        assert self.task_queue._determine_resource_type("colors") == ResourceType.CPU
        
        # GPU analysis
        assert self.task_queue._determine_resource_type("deep-learning") == ResourceType.GPU
        assert self.task_queue._determine_resource_type("tensorflow-model") == ResourceType.GPU
        assert self.task_queue._determine_resource_type("neural-network") == ResourceType.GPU
    
    def test_update_ready_tasks(self):
        """Test updating ready task queues."""
        # Mock pending task
        mock_task = Mock()
        mock_task.image_id = "image1"
        mock_task.analysis_name = "colors"
        mock_task.analysis_version = "1"
        mock_task.resource_type = ResourceType.CPU
        
        # Mock database query
        self.mock_db.query.return_value.filter.return_value.all.return_value = [mock_task]
        
        # Mock dependency manager
        self.dependency_manager.is_task_ready.return_value = True
        
        # Update ready tasks
        self.task_queue.update_ready_tasks(self.mock_db)
        
        # Verify task was added to ready queue
        assert len(self.task_queue.ready_tasks[ResourceType.CPU]) == 1
        assert mock_task.status == TaskStatus.READY
    
    def test_get_next_task(self):
        """Test getting next task from queue."""
        # Add task to ready queue
        mock_task = Mock()
        self.task_queue.ready_tasks[ResourceType.CPU].append(mock_task)
        
        # Get next task
        task = self.task_queue.get_next_task(ResourceType.CPU)
        
        assert task == mock_task
        assert len(self.task_queue.ready_tasks[ResourceType.CPU]) == 0
    
    def test_mark_task_running(self):
        """Test marking task as running."""
        mock_task = Mock()
        mock_task.id = 1
        
        # Mock timestamp query
        self.mock_db.query.return_value.first.return_value = [datetime.now(timezone.utc)]
        
        self.task_queue.mark_task_running(mock_task, "worker1", self.mock_db)
        
        assert mock_task.status == TaskStatus.RUNNING
        assert mock_task.worker_id == "worker1"
        assert mock_task.id in self.task_queue.running_tasks
    
    def test_mark_task_completed(self):
        """Test marking task as completed."""
        mock_task = Mock()
        mock_task.id = 1
        mock_task.image_id = "image1"
        mock_task.analysis_name = "colors"
        mock_task.analysis_version = "1"
        
        # Mock database queries
        self.mock_db.query.return_value.filter.return_value.first.return_value = mock_task
        self.mock_db.query.return_value.first.return_value = [datetime.now(timezone.utc)]
        
        result_document = [["#ff0000", 0.5], ["#00ff00", 0.3]]
        
        self.task_queue.mark_task_completed(1, result_document, self.mock_db)
        
        assert mock_task.status == TaskStatus.COMPLETED
        self.mock_db.add.assert_called()  # Should add Result
        self.mock_db.commit.assert_called()
    
    def test_mark_task_failed(self):
        """Test marking task as failed."""
        mock_task = Mock()
        mock_task.id = 1
        mock_task.image_id = "image1"
        mock_task.analysis_name = "colors"
        mock_task.analysis_version = "1"
        
        # Mock database queries
        self.mock_db.query.return_value.filter.return_value.first.return_value = mock_task
        self.mock_db.query.return_value.first.return_value = [datetime.now(timezone.utc)]
        
        self.task_queue.mark_task_failed(1, "Analysis failed", self.mock_db)
        
        assert mock_task.status == TaskStatus.FAILED
        assert mock_task.error_message == "Analysis failed"
        self.mock_db.add.assert_called()  # Should add Result
        self.mock_db.commit.assert_called()
    
    def test_recover_running_tasks(self):
        """Test recovering running tasks on restart."""
        mock_task = Mock()
        mock_task.status = TaskStatus.RUNNING
        mock_task.worker_id = "worker1"
        mock_task.started_at = datetime.now(timezone.utc)
        
        # Mock database query
        self.mock_db.query.return_value.filter.return_value.all.return_value = [mock_task]
        
        self.task_queue.recover_running_tasks(self.mock_db)
        
        assert mock_task.status == TaskStatus.PENDING
        assert mock_task.worker_id is None
        assert mock_task.started_at is None
        self.mock_db.add.assert_called_with(mock_task)
        self.mock_db.commit.assert_called()
    
    def test_get_queue_stats(self):
        """Test getting queue statistics."""
        # Add some tasks to queues
        self.task_queue.ready_tasks[ResourceType.CPU].append(Mock())
        self.task_queue.ready_tasks[ResourceType.CPU].append(Mock())
        self.task_queue.ready_tasks[ResourceType.GPU].append(Mock())
        self.task_queue.running_tasks[1] = Mock()
        
        stats = self.task_queue.get_queue_stats()
        
        assert stats["cpu_ready"] == 2
        assert stats["gpu_ready"] == 1
        assert stats["running"] == 1


class TestAnalysisExecutor:
    """Test the analysis execution system."""
    
    def setup_method(self):
        """Set up test dependencies."""
        self.dependency_manager = Mock()
        self.executor = AnalysisExecutor(self.dependency_manager)
        self.mock_db = Mock()
    
    def test_prepare_inputs(self):
        """Test preparing inputs for analysis execution."""
        # Mock task
        mock_task = Mock()
        mock_task.image_id = "image1"
        mock_task.analysis_name = "colors"
        mock_task.analysis_version = "1"
        
        # Mock image
        mock_image = Mock()
        mock_image.file_path = "/path/to/image.jpg"
        
        # Mock dependency inputs
        dependency_inputs = {"face-detector": {"faces": [[100, 120]]}}
        
        # Mock database query
        self.mock_db.query.return_value.filter.return_value.first.return_value = mock_image
        
        inputs = self.executor._prepare_inputs(mock_task, dependency_inputs, self.mock_db)
        
        assert inputs["image_path"] == "/path/to/image.jpg"
        assert inputs["face-detector"] == {"faces": [[100, 120]]}
    
    def test_validate_inputs(self):
        """Test input validation."""
        schema = {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "face-detector": {"type": "object"}
            },
            "required": ["image_path"]
        }
        
        # Valid inputs
        valid_inputs = {
            "image_path": "/path/to/image.jpg",
            "face-detector": {"faces": []}
        }
        
        # Should not raise exception
        self.executor._validate_inputs(valid_inputs, schema)
        
        # Invalid inputs (missing required field)
        invalid_inputs = {
            "face-detector": {"faces": []}
        }
        
        with pytest.raises(ValueError, match="Required field 'image_path' missing"):
            self.executor._validate_inputs(invalid_inputs, schema)
    
    def test_validate_output(self):
        """Test output validation."""
        # Array schema
        array_schema = {"type": "array"}
        valid_array = [["#ff0000", 0.5]]
        self.executor._validate_output(valid_array, array_schema)
        
        invalid_array = {"colors": [["#ff0000", 0.5]]}
        with pytest.raises(ValueError, match="Output must be an array"):
            self.executor._validate_output(invalid_array, array_schema)
        
        # Object schema
        object_schema = {"type": "object"}
        valid_object = {"result": "success"}
        self.executor._validate_output(valid_object, object_schema)
        
        invalid_object = ["result"]
        with pytest.raises(ValueError, match="Output must be an object"):
            self.executor._validate_output(invalid_object, object_schema)
    
    def test_analysis_module_exists(self):
        """Test checking if analysis module exists."""
        with patch('os.path.exists') as mock_exists:
            mock_exists.return_value = True
            assert self.executor.analysis_module_exists("colors", "1") == True
            
            mock_exists.return_value = False
            assert self.executor.analysis_module_exists("nonexistent", "1") == False
    
    def test_list_available_analyses(self):
        """Test listing available analysis modules."""
        with patch('os.path.exists', return_value=True), \
             patch('os.listdir') as mock_listdir, \
             patch('os.path.isdir', return_value=True):
            
            # Mock directory structure
            mock_listdir.side_effect = [
                ["colors", "faces"],  # analyses directory
                ["v1", "v2"],        # colors directory
                ["analyser.py"],      # v1 directory
                ["v1"],              # faces directory
                ["analyser.py"]       # v1 directory
            ]
            
            analyses = self.executor.list_available_analyses()
            
            assert "colors" in analyses
            # The mock setup creates both v1 and v2 directories for colors
            assert "1" in analyses["colors"]
            assert "2" in analyses["colors"]


class TestWorkerProcess:
    """Test the worker process functionality."""
    
    def setup_method(self):
        """Set up test dependencies."""
        self.task_queue = Mock()
        self.analysis_executor = Mock()
        self.config = Mock()
        self.config.worker_heartbeat_interval = 30
        
        self.worker = WorkerProcess(
            "worker1", WorkerType.CPU, self.task_queue, 
            self.analysis_executor, self.config
        )
    
    def test_worker_initialization(self):
        """Test worker initialization."""
        assert self.worker.worker_id == "worker1"
        assert self.worker.worker_type == WorkerType.CPU
        assert self.worker.running == False
        assert self.worker.current_task is None
    
    def test_start_stop_worker(self):
        """Test starting and stopping worker."""
        # Start worker
        self.worker.start()
        assert self.worker.running == True
        assert self.worker.thread is not None
        assert self.worker.thread.is_alive()
        
        # Stop worker
        self.worker.stop()
        assert self.worker.running == False
        # Thread should be stopped (but we can't easily test this in unit tests)
    
    def test_execute_task_success(self):
        """Test successful task execution."""
        # Mock task
        mock_task = Mock()
        mock_task.id = 1
        
        # Mock database session
        mock_db = Mock()
        
        # Mock analysis executor
        self.analysis_executor.execute_task.return_value = {"result": "success"}
        
        # Mock database queries
        mock_db.query.return_value.first.return_value = [datetime.now(timezone.utc)]
        
        with patch('app.workflow.worker.get_db') as mock_get_db:
            mock_get_db.return_value = iter([mock_db])
            
            self.worker._execute_task(mock_task)
            
            # Verify task was marked as running
            self.task_queue.mark_task_running.assert_called_with(mock_task, "worker1", mock_db)
            
            # Verify analysis was executed
            self.analysis_executor.execute_task.assert_called_with(mock_task, mock_db)
            
            # Verify task was marked as completed
            self.task_queue.mark_task_completed.assert_called_with(1, {"result": "success"}, mock_db)
    
    def test_execute_task_failure(self):
        """Test failed task execution."""
        # Mock task
        mock_task = Mock()
        mock_task.id = 1
        
        # Mock database session
        mock_db = Mock()
        
        # Mock analysis executor to raise exception
        self.analysis_executor.execute_task.side_effect = ValueError("Analysis failed")
        
        # Mock database queries
        mock_db.query.return_value.first.return_value = [datetime.now(timezone.utc)]
        
        with patch('app.workflow.worker.get_db') as mock_get_db:
            mock_get_db.return_value = iter([mock_db])
            
            self.worker._execute_task(mock_task)
            
            # Verify task was marked as failed
            self.task_queue.mark_task_failed.assert_called_with(1, "Analysis failed", mock_db)


class TestWorkerPool:
    """Test the worker pool management."""
    
    def setup_method(self):
        """Set up test dependencies."""
        self.task_queue = Mock()
        self.analysis_executor = Mock()
        self.config = Mock()
        self.config.max_cpu_workers = 2
        self.config.max_gpu_workers = 1
        
        self.worker_pool = WorkerPool(self.task_queue, self.analysis_executor, self.config)
    
    def test_worker_pool_initialization(self):
        """Test worker pool initialization."""
        assert len(self.worker_pool.workers) == 0
        assert self.worker_pool.running == False
    
    def test_start_stop_worker_pool(self):
        """Test starting and stopping worker pool."""
        # Start worker pool
        self.worker_pool.start()
        assert self.worker_pool.running == True
        assert len(self.worker_pool.workers) == 3  # 2 CPU + 1 GPU
        
        # Stop worker pool
        self.worker_pool.stop()
        assert self.worker_pool.running == False
        assert len(self.worker_pool.workers) == 0
    
    def test_get_worker_stats(self):
        """Test getting worker statistics."""
        # Add some mock workers
        mock_cpu_worker = Mock()
        mock_cpu_worker.worker_type = WorkerType.CPU
        mock_cpu_worker.current_task = None
        
        mock_gpu_worker = Mock()
        mock_gpu_worker.worker_type = WorkerType.GPU
        mock_gpu_worker.current_task = Mock()
        
        self.worker_pool.workers = {
            "cpu1": mock_cpu_worker,
            "gpu1": mock_gpu_worker
        }
        
        stats = self.worker_pool.get_worker_stats()
        
        assert stats["total_workers"] == 2
        assert stats["cpu_workers"] == 1
        assert stats["gpu_workers"] == 1
        assert stats["running_tasks"] == 1
    
    def test_cleanup_dead_workers(self):
        """Test cleaning up dead workers."""
        # Mock dead worker
        mock_worker = Mock()
        mock_worker.last_heartbeat = datetime.now(timezone.utc)
        mock_worker.status = WorkerStatus.ACTIVE
        mock_worker.current_task_id = 1
        
        # Mock task
        mock_task = Mock()
        mock_task.status = TaskStatus.RUNNING
        
        # Mock database session
        mock_db = Mock()
        mock_db.query.return_value.filter.return_value.all.return_value = [mock_worker]
        mock_db.query.return_value.filter.return_value.first.return_value = mock_task
        
        # Mock config to avoid integer issues
        self.worker_pool.config.worker_heartbeat_interval = 30
        
        # Test cleanup without mocking datetime (simpler approach)
        self.worker_pool.cleanup_dead_workers(mock_db)
        
        # Verify worker was marked as offline
        assert mock_worker.status == WorkerStatus.OFFLINE
        mock_db.add.assert_called()
        
        # Verify task was reset
        assert mock_task.status == TaskStatus.PENDING
        assert mock_task.worker_id is None
        mock_db.add.assert_called()


class TestWorkflowManager:
    """Test the main workflow manager."""
    
    def setup_method(self):
        """Set up test dependencies."""
        with patch('app.workflow.manager.WorkflowConfig') as mock_config_class:
            mock_config = Mock()
            mock_config_class.return_value = mock_config
            self.workflow = WorkflowManager()
    
    def test_workflow_manager_initialization(self):
        """Test workflow manager initialization."""
        assert self.workflow.running == False
        assert self.workflow.monitor_thread is None
        assert self.workflow.dependency_manager is not None
        assert self.workflow.task_queue is not None
        assert self.workflow.analysis_executor is not None
        assert self.workflow.worker_pool is not None
    
    def test_start_stop_workflow(self):
        """Test starting and stopping workflow."""
        # Mock database session
        mock_db = Mock()
        
        # Mock dependency manager
        self.workflow.dependency_manager.build_dependency_graph = Mock()
        self.workflow.dependency_manager.detect_circular_dependencies = Mock(return_value=[])
        
        # Mock task queue
        self.workflow.task_queue.recover_running_tasks = Mock()
        self.workflow.task_queue.generate_missing_tasks = Mock(return_value=5)
        self.workflow.task_queue.update_ready_tasks = Mock()
        
        # Mock worker pool
        self.workflow.worker_pool.start = Mock()
        
        # Mock config to avoid integer issues
        self.workflow.config.max_cpu_workers = 4
        self.workflow.config.max_gpu_workers = 1
        
        with patch('app.workflow.manager.get_db') as mock_get_db:
            mock_get_db.return_value = iter([mock_db])
            
            # Start workflow
            self.workflow.start()
            assert self.workflow.running == True
            
            # Stop workflow
            self.workflow.stop()
            assert self.workflow.running == False
    
    def test_get_status(self):
        """Test getting workflow status."""
        # Mock database session
        mock_db = Mock()
        
        # Mock task counts
        mock_db.query.return_value.filter.return_value.count.side_effect = [5, 2, 10, 1]
        
        with patch('app.workflow.manager.get_db') as mock_get_db:
            mock_get_db.return_value = iter([mock_db])
            
            status = self.workflow.get_status()
            
            assert "running" in status
            assert "tasks" in status
            assert "workers" in status
            assert "queue" in status
            assert "dependencies" in status
    
    def test_add_analysis(self):
        """Test adding a new analysis to the system."""
        # Mock database session
        mock_db = Mock()
        
        # Mock dependency manager
        self.workflow.dependency_manager.build_dependency_graph = Mock()
        
        # Mock task queue
        self.workflow.task_queue.generate_missing_tasks = Mock(return_value=3)
        
        with patch('app.workflow.manager.get_db') as mock_get_db:
            mock_get_db.return_value = iter([mock_db])
            
            # Add analysis
            self.workflow.add_analysis(
                "new-analysis", "1",
                {"type": "object"},
                {"type": "array"},
                [("dependency", "1")]
            )
            
            # Verify analysis was added
            mock_db.add.assert_called()
            mock_db.commit.assert_called()
            
            # Verify dependency graph was rebuilt
            self.workflow.dependency_manager.build_dependency_graph.assert_called_with(mock_db)
            
            # Verify tasks were generated
            self.workflow.task_queue.generate_missing_tasks.assert_called_with(mock_db)
    
    def test_get_analysis_status(self):
        """Test getting analysis status for an image."""
        # Mock database session
        mock_db = Mock()
        
        # Mock tasks
        mock_task = Mock()
        mock_task.analysis_name = "colors"
        mock_task.analysis_version = "1"
        mock_task.status = TaskStatus.COMPLETED
        mock_task.started_at = datetime.now(timezone.utc)
        mock_task.completed_at = datetime.now(timezone.utc)
        mock_task.error_message = None
        
        mock_db.query.return_value.filter.return_value.all.return_value = [mock_task]
        
        with patch('app.workflow.manager.get_db') as mock_get_db:
            mock_get_db.return_value = iter([mock_db])
            
            status = self.workflow.get_analysis_status("image1")
            
            assert "colors v1" in status
            assert status["colors v1"]["status"] == "completed"
            assert status["colors v1"]["error"] is None


if __name__ == "__main__":
    pytest.main([__file__]) 