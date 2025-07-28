from sqlalchemy import create_engine, Column, String, Integer, DateTime, Text, Boolean, JSON, PrimaryKeyConstraint, ForeignKey, Enum
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime, timezone
import os
import enum

# Database configuration
DATABASE_URL = "sqlite:///./image_analysis.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class TaskStatus(enum.Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

class WorkerStatus(enum.Enum):
    ACTIVE = "active"
    IDLE = "idle"
    OFFLINE = "offline"

class WorkerType(enum.Enum):
    CPU = "cpu"
    GPU = "gpu"

class ResourceType(enum.Enum):
    CPU = "cpu"
    GPU = "gpu"

class Image(Base):
    """Database model for uploaded images."""
    __tablename__ = "images"
    
    # SHA256 hash as primary key
    id = Column(String(64), primary_key=True, index=True)
    
    # Original filename as uploaded
    original_filename = Column(String(255), nullable=False)
    
    # File extension (derived from content type)
    file_extension = Column(String(10), nullable=False)
    
    # MIME type
    content_type = Column(String(100), nullable=False)
    
    # File size in bytes
    size_bytes = Column(Integer, nullable=False)
    
    # Upload timestamp
    uploaded_at = Column(DateTime, default=datetime.now(timezone.utc), nullable=False)
    
    # File path on disk (relative to upload directory)
    file_path = Column(String(500), nullable=False)
    
    # Relationship to results
    results = relationship("Result", back_populates="image")

class Analysis(Base):
    """Database model for analysis types."""
    __tablename__ = "analyses"
    
    # Compound primary key: name and version
    name = Column(String(255), nullable=False)
    version = Column(String(50), nullable=False)
    
    # JSON Schema for input validation (optional)
    input_schema = Column(JSON, nullable=True)
    
    # JSON Schema for output validation (required)
    output_schema = Column(JSON, nullable=False)
    
    # Whether this analysis type is enabled
    enabled = Column(Boolean, default=True, nullable=False)
    
    # Define compound primary key
    __table_args__ = (
        PrimaryKeyConstraint('name', 'version'),
    )
    
    # Relationship to dependencies (analyses that depend on this one)
    dependencies = relationship(
        "AnalysisDependency",
        foreign_keys="[AnalysisDependency.dependent_name, AnalysisDependency.dependent_version]",
        back_populates="dependent_analysis",
        primaryjoin="and_(Analysis.name==AnalysisDependency.dependent_name, Analysis.version==AnalysisDependency.dependent_version)"
    )
    
    # Relationship to dependents (analyses that this one depends on)
    dependents = relationship(
        "AnalysisDependency",
        foreign_keys="[AnalysisDependency.dependency_name, AnalysisDependency.dependency_version]",
        back_populates="dependency_analysis",
        primaryjoin="and_(Analysis.name==AnalysisDependency.dependency_name, Analysis.version==AnalysisDependency.dependency_version)"
    )
    
    # Relationship to results
    results = relationship(
        "Result", 
        back_populates="analysis",
        primaryjoin="and_(Analysis.name==Result.analysis_name, Analysis.version==Result.analysis_version)"
    )

class AnalysisDependency(Base):
    """Database model for analysis dependencies."""
    __tablename__ = "analysis_dependencies"
    
    # The analysis that has the dependency
    dependent_name = Column(String(255), ForeignKey('analyses.name'), nullable=False)
    dependent_version = Column(String(50), ForeignKey('analyses.version'), nullable=False)
    
    # The analysis that is depended upon
    dependency_name = Column(String(255), ForeignKey('analyses.name'), nullable=False)
    dependency_version = Column(String(50), ForeignKey('analyses.version'), nullable=False)
    
    # Define compound primary key for the dependency relationship
    __table_args__ = (
        PrimaryKeyConstraint('dependent_name', 'dependent_version', 'dependency_name', 'dependency_version'),
    )
    
    # Relationships back to the Analysis table
    dependent_analysis = relationship(
        "Analysis", 
        foreign_keys=[dependent_name, dependent_version], 
        back_populates="dependencies",
        primaryjoin="and_(Analysis.name==AnalysisDependency.dependent_name, Analysis.version==AnalysisDependency.dependent_version)"
    )
    dependency_analysis = relationship(
        "Analysis", 
        foreign_keys=[dependency_name, dependency_version], 
        back_populates="dependents",
        primaryjoin="and_(Analysis.name==AnalysisDependency.dependency_name, Analysis.version==AnalysisDependency.dependency_version)"
    )

class Task(Base):
    """Database model for workflow tasks."""
    __tablename__ = "tasks"
    
    # Auto-incrementing primary key
    id = Column(Integer, primary_key=True, index=True)
    
    # Foreign key to the image that was analyzed
    image_id = Column(String(64), ForeignKey('images.id'), nullable=False)
    
    # Foreign keys to the analysis that was performed
    analysis_name = Column(String(255), ForeignKey('analyses.name'), nullable=False)
    analysis_version = Column(String(50), ForeignKey('analyses.version'), nullable=False)
    
    # Task status and metadata
    status = Column(Enum(TaskStatus), default=TaskStatus.PENDING, nullable=False)
    priority = Column(Integer, default=0, nullable=False)
    resource_type = Column(Enum(ResourceType), nullable=False)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.now(timezone.utc), nullable=False)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    
    # Worker assignment and error tracking
    worker_id = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)
    
    # Dependency tracking
    dependency_status = Column(JSON, nullable=True)  # Track completion status of dependencies
    
    # Relationships
    image = relationship("Image")
    analysis = relationship(
        "Analysis", 
        primaryjoin="and_(Analysis.name==Task.analysis_name, Analysis.version==Task.analysis_version)"
    )

class Worker(Base):
    """Database model for worker processes."""
    __tablename__ = "workers"
    
    # Worker identifier
    id = Column(String(64), primary_key=True)
    
    # Worker type and status
    worker_type = Column(Enum(WorkerType), nullable=False)
    status = Column(Enum(WorkerStatus), default=WorkerStatus.IDLE, nullable=False)
    
    # Heartbeat and current task
    last_heartbeat = Column(DateTime, default=datetime.now(timezone.utc), nullable=False)
    current_task_id = Column(Integer, ForeignKey('tasks.id'), nullable=True)
    
    # Relationships
    current_task = relationship("Task")

class Result(Base):
    """Database model for analysis results."""
    __tablename__ = "results"
    
    # Auto-incrementing primary key
    id = Column(Integer, primary_key=True, index=True)
    
    # Foreign key to the image that was analyzed
    image_id = Column(String(64), ForeignKey('images.id'), nullable=False)
    
    # Foreign keys to the analysis that was performed
    analysis_name = Column(String(255), ForeignKey('analyses.name'), nullable=False)
    analysis_version = Column(String(50), ForeignKey('analyses.version'), nullable=False)
    
    # JSON-encoded results of the analysis
    document = Column(JSON, nullable=True)
    
    # Analysis execution timestamps
    started_at = Column(DateTime, default=datetime.now(timezone.utc), nullable=False)
    completed_at = Column(DateTime, nullable=True)
    
    # Success status and error information
    completed_successfully = Column(Boolean, default=False, nullable=False)
    error = Column(Text, nullable=True)
    
    # Relationships
    image = relationship("Image", back_populates="results")
    analysis = relationship(
        "Analysis", 
        back_populates="results",
        primaryjoin="and_(Analysis.name==Result.analysis_name, Analysis.version==Result.analysis_version)"
    )

# Create tables
Base.metadata.create_all(bind=engine)

def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close() 