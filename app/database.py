from sqlalchemy import create_engine, Column, String, Integer, DateTime, Text, Boolean, JSON, PrimaryKeyConstraint, ForeignKey, Enum, UniqueConstraint, func, text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime, timezone
import os
import enum

# Database configuration
DATABASE_URL = "sqlite:///./image_analysis.db"
engine = create_engine(
    DATABASE_URL, 
    connect_args={
        "check_same_thread": False,
        "timeout": 60,  # Increased timeout for busy database
        "isolation_level": None,  # Use autocommit mode for better concurrency
    },
    pool_pre_ping=True,  # Verify connections before use
    pool_recycle=1800,   # Recycle connections every 30 minutes
    pool_size=5,         # Reduced pool size for SQLite
    max_overflow=10,     # Additional connections when pool is full
    pool_timeout=30,     # Timeout for getting connection from pool
    echo=False           # Disable SQL logging
)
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
    uploaded_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), nullable=False)
    
    # File path on disk (relative to upload directory)
    file_path = Column(String(500), nullable=False)
    
    # Relationship to results
    results = relationship("Result", back_populates="image")

class Analysis(Base):
    """Database model for analysis types."""
    __tablename__ = "analyses"
    
    # Primary key: name only
    name = Column(String(255), primary_key=True, nullable=False)
    
    # JSON Schema for input validation (optional)
    input_schema = Column(JSON, nullable=True)
    
    # JSON Schema for output validation (required)
    output_schema = Column(JSON, nullable=False)
    
    # Whether this analysis type is enabled
    enabled = Column(Boolean, default=True, nullable=False)
    
    # Relationship to dependencies (analyses that depend on this one)
    dependencies = relationship(
        "AnalysisDependency",
        foreign_keys="[AnalysisDependency.dependent_name]",
        back_populates="dependent_analysis",
        primaryjoin="Analysis.name==AnalysisDependency.dependent_name"
    )
    
    # Relationship to dependents (analyses that this one depends on)
    dependents = relationship(
        "AnalysisDependency",
        foreign_keys="[AnalysisDependency.dependency_name]",
        back_populates="dependency_analysis",
        primaryjoin="Analysis.name==AnalysisDependency.dependency_name"
    )
    
    # Relationship to results
    results = relationship(
        "Result", 
        back_populates="analysis",
        primaryjoin="Analysis.name==Result.analysis_name"
    )

class AnalysisDependency(Base):
    """Database model for analysis dependencies."""
    __tablename__ = "analysis_dependencies"
    
    # The analysis that has the dependency
    dependent_name = Column(String(255), ForeignKey('analyses.name'), nullable=False)
    
    # The analysis that is depended upon
    dependency_name = Column(String(255), ForeignKey('analyses.name'), nullable=False)
    
    # Define compound primary key for the dependency relationship
    __table_args__ = (
        PrimaryKeyConstraint('dependent_name', 'dependency_name'),
    )
    
    # Relationships back to the Analysis table
    dependent_analysis = relationship(
        "Analysis", 
        foreign_keys=[dependent_name], 
        back_populates="dependencies",
        primaryjoin="Analysis.name==AnalysisDependency.dependent_name"
    )
    dependency_analysis = relationship(
        "Analysis", 
        foreign_keys=[dependency_name], 
        back_populates="dependents",
        primaryjoin="Analysis.name==AnalysisDependency.dependency_name"
    )

class Task(Base):
    """Database model for workflow tasks."""
    __tablename__ = "tasks"
    
    # Auto-incrementing primary key
    id = Column(Integer, primary_key=True, index=True)
    
    # Foreign key to the image that was analyzed
    image_id = Column(String(64), ForeignKey('images.id'), nullable=False)
    
    # Foreign key to the analysis that was performed
    analysis_name = Column(String(255), ForeignKey('analyses.name'), nullable=False)
    
    # Task status and metadata
    status = Column(Enum(TaskStatus), default=TaskStatus.PENDING, nullable=False)
    priority = Column(Integer, default=0, nullable=False)
    resource_type = Column(Enum(ResourceType), nullable=False)
    
    # Timestamps
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), nullable=False)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    
    # Worker assignment and error tracking
    worker_id = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)
    
    # Dependency tracking
    dependency_status = Column(JSON, nullable=True)  # Track completion status of dependencies
    
    # Define unique constraint for image+analysis combination
    __table_args__ = (
        UniqueConstraint('image_id', 'analysis_name', name='uq_task_image_analysis'),
    )
    
    # Relationships
    image = relationship("Image")
    analysis = relationship(
        "Analysis", 
        primaryjoin="Analysis.name==Task.analysis_name"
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
    last_heartbeat = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), nullable=False)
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
    
    # Foreign key to the analysis that was performed
    analysis_name = Column(String(255), ForeignKey('analyses.name'), nullable=False)
    
    # JSON-encoded results of the analysis
    document = Column(JSON, nullable=True)
    
    # Analysis execution timestamps
    started_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), nullable=False)
    completed_at = Column(DateTime, nullable=True)
    
    # Success status and error information
    completed_successfully = Column(Boolean, default=False, nullable=False)
    error = Column(Text, nullable=True)
    
    # Define unique constraint for image+analysis combination
    __table_args__ = (
        UniqueConstraint('image_id', 'analysis_name', name='uq_result_image_analysis'),
    )
    
    # Relationships
    image = relationship("Image", back_populates="results")
    analysis = relationship(
        "Analysis", 
        back_populates="results",
        primaryjoin="Analysis.name==Result.analysis_name"
    )

# Create tables
Base.metadata.create_all(bind=engine)

def get_db():
    """Get database session with improved error handling."""
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

def get_db_with_retry(max_retries=3, delay=1):
    """Get database session with retry logic for handling database locks."""
    import time
    import sqlalchemy.exc
    
    for attempt in range(max_retries):
        try:
            db = SessionLocal()
            # Test the connection
            db.execute(text("SELECT 1"))
            return db
        except sqlalchemy.exc.OperationalError as e:
            if "database is locked" in str(e) and attempt < max_retries - 1:
                db.close() if 'db' in locals() else None
                time.sleep(delay * (2 ** attempt))  # Exponential backoff
                continue
            else:
                raise e
        except Exception as e:
            db.close() if 'db' in locals() else None
            raise e
    
    raise Exception("Failed to get database connection after retries") 