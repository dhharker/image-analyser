from sqlalchemy import create_engine, Column, String, Integer, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

# Database configuration
DATABASE_URL = "sqlite:///./image_analysis.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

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
    uploaded_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # File path on disk (relative to upload directory)
    file_path = Column(String(500), nullable=False)

# Create tables
Base.metadata.create_all(bind=engine)

def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close() 