"""
SQLAlchemy Database Models for CLR
Defines all tables and relationships
"""

import uuid
from datetime import datetime
from enum import Enum as PyEnum
from typing import Optional

from sqlalchemy import (
    Column, String, Text, Integer, Float, Boolean, 
    DateTime, ForeignKey, Enum, LargeBinary, JSON
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship

Base = declarative_base()


class TierType(str, PyEnum):
    """Inference tier types"""
    RULE = "RULE"
    SMALL = "SMALL"
    BIG = "BIG"


class QueryStatus(str, PyEnum):
    """Query processing status"""
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Query(Base):
    """Stores all incoming user queries"""
    __tablename__ = "queries"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    text = Column(Text, nullable=False)
    embedding = Column(LargeBinary, nullable=True)  # Serialized numpy array
    token_count = Column(Integer, nullable=True)
    status = Column(Enum(QueryStatus), default=QueryStatus.PENDING)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    
    # Relationships
    routing_decision = relationship("RoutingDecision", back_populates="query", uselist=False)
    responses = relationship("Response", back_populates="query")
    metrics = relationship("Metric", back_populates="query")
    
    def __repr__(self):
        return f"<Query(id={self.id}, text='{self.text[:50]}...')>"


class RoutingDecision(Base):
    """Tracks routing decisions for each query"""
    __tablename__ = "routing_decisions"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query_id = Column(UUID(as_uuid=True), ForeignKey("queries.id", ondelete="CASCADE"), nullable=False)
    predicted_tier = Column(Enum(TierType), nullable=False)
    actual_tier = Column(Enum(TierType), nullable=True)
    confidence = Column(Float, nullable=False)
    features = Column(JSON, nullable=True)  # Extracted features as JSON
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    
    # Relationships
    query = relationship("Query", back_populates="routing_decision")
    
    def __repr__(self):
        return f"<RoutingDecision(query_id={self.query_id}, predicted={self.predicted_tier})>"


class Response(Base):
    """Stores LLM responses with quality metrics"""
    __tablename__ = "responses"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query_id = Column(UUID(as_uuid=True), ForeignKey("queries.id", ondelete="CASCADE"), nullable=False)
    tier = Column(Enum(TierType), nullable=False)
    content = Column(Text, nullable=False)
    latency_ms = Column(Integer, nullable=False)
    tokens_in = Column(Integer, nullable=True)
    tokens_out = Column(Integer, nullable=True)
    quality_score = Column(Float, nullable=True)  # 0.0 to 1.0
    escalated = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    
    # Relationships
    query = relationship("Query", back_populates="responses")
    
    def __repr__(self):
        return f"<Response(query_id={self.query_id}, tier={self.tier}, quality={self.quality_score})>"


class Metric(Base):
    """Detailed performance and cost metrics"""
    __tablename__ = "metrics"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query_id = Column(UUID(as_uuid=True), ForeignKey("queries.id", ondelete="CASCADE"), nullable=False)
    tier = Column(Enum(TierType), nullable=False)
    latency_ms = Column(Integer, nullable=False)
    cost_estimate = Column(Float, nullable=True)
    success = Column(Boolean, nullable=False)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    
    # Relationships
    query = relationship("Query", back_populates="metrics")
    
    def __repr__(self):
        return f"<Metric(query_id={self.query_id}, tier={self.tier}, success={self.success})>"


class TrainingSample(Base):
    """Labeled samples for difficulty classifier training"""
    __tablename__ = "training_samples"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query_text = Column(Text, nullable=False)
    features = Column(JSON, nullable=False)
    label = Column(Enum(TierType), nullable=False)
    source = Column(String(50), nullable=True)  # 'manual', 'auto', 'synthetic', 'public_dataset'
    confidence = Column(Float, nullable=True)
    used_in_training = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    
    def __repr__(self):
        return f"<TrainingSample(label={self.label}, source={self.source})>"
