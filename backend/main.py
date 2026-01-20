"""
Cognitive Load Router - FastAPI Entry Point
Main API for query routing and system management
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, Dict, Any, List
from uuid import UUID

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import get_settings
from backend.db.session import get_db, async_engine
from backend.db.models import Base, TierType, QueryStatus
from backend.db import crud
from backend.router import (
    RoutingEngine, RoutingResult, ExecutionResult,
    get_routing_engine, get_analyzer, get_evaluator, get_learning_engine
)
from backend.engines import (
    get_rule_engine, get_small_llm, get_big_llm,
    small_llm_handler, big_llm_handler
)
from backend.metrics import get_cost_tracker


# =============================================================================
# Request/Response Models
# =============================================================================

class QueryRequest(BaseModel):
    """Request to process a query"""
    query: str = Field(..., min_length=1, max_length=10000, description="The query text")
    context: Optional[str] = Field(None, description="Optional conversation context")
    force_tier: Optional[str] = Field(None, description="Force specific tier (RULE, SMALL, BIG)")


class QueryResponse(BaseModel):
    """Response from query processing"""
    query_id: str
    query_text: str
    response: str
    tier_used: str
    predicted_tier: str
    confidence: float
    latency_ms: int
    quality_score: Optional[float]
    escalated: bool
    cache_hit: bool
    timestamp: str


class FeedbackRequest(BaseModel):
    """User feedback on a response"""
    query_id: str
    rating: int = Field(..., ge=1, le=5, description="1-5 rating")
    comment: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    ollama_available: bool
    database_connected: bool
    redis_connected: bool
    timestamp: str


class MetricsResponse(BaseModel):
    """System metrics summary"""
    window_start: str
    total_requests: int
    tier_distribution: Dict[str, float]
    tier_metrics: Dict[str, Any]
    latency_percentiles: Dict[str, Dict[str, int]]
    sla_compliance: Dict[str, float]
    cost_savings: Dict[str, Any]
    learning_stats: Dict[str, Any]


# =============================================================================
# Application Setup
# =============================================================================

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    # Startup
    print("Starting Cognitive Load Router...")
    
    # Initialize routing engine with handlers
    routing_engine = get_routing_engine()
    rule_engine = get_rule_engine()
    
    routing_engine.rule_engine = rule_engine.try_answer
    routing_engine.small_llm = small_llm_handler
    routing_engine.big_llm = big_llm_handler
    
    print("CLR initialized successfully")
    
    yield
    
    # Shutdown
    print("Shutting down CLR...")
    await routing_engine.close()


app = FastAPI(
    title="Cognitive Load Router",
    description="Intelligent Query Routing System for Multi-Tier Local LLM Inference",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Background Tasks
# =============================================================================

async def record_metrics_background(
    query_id: UUID,
    query_text: str,
    features: Dict[str, Any],
    routing_result: RoutingResult,
    execution_result: ExecutionResult,
    db: AsyncSession
):
    """Background task to record metrics and learning data"""
    try:
        # Record to database
        await crud.create_response(
            db=db,
            query_id=query_id,
            tier=execution_result.tier,
            content=execution_result.content,
            latency_ms=execution_result.latency_ms,
            tokens_in=execution_result.tokens_in,
            tokens_out=execution_result.tokens_out,
            quality_score=execution_result.quality_score,
            escalated=len(routing_result.escalation_path) > 1
        )
        
        await crud.create_metric(
            db=db,
            query_id=query_id,
            tier=execution_result.tier,
            latency_ms=execution_result.latency_ms,
            success=execution_result.success,
            cost_estimate=0.0,  # Calculated by cost tracker
            error_message=execution_result.error
        )
        
        # Update routing decision with actual tier
        decision = await crud.get_routing_decision_by_query(db, query_id)
        if decision:
            await crud.update_routing_actual_tier(
                db, decision.id, routing_result.actual_tier
            )
        
        # Record to learning engine
        learning_engine = get_learning_engine()
        await learning_engine.record_outcome(
            query_id=query_id,
            query_text=query_text,
            features=features,
            predicted_tier=routing_result.predicted_tier,
            actual_tier=routing_result.actual_tier or execution_result.tier,
            quality_score=execution_result.quality_score or 0.5,
            success=execution_result.success,
            escalated=len(routing_result.escalation_path) > 1
        )
        
        # Record to cost tracker
        cost_tracker = get_cost_tracker()
        cost_tracker.record(
            tier=execution_result.tier,
            latency_ms=execution_result.latency_ms,
            success=execution_result.success,
            tokens_in=execution_result.tokens_in or 0,
            tokens_out=execution_result.tokens_out or 0
        )
        
    except Exception as e:
        print(f"Error recording metrics: {e}")


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check system health"""
    from backend.engines import get_ollama_client
    
    ollama_client = get_ollama_client()
    ollama_ok = await ollama_client.health_check()
    
    # Check database
    db_ok = True
    try:
        async with async_engine.connect() as conn:
            await conn.execute("SELECT 1")
    except Exception:
        db_ok = False
    
    # Check Redis
    redis_ok = True
    try:
        routing_engine = get_routing_engine()
        redis_client = await routing_engine.get_redis()
        await redis_client.ping()
    except Exception:
        redis_ok = False
    
    status = "healthy" if all([ollama_ok, db_ok, redis_ok]) else "degraded"
    
    return HealthResponse(
        status=status,
        version="1.0.0",
        ollama_available=ollama_ok,
        database_connected=db_ok,
        redis_connected=redis_ok,
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/query", response_model=QueryResponse)
async def process_query(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db)
):
    """
    Process a query through the routing system
    
    The query is analyzed, routed to the appropriate tier, and processed.
    Metrics and learning data are recorded in the background.
    """
    routing_engine = get_routing_engine()
    analyzer = get_analyzer()
    
    # Create query record
    features = analyzer.analyze(request.query, compute_embedding=True)
    query_record = await crud.create_query(
        db=db,
        text=request.query,
        token_count=features.token_count
    )
    query_id = query_record.id
    
    # Update status to processing
    await crud.update_query_status(db, query_id, QueryStatus.PROCESSING)
    
    try:
        # Route the query
        routing_result = await routing_engine.route(request.query, query_id)
        
        # Handle forced tier
        if request.force_tier:
            try:
                routing_result.predicted_tier = TierType(request.force_tier)
            except ValueError:
                pass  # Ignore invalid tier
        
        # Record routing decision
        await crud.create_routing_decision(
            db=db,
            query_id=query_id,
            predicted_tier=routing_result.predicted_tier,
            confidence=routing_result.confidence,
            features=routing_result.features
        )
        
        # Execute the query
        execution_result = await routing_engine.execute(request.query, routing_result)
        
        # Update query status
        status = QueryStatus.COMPLETED if execution_result.success else QueryStatus.FAILED
        await crud.update_query_status(db, query_id, status)
        
        # Schedule background metrics recording
        background_tasks.add_task(
            record_metrics_background,
            query_id,
            request.query,
            features.to_dict(),
            routing_result,
            execution_result,
            db
        )
        
        return QueryResponse(
            query_id=str(query_id),
            query_text=request.query,
            response=execution_result.content,
            tier_used=execution_result.tier.value,
            predicted_tier=routing_result.predicted_tier.value,
            confidence=routing_result.confidence,
            latency_ms=execution_result.latency_ms,
            quality_score=execution_result.quality_score,
            escalated=len(routing_result.escalation_path) > 1,
            cache_hit=routing_result.cache_hit,
            timestamp=datetime.utcnow().isoformat()
        )
        
    except Exception as e:
        await crud.update_query_status(db, query_id, QueryStatus.FAILED)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/query/{query_id}")
async def get_query_details(
    query_id: str,
    db: AsyncSession = Depends(get_db)
):
    """Get details for a specific query"""
    try:
        uuid_id = UUID(query_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid query ID")
    
    query = await crud.get_query(db, uuid_id)
    if not query:
        raise HTTPException(status_code=404, detail="Query not found")
    
    decision = await crud.get_routing_decision_by_query(db, uuid_id)
    responses = await crud.get_responses_by_query(db, uuid_id)
    
    return {
        "query": {
            "id": str(query.id),
            "text": query.text,
            "status": query.status.value,
            "created_at": query.created_at.isoformat()
        },
        "routing": {
            "predicted_tier": decision.predicted_tier.value if decision else None,
            "actual_tier": decision.actual_tier.value if decision and decision.actual_tier else None,
            "confidence": decision.confidence if decision else None,
            "features": decision.features if decision else None
        } if decision else None,
        "responses": [
            {
                "tier": r.tier.value,
                "content": r.content,
                "latency_ms": r.latency_ms,
                "quality_score": r.quality_score,
                "escalated": r.escalated
            }
            for r in responses
        ]
    }


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics(db: AsyncSession = Depends(get_db)):
    """Get system metrics summary"""
    cost_tracker = get_cost_tracker()
    learning_engine = get_learning_engine()
    
    summary = cost_tracker.get_window_summary()
    distribution = cost_tracker.get_routing_distribution()
    sla = cost_tracker.get_sla_compliance()
    savings = cost_tracker.estimate_savings()
    learning_stats = learning_engine.get_statistics()
    
    # Get latency percentiles per tier
    latency_percentiles = {}
    for tier in TierType:
        latency_percentiles[tier.value] = cost_tracker.get_latency_percentiles(tier)
    
    # Get DB stats
    db_stats = await crud.get_metrics_summary(db)
    routing_accuracy = await crud.get_routing_accuracy(db)
    
    return MetricsResponse(
        window_start=summary["window_start"],
        total_requests=summary["total_requests"],
        tier_distribution=distribution,
        tier_metrics=summary["tiers"],
        latency_percentiles=latency_percentiles,
        sla_compliance=sla,
        cost_savings=savings,
        learning_stats={
            **learning_stats,
            "db_total_requests_24h": db_stats["total_requests"],
            "routing_accuracy": routing_accuracy
        }
    )


@app.post("/feedback")
async def submit_feedback(
    request: FeedbackRequest,
    db: AsyncSession = Depends(get_db)
):
    """Submit user feedback on a response"""
    try:
        query_id = UUID(request.query_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid query ID")
    
    # Verify query exists
    query = await crud.get_query(db, query_id)
    if not query:
        raise HTTPException(status_code=404, detail="Query not found")
    
    # Convert rating to quality score (1-5 -> 0-1)
    quality_score = (request.rating - 1) / 4.0
    
    # Update response quality if exists
    responses = await crud.get_responses_by_query(db, query_id)
    if responses:
        await crud.update_response_quality(db, responses[-1].id, quality_score)
    
    return {"status": "feedback recorded", "query_id": request.query_id}


@app.get("/models")
async def list_models():
    """List available Ollama models"""
    from backend.engines import get_ollama_client
    
    client = get_ollama_client()
    models = await client.list_models()
    
    return {
        "models": [
            {
                "name": m.get("name"),
                "size": m.get("size"),
                "modified": m.get("modified_at")
            }
            for m in models
        ],
        "configured": {
            "small": settings.small_model,
            "big": settings.big_model
        }
    }


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "Cognitive Load Router",
        "version": "1.0.0",
        "description": "Intelligent Query Routing System for Multi-Tier Local LLM Inference",
        "docs": "/docs"
    }
