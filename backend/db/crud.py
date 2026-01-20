"""
Database CRUD Operations for CLR
Async database operations using SQLAlchemy
"""

import uuid
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from uuid import UUID

from sqlalchemy import select, update, delete, func, and_
from sqlalchemy.ext.asyncio import AsyncSession

from .models import (
    Query, RoutingDecision, Response, Metric, TrainingSample,
    TierType, QueryStatus
)


# ============================================================================
# Query Operations
# ============================================================================

async def create_query(
    db: AsyncSession,
    text: str,
    embedding: Optional[bytes] = None,
    token_count: Optional[int] = None
) -> Query:
    """Create a new query record"""
    query = Query(
        text=text,
        embedding=embedding,
        token_count=token_count,
        status=QueryStatus.PENDING
    )
    db.add(query)
    await db.commit()
    await db.refresh(query)
    return query


async def get_query(db: AsyncSession, query_id: UUID) -> Optional[Query]:
    """Get a query by ID"""
    result = await db.execute(select(Query).where(Query.id == query_id))
    return result.scalar_one_or_none()


async def update_query_status(
    db: AsyncSession,
    query_id: UUID,
    status: QueryStatus
) -> Optional[Query]:
    """Update query status"""
    await db.execute(
        update(Query).where(Query.id == query_id).values(status=status)
    )
    await db.commit()
    return await get_query(db, query_id)


async def get_recent_queries(
    db: AsyncSession,
    limit: int = 100,
    offset: int = 0
) -> List[Query]:
    """Get recent queries with pagination"""
    result = await db.execute(
        select(Query)
        .order_by(Query.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(result.scalars().all())


# ============================================================================
# Routing Decision Operations
# ============================================================================

async def create_routing_decision(
    db: AsyncSession,
    query_id: UUID,
    predicted_tier: TierType,
    confidence: float,
    features: Optional[Dict[str, Any]] = None,
    actual_tier: Optional[TierType] = None
) -> RoutingDecision:
    """Create a routing decision record"""
    decision = RoutingDecision(
        query_id=query_id,
        predicted_tier=predicted_tier,
        actual_tier=actual_tier,
        confidence=confidence,
        features=features
    )
    db.add(decision)
    await db.commit()
    await db.refresh(decision)
    return decision


async def update_routing_actual_tier(
    db: AsyncSession,
    decision_id: UUID,
    actual_tier: TierType
) -> Optional[RoutingDecision]:
    """Update the actual tier used after routing"""
    await db.execute(
        update(RoutingDecision)
        .where(RoutingDecision.id == decision_id)
        .values(actual_tier=actual_tier)
    )
    await db.commit()
    result = await db.execute(
        select(RoutingDecision).where(RoutingDecision.id == decision_id)
    )
    return result.scalar_one_or_none()


async def get_routing_decision_by_query(
    db: AsyncSession,
    query_id: UUID
) -> Optional[RoutingDecision]:
    """Get routing decision for a query"""
    result = await db.execute(
        select(RoutingDecision).where(RoutingDecision.query_id == query_id)
    )
    return result.scalar_one_or_none()


# ============================================================================
# Response Operations
# ============================================================================

async def create_response(
    db: AsyncSession,
    query_id: UUID,
    tier: TierType,
    content: str,
    latency_ms: int,
    tokens_in: Optional[int] = None,
    tokens_out: Optional[int] = None,
    quality_score: Optional[float] = None,
    escalated: bool = False
) -> Response:
    """Create a response record"""
    response = Response(
        query_id=query_id,
        tier=tier,
        content=content,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        quality_score=quality_score,
        escalated=escalated
    )
    db.add(response)
    await db.commit()
    await db.refresh(response)
    return response


async def get_responses_by_query(
    db: AsyncSession,
    query_id: UUID
) -> List[Response]:
    """Get all responses for a query"""
    result = await db.execute(
        select(Response)
        .where(Response.query_id == query_id)
        .order_by(Response.created_at.asc())
    )
    return list(result.scalars().all())


async def update_response_quality(
    db: AsyncSession,
    response_id: UUID,
    quality_score: float
) -> Optional[Response]:
    """Update response quality score"""
    await db.execute(
        update(Response)
        .where(Response.id == response_id)
        .values(quality_score=quality_score)
    )
    await db.commit()
    result = await db.execute(
        select(Response).where(Response.id == response_id)
    )
    return result.scalar_one_or_none()


# ============================================================================
# Metric Operations
# ============================================================================

async def create_metric(
    db: AsyncSession,
    query_id: UUID,
    tier: TierType,
    latency_ms: int,
    success: bool,
    cost_estimate: Optional[float] = None,
    error_message: Optional[str] = None
) -> Metric:
    """Create a metric record"""
    metric = Metric(
        query_id=query_id,
        tier=tier,
        latency_ms=latency_ms,
        cost_estimate=cost_estimate,
        success=success,
        error_message=error_message
    )
    db.add(metric)
    await db.commit()
    await db.refresh(metric)
    return metric


async def get_tier_stats(
    db: AsyncSession,
    hours: int = 24
) -> Dict[str, Any]:
    """Get aggregated stats per tier for the last N hours"""
    cutoff = datetime.utcnow() - timedelta(hours=hours)
    
    result = await db.execute(
        select(
            Metric.tier,
            func.count(Metric.id).label("total"),
            func.avg(Metric.latency_ms).label("avg_latency"),
            func.sum(func.cast(Metric.success, Integer)).label("success_count")
        )
        .where(Metric.created_at >= cutoff)
        .group_by(Metric.tier)
    )
    
    stats = {}
    for row in result.all():
        tier_name = row.tier.value if row.tier else "UNKNOWN"
        stats[tier_name] = {
            "total": row.total,
            "avg_latency_ms": float(row.avg_latency) if row.avg_latency else 0,
            "success_rate": row.success_count / row.total if row.total > 0 else 0
        }
    return stats


async def get_metrics_summary(
    db: AsyncSession,
    hours: int = 24
) -> Dict[str, Any]:
    """Get overall metrics summary"""
    cutoff = datetime.utcnow() - timedelta(hours=hours)
    
    result = await db.execute(
        select(
            func.count(Metric.id).label("total_requests"),
            func.avg(Metric.latency_ms).label("avg_latency"),
            func.sum(Metric.cost_estimate).label("total_cost"),
            func.sum(func.cast(Metric.success, Integer)).label("success_count")
        )
        .where(Metric.created_at >= cutoff)
    )
    
    row = result.one()
    return {
        "total_requests": row.total_requests or 0,
        "avg_latency_ms": float(row.avg_latency) if row.avg_latency else 0,
        "total_cost": float(row.total_cost) if row.total_cost else 0,
        "success_rate": (row.success_count / row.total_requests) if row.total_requests else 0,
        "period_hours": hours
    }


# ============================================================================
# Training Sample Operations
# ============================================================================

async def create_training_sample(
    db: AsyncSession,
    query_text: str,
    features: Dict[str, Any],
    label: TierType,
    source: str = "auto",
    confidence: Optional[float] = None
) -> TrainingSample:
    """Create a training sample"""
    sample = TrainingSample(
        query_text=query_text,
        features=features,
        label=label,
        source=source,
        confidence=confidence
    )
    db.add(sample)
    await db.commit()
    await db.refresh(sample)
    return sample


async def get_training_samples(
    db: AsyncSession,
    unused_only: bool = False,
    limit: Optional[int] = None
) -> List[TrainingSample]:
    """Get training samples"""
    query = select(TrainingSample)
    if unused_only:
        query = query.where(TrainingSample.used_in_training == False)
    query = query.order_by(TrainingSample.created_at.desc())
    if limit:
        query = query.limit(limit)
    
    result = await db.execute(query)
    return list(result.scalars().all())


async def mark_samples_as_used(
    db: AsyncSession,
    sample_ids: List[UUID]
) -> int:
    """Mark training samples as used"""
    result = await db.execute(
        update(TrainingSample)
        .where(TrainingSample.id.in_(sample_ids))
        .values(used_in_training=True)
    )
    await db.commit()
    return result.rowcount


async def get_training_sample_count(db: AsyncSession) -> int:
    """Get total count of unused training samples"""
    result = await db.execute(
        select(func.count(TrainingSample.id))
        .where(TrainingSample.used_in_training == False)
    )
    return result.scalar() or 0


# ============================================================================
# Routing Statistics
# ============================================================================

async def get_routing_accuracy(
    db: AsyncSession,
    hours: int = 24
) -> Dict[str, Any]:
    """Calculate routing accuracy (predicted vs actual tier)"""
    cutoff = datetime.utcnow() - timedelta(hours=hours)
    
    result = await db.execute(
        select(
            RoutingDecision.predicted_tier,
            RoutingDecision.actual_tier,
            func.count(RoutingDecision.id).label("count")
        )
        .where(
            and_(
                RoutingDecision.created_at >= cutoff,
                RoutingDecision.actual_tier.isnot(None)
            )
        )
        .group_by(RoutingDecision.predicted_tier, RoutingDecision.actual_tier)
    )
    
    stats = {"correct": 0, "escalated": 0, "total": 0}
    for row in result.all():
        stats["total"] += row.count
        if row.predicted_tier == row.actual_tier:
            stats["correct"] += row.count
        elif row.actual_tier.value > row.predicted_tier.value:  # Escalation
            stats["escalated"] += row.count
    
    stats["accuracy"] = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
    stats["escalation_rate"] = stats["escalated"] / stats["total"] if stats["total"] > 0 else 0
    return stats
