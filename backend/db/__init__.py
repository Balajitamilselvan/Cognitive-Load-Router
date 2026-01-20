"""
Database package exports
"""

from .models import (
    Base,
    Query,
    RoutingDecision,
    Response,
    Metric,
    TrainingSample,
    TierType,
    QueryStatus
)

from .crud import (
    # Query operations
    create_query,
    get_query,
    update_query_status,
    get_recent_queries,
    # Routing operations
    create_routing_decision,
    update_routing_actual_tier,
    get_routing_decision_by_query,
    # Response operations
    create_response,
    get_responses_by_query,
    update_response_quality,
    # Metric operations
    create_metric,
    get_tier_stats,
    get_metrics_summary,
    # Training operations
    create_training_sample,
    get_training_samples,
    mark_samples_as_used,
    get_training_sample_count,
    # Statistics
    get_routing_accuracy
)

__all__ = [
    # Models
    "Base",
    "Query",
    "RoutingDecision", 
    "Response",
    "Metric",
    "TrainingSample",
    "TierType",
    "QueryStatus",
    # CRUD functions
    "create_query",
    "get_query",
    "update_query_status",
    "get_recent_queries",
    "create_routing_decision",
    "update_routing_actual_tier",
    "get_routing_decision_by_query",
    "create_response",
    "get_responses_by_query",
    "update_response_quality",
    "create_metric",
    "get_tier_stats",
    "get_metrics_summary",
    "create_training_sample",
    "get_training_samples",
    "mark_samples_as_used",
    "get_training_sample_count",
    "get_routing_accuracy"
]
