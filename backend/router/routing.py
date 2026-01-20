"""
Routing Engine
Orchestrates query routing with caching, escalation, and policy enforcement
"""

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable, Awaitable
from uuid import UUID

import redis.asyncio as redis

from backend.config import get_settings
from backend.db.models import TierType
from backend.router.analyzer import QueryFeatures, get_analyzer
from backend.router.difficulty import DifficultyPrediction, get_classifier


@dataclass
class RoutingResult:
    """Result of routing decision"""
    query_id: Optional[UUID]
    query_text: str
    predicted_tier: TierType
    actual_tier: Optional[TierType]
    confidence: float
    features: Dict[str, Any]
    cache_hit: bool = False
    escalation_path: List[TierType] = field(default_factory=list)


@dataclass
class ExecutionResult:
    """Result of query execution"""
    tier: TierType
    content: str
    latency_ms: int
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    success: bool = True
    error: Optional[str] = None
    quality_score: Optional[float] = None


class RoutingEngine:
    """
    Main routing orchestrator that:
    1. Analyzes queries
    2. Predicts difficulty
    3. Applies routing policy
    4. Handles escalation on failure
    5. Caches routing decisions
    """
    
    # Tier ordering for escalation
    TIER_ORDER = [TierType.RULE, TierType.SMALL, TierType.BIG]
    
    # Latency budgets per tier (ms)
    LATENCY_BUDGET = {
        TierType.RULE: 100,
        TierType.SMALL: 5000,
        TierType.BIG: 30000
    }
    
    def __init__(
        self,
        rule_engine: Optional[Callable[[str], Awaitable[Optional[ExecutionResult]]]] = None,
        small_llm: Optional[Callable[[str], Awaitable[ExecutionResult]]] = None,
        big_llm: Optional[Callable[[str], Awaitable[ExecutionResult]]] = None,
    ):
        """Initialize routing engine with tier handlers"""
        self.settings = get_settings()
        self.analyzer = get_analyzer()
        self.classifier = get_classifier()
        
        # Tier handlers (to be injected)
        self.rule_engine = rule_engine
        self.small_llm = small_llm
        self.big_llm = big_llm
        
        # Redis client for caching
        self._redis: Optional[redis.Redis] = None
        
        # Configuration
        self.high_confidence_threshold = 0.9
        self.escalation_threshold = self.settings.escalation_threshold
        self.max_escalations = 2
    
    async def get_redis(self) -> redis.Redis:
        """Get or create Redis connection"""
        if self._redis is None:
            self._redis = redis.from_url(
                self.settings.redis_url,
                encoding="utf-8",
                decode_responses=True
            )
        return self._redis
    
    async def close(self):
        """Close Redis connection"""
        if self._redis:
            await self._redis.close()
    
    def _get_cache_key(self, query: str) -> str:
        """Generate cache key for a query"""
        normalized = query.lower().strip()
        return f"clr:route:{hashlib.md5(normalized.encode()).hexdigest()}"
    
    async def _get_cached_routing(self, query: str) -> Optional[TierType]:
        """Check if we have a cached routing decision"""
        try:
            redis_client = await self.get_redis()
            key = self._get_cache_key(query)
            cached = await redis_client.get(key)
            if cached:
                return TierType(cached)
        except Exception as e:
            print(f"Redis cache lookup failed: {e}")
        return None
    
    async def _cache_routing(self, query: str, tier: TierType, ttl: int = 3600):
        """Cache a routing decision"""
        try:
            redis_client = await self.get_redis()
            key = self._get_cache_key(query)
            await redis_client.setex(key, ttl, tier.value)
        except Exception as e:
            print(f"Redis cache write failed: {e}")
    
    async def route(self, query: str, query_id: Optional[UUID] = None) -> RoutingResult:
        """
        Determine the appropriate tier for a query
        
        Returns:
            RoutingResult with predicted tier and features
        """
        # Check cache first
        cached_tier = await self._get_cached_routing(query)
        if cached_tier is not None:
            return RoutingResult(
                query_id=query_id,
                query_text=query,
                predicted_tier=cached_tier,
                actual_tier=None,
                confidence=1.0,
                features={},
                cache_hit=True
            )
        
        # Analyze query
        features = self.analyzer.analyze(query, compute_embedding=True)
        
        # Get difficulty prediction
        prediction = self.classifier.predict(query, features)
        
        # Apply routing policy
        final_tier = self._apply_policy(prediction, features)
        
        return RoutingResult(
            query_id=query_id,
            query_text=query,
            predicted_tier=final_tier,
            actual_tier=None,
            confidence=prediction.confidence,
            features=features.to_dict(),
            cache_hit=False
        )
    
    def _apply_policy(
        self,
        prediction: DifficultyPrediction,
        features: QueryFeatures
    ) -> TierType:
        """Apply routing policy rules"""
        tier = prediction.tier
        
        # High confidence: trust the prediction
        if prediction.confidence >= self.high_confidence_threshold:
            return tier
        
        # Low confidence: be conservative (prefer higher tier)
        if prediction.confidence < 0.6:
            tier_idx = self.TIER_ORDER.index(tier)
            if tier_idx < len(self.TIER_ORDER) - 1:
                return self.TIER_ORDER[tier_idx + 1]
        
        return tier
    
    async def execute(
        self,
        query: str,
        routing_result: RoutingResult
    ) -> ExecutionResult:
        """
        Execute query through the routed tier with escalation support
        
        Returns:
            ExecutionResult with response content and metrics
        """
        current_tier = routing_result.predicted_tier
        escalation_path = [current_tier]
        
        for attempt in range(self.max_escalations + 1):
            result = await self._execute_tier(query, current_tier)
            
            # Success with good quality
            if result.success and (
                result.quality_score is None or 
                result.quality_score >= self.escalation_threshold
            ):
                routing_result.actual_tier = current_tier
                routing_result.escalation_path = escalation_path
                
                # Cache successful routing
                await self._cache_routing(query, current_tier)
                return result
            
            # Check if we can escalate
            next_tier = self._get_next_tier(current_tier)
            if next_tier is None:
                # Can't escalate further
                routing_result.actual_tier = current_tier
                routing_result.escalation_path = escalation_path
                return result
            
            # Escalate
            print(f"Escalating from {current_tier} to {next_tier}")
            current_tier = next_tier
            escalation_path.append(current_tier)
        
        # Return last result after max escalations
        routing_result.actual_tier = current_tier
        routing_result.escalation_path = escalation_path
        return result
    
    async def _execute_tier(self, query: str, tier: TierType) -> ExecutionResult:
        """Execute query at a specific tier"""
        start_time = time.time()
        
        try:
            if tier == TierType.RULE and self.rule_engine:
                result = await self.rule_engine(query)
                if result is None:
                    # Rule engine couldn't handle it
                    return ExecutionResult(
                        tier=tier,
                        content="",
                        latency_ms=int((time.time() - start_time) * 1000),
                        success=False,
                        error="No matching rule"
                    )
                return result
            
            elif tier == TierType.SMALL and self.small_llm:
                return await asyncio.wait_for(
                    self.small_llm(query),
                    timeout=self.LATENCY_BUDGET[tier] / 1000
                )
            
            elif tier == TierType.BIG and self.big_llm:
                return await asyncio.wait_for(
                    self.big_llm(query),
                    timeout=self.LATENCY_BUDGET[tier] / 1000
                )
            
            else:
                return ExecutionResult(
                    tier=tier,
                    content="",
                    latency_ms=int((time.time() - start_time) * 1000),
                    success=False,
                    error=f"No handler for tier {tier}"
                )
        
        except asyncio.TimeoutError:
            return ExecutionResult(
                tier=tier,
                content="",
                latency_ms=self.LATENCY_BUDGET[tier],
                success=False,
                error=f"Timeout ({self.LATENCY_BUDGET[tier]}ms)"
            )
        except Exception as e:
            return ExecutionResult(
                tier=tier,
                content="",
                latency_ms=int((time.time() - start_time) * 1000),
                success=False,
                error=str(e)
            )
    
    def _get_next_tier(self, current: TierType) -> Optional[TierType]:
        """Get next tier for escalation"""
        try:
            idx = self.TIER_ORDER.index(current)
            if idx < len(self.TIER_ORDER) - 1:
                return self.TIER_ORDER[idx + 1]
        except ValueError:
            pass
        return None
    
    async def route_and_execute(
        self,
        query: str,
        query_id: Optional[UUID] = None
    ) -> tuple[RoutingResult, ExecutionResult]:
        """Convenience method to route and execute in one call"""
        routing = await self.route(query, query_id)
        execution = await self.execute(query, routing)
        return routing, execution


# Singleton instance
_routing_engine: Optional[RoutingEngine] = None


def get_routing_engine() -> RoutingEngine:
    """Get singleton routing engine (must inject handlers separately)"""
    global _routing_engine
    if _routing_engine is None:
        _routing_engine = RoutingEngine()
    return _routing_engine
