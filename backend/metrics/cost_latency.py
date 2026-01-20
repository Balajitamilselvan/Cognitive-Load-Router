"""
Cost and Latency Tracking
Metrics collection and aggregation for CLR
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from collections import defaultdict

from backend.db.models import TierType


@dataclass
class TierMetrics:
    """Aggregated metrics for a single tier"""
    tier: TierType
    request_count: int
    success_count: int
    total_latency_ms: int
    total_cost: float
    total_tokens_in: int
    total_tokens_out: int
    
    @property
    def success_rate(self) -> float:
        return self.success_count / max(self.request_count, 1)
    
    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / max(self.request_count, 1)
    
    @property
    def avg_cost(self) -> float:
        return self.total_cost / max(self.request_count, 1)


class CostTracker:
    """
    Tracks cost and latency metrics for routing decisions
    
    Cost model (relative units):
    - RULE: 0.0 (free)
    - SMALL: 1.0 (baseline)
    - BIG: 5.0 (5x small)
    """
    
    # Cost per 1K tokens (relative units)
    TIER_COSTS = {
        TierType.RULE: 0.0,
        TierType.SMALL: 0.001,  # $0.001 per 1K tokens
        TierType.BIG: 0.005,    # $0.005 per 1K tokens
    }
    
    # Target latency thresholds (ms)
    LATENCY_TARGETS = {
        TierType.RULE: 100,
        TierType.SMALL: 5000,
        TierType.BIG: 30000
    }
    
    def __init__(self):
        """Initialize cost tracker"""
        self._reset_window_metrics()
        self.all_time_metrics: Dict[TierType, TierMetrics] = {}
    
    def _reset_window_metrics(self):
        """Reset windowed metrics"""
        self.window_start = datetime.utcnow()
        self.window_metrics: Dict[TierType, TierMetrics] = {
            tier: TierMetrics(
                tier=tier,
                request_count=0,
                success_count=0,
                total_latency_ms=0,
                total_cost=0.0,
                total_tokens_in=0,
                total_tokens_out=0
            )
            for tier in TierType
        }
        self.latency_samples: Dict[TierType, List[int]] = defaultdict(list)
    
    def record(
        self,
        tier: TierType,
        latency_ms: int,
        success: bool,
        tokens_in: int = 0,
        tokens_out: int = 0
    ):
        """Record a single request's metrics"""
        # Calculate cost
        total_tokens = tokens_in + tokens_out
        cost = (total_tokens / 1000) * self.TIER_COSTS[tier]
        
        # Update window metrics
        metrics = self.window_metrics[tier]
        metrics.request_count += 1
        if success:
            metrics.success_count += 1
        metrics.total_latency_ms += latency_ms
        metrics.total_cost += cost
        metrics.total_tokens_in += tokens_in
        metrics.total_tokens_out += tokens_out
        
        # Store latency sample for percentile calculations
        self.latency_samples[tier].append(latency_ms)
        
        # Limit samples to prevent memory growth
        if len(self.latency_samples[tier]) > 10000:
            self.latency_samples[tier] = self.latency_samples[tier][-5000:]
    
    def get_window_summary(self) -> Dict[str, Any]:
        """Get summary of metrics for current window"""
        duration = datetime.utcnow() - self.window_start
        
        tier_summaries = {}
        for tier, metrics in self.window_metrics.items():
            if metrics.request_count > 0:
                tier_summaries[tier.value] = {
                    "request_count": metrics.request_count,
                    "success_rate": round(metrics.success_rate, 3),
                    "avg_latency_ms": round(metrics.avg_latency_ms, 1),
                    "total_cost": round(metrics.total_cost, 6),
                    "total_tokens": metrics.total_tokens_in + metrics.total_tokens_out
                }
        
        return {
            "window_start": self.window_start.isoformat(),
            "window_duration_seconds": int(duration.total_seconds()),
            "tiers": tier_summaries,
            "total_requests": sum(m.request_count for m in self.window_metrics.values()),
            "total_cost": round(sum(m.total_cost for m in self.window_metrics.values()), 6)
        }
    
    def get_latency_percentiles(self, tier: TierType) -> Dict[str, int]:
        """Get latency percentiles for a tier"""
        samples = self.latency_samples.get(tier, [])
        if not samples:
            return {"p50": 0, "p90": 0, "p99": 0}
        
        sorted_samples = sorted(samples)
        n = len(sorted_samples)
        
        return {
            "p50": sorted_samples[int(n * 0.50)],
            "p90": sorted_samples[int(n * 0.90)],
            "p99": sorted_samples[int(n * 0.99)] if n > 100 else sorted_samples[-1]
        }
    
    def get_routing_distribution(self) -> Dict[str, float]:
        """Get distribution of requests across tiers"""
        total = sum(m.request_count for m in self.window_metrics.values())
        if total == 0:
            return {tier.value: 0.0 for tier in TierType}
        
        return {
            tier.value: round(metrics.request_count / total, 3)
            for tier, metrics in self.window_metrics.items()
        }
    
    def get_sla_compliance(self) -> Dict[str, float]:
        """Calculate SLA compliance (% meeting latency targets)"""
        compliance = {}
        
        for tier in TierType:
            samples = self.latency_samples.get(tier, [])
            if not samples:
                compliance[tier.value] = 1.0
                continue
            
            target = self.LATENCY_TARGETS[tier]
            within_target = sum(1 for s in samples if s <= target)
            compliance[tier.value] = round(within_target / len(samples), 3)
        
        return compliance
    
    def estimate_savings(self) -> Dict[str, Any]:
        """
        Estimate cost savings from intelligent routing
        
        Compares actual cost to theoretical cost if all queries went to BIG tier
        """
        actual_cost = sum(m.total_cost for m in self.window_metrics.values())
        
        # Calculate what it would cost if everything went to BIG
        total_tokens = sum(
            m.total_tokens_in + m.total_tokens_out 
            for m in self.window_metrics.values()
        )
        theoretical_big_cost = (total_tokens / 1000) * self.TIER_COSTS[TierType.BIG]
        
        savings = theoretical_big_cost - actual_cost
        savings_percent = (savings / max(theoretical_big_cost, 0.001)) * 100
        
        return {
            "actual_cost": round(actual_cost, 6),
            "theoretical_cost_all_big": round(theoretical_big_cost, 6),
            "savings": round(savings, 6),
            "savings_percent": round(savings_percent, 1)
        }


# Singleton instance
_cost_tracker: Optional[CostTracker] = None


def get_cost_tracker() -> CostTracker:
    """Get singleton cost tracker"""
    global _cost_tracker
    if _cost_tracker is None:
        _cost_tracker = CostTracker()
    return _cost_tracker
