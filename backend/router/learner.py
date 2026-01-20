"""
Learning Engine
Auto-learning loop that improves routing based on outcomes
"""

import asyncio
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from uuid import UUID

from backend.config import get_settings
from backend.db.models import TierType
from backend.db.session import get_async_session
from backend.db import crud


class LearningEngine:
    """
    Automated learning system that:
    1. Records routing outcomes
    2. Generates training samples from production data
    3. Adjusts routing thresholds based on performance
    4. Triggers retraining when needed
    """
    
    def __init__(self):
        self.settings = get_settings()
        
        # Running statistics
        self.tier_success_rates: Dict[TierType, float] = {
            TierType.RULE: 0.95,
            TierType.SMALL: 0.85,
            TierType.BIG: 0.90
        }
        self.tier_escalation_rates: Dict[TierType, float] = {
            TierType.RULE: 0.1,
            TierType.SMALL: 0.15,
            TierType.BIG: 0.0
        }
        
        # Thresholds (adjustable)
        self.quality_threshold = self.settings.escalation_threshold
        self.confidence_threshold = 0.7
        
        # Retraining state
        self.samples_since_retrain = 0
        self.last_retrain_time: Optional[datetime] = None
    
    async def record_outcome(
        self,
        query_id: UUID,
        query_text: str,
        features: Dict[str, Any],
        predicted_tier: TierType,
        actual_tier: TierType,
        quality_score: float,
        success: bool,
        escalated: bool
    ):
        """
        Record the outcome of a routing decision
        
        This updates running statistics and may trigger training sample generation
        """
        async with get_async_session() as db:
            # Update running statistics
            self._update_statistics(predicted_tier, actual_tier, quality_score, escalated)
            
            # Generate training sample if outcome is informative
            should_generate = await self._should_generate_sample(
                predicted_tier, actual_tier, quality_score, escalated
            )
            
            if should_generate:
                # Determine the "correct" label based on outcome
                label = self._determine_label(
                    predicted_tier, actual_tier, quality_score, escalated
                )
                
                await crud.create_training_sample(
                    db=db,
                    query_text=query_text,
                    features=features,
                    label=label,
                    source="auto",
                    confidence=quality_score
                )
                
                self.samples_since_retrain += 1
            
            # Check if retraining is needed
            await self._check_retrain_needed()
    
    def _update_statistics(
        self,
        predicted_tier: TierType,
        actual_tier: TierType,
        quality_score: float,
        escalated: bool
    ):
        """Update running statistics with exponential moving average"""
        alpha = 0.01  # Smoothing factor
        
        # Update success rate for actual tier
        success = quality_score >= self.quality_threshold
        current = self.tier_success_rates.get(actual_tier, 0.8)
        self.tier_success_rates[actual_tier] = (1 - alpha) * current + alpha * float(success)
        
        # Update escalation rate for predicted tier
        if predicted_tier != TierType.BIG:
            current_esc = self.tier_escalation_rates.get(predicted_tier, 0.1)
            self.tier_escalation_rates[predicted_tier] = (
                (1 - alpha) * current_esc + alpha * float(escalated)
            )
    
    async def _should_generate_sample(
        self,
        predicted_tier: TierType,
        actual_tier: TierType,
        quality_score: float,
        escalated: bool
    ) -> bool:
        """Determine if this outcome should become a training sample"""
        # Always sample escalations (learning opportunities)
        if escalated:
            return True
        
        # Sample prediction failures
        if predicted_tier != actual_tier:
            return True
        
        # Sample edge cases (near threshold)
        if 0.5 <= quality_score <= 0.7:
            return True
        
        # Sample successful predictions with high confidence (random subset)
        if quality_score >= 0.9:
            import random
            return random.random() < 0.1  # 10% sample rate
        
        return False
    
    def _determine_label(
        self,
        predicted_tier: TierType,
        actual_tier: TierType,
        quality_score: float,
        escalated: bool
    ) -> TierType:
        """Determine the correct label based on outcome"""
        # If escalated, the actual tier that succeeded is the label
        if escalated:
            return actual_tier
        
        # If prediction was correct and quality was good
        if predicted_tier == actual_tier and quality_score >= self.quality_threshold:
            return actual_tier
        
        # If quality was poor despite reaching the highest tier
        if actual_tier == TierType.BIG and quality_score < self.quality_threshold:
            return TierType.BIG  # Still label as BIG, indicating hard query
        
        return actual_tier
    
    async def _check_retrain_needed(self):
        """Check if retraining should be triggered"""
        min_samples = self.settings.min_samples_for_retrain
        retrain_interval = timedelta(hours=self.settings.retrain_interval_hours)
        
        # Check sample count
        if self.samples_since_retrain < min_samples:
            return
        
        # Check time since last retrain
        if self.last_retrain_time:
            if datetime.utcnow() - self.last_retrain_time < retrain_interval:
                return
        
        # Trigger retraining (in production, this would be async)
        print(f"Retraining triggered: {self.samples_since_retrain} new samples")
        self.samples_since_retrain = 0
        self.last_retrain_time = datetime.utcnow()
        
        # In production, this would trigger the training pipeline
        # For now, just mark that retraining is needed
    
    async def adjust_thresholds(self):
        """
        Dynamically adjust routing thresholds based on performance
        
        This can be called periodically to optimize routing
        """
        # If a tier has high escalation rate, lower its routing threshold
        for tier, esc_rate in self.tier_escalation_rates.items():
            if esc_rate > 0.2:  # More than 20% escalation
                print(f"High escalation rate for {tier}: {esc_rate:.2%}")
                # In production, this would adjust the classifier thresholds
        
        # If a tier has low success rate, increase confidence threshold for it
        for tier, success_rate in self.tier_success_rates.items():
            if success_rate < 0.7:
                print(f"Low success rate for {tier}: {success_rate:.2%}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get current learning statistics"""
        return {
            "tier_success_rates": {
                k.value: round(v, 3) for k, v in self.tier_success_rates.items()
            },
            "tier_escalation_rates": {
                k.value: round(v, 3) for k, v in self.tier_escalation_rates.items()
            },
            "samples_since_retrain": self.samples_since_retrain,
            "last_retrain_time": self.last_retrain_time.isoformat() if self.last_retrain_time else None,
            "quality_threshold": self.quality_threshold,
            "confidence_threshold": self.confidence_threshold
        }


# Singleton instance
_learning_engine: Optional[LearningEngine] = None


def get_learning_engine() -> LearningEngine:
    """Get singleton learning engine instance"""
    global _learning_engine
    if _learning_engine is None:
        _learning_engine = LearningEngine()
    return _learning_engine
