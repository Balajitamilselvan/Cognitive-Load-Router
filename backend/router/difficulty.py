"""
Difficulty Classifier
Predicts query complexity tier using ML and rule-based fallbacks
"""

import os
import pickle
from dataclasses import dataclass
from typing import Tuple, Optional, List
from pathlib import Path

import numpy as np

from backend.db.models import TierType
from backend.router.analyzer import QueryFeatures, QueryAnalyzer, get_analyzer
from backend.config import get_settings


@dataclass
class DifficultyPrediction:
    """Result of difficulty prediction"""
    tier: TierType
    confidence: float
    method: str  # 'rule', 'ml', 'heuristic'
    probabilities: Optional[dict] = None


class DifficultyClassifier:
    """
    Two-stage classifier:
    1. Rule-based pre-filter for obvious cases
    2. ML model for nuanced prediction
    """
    
    # Rule-based patterns for TRIVIAL tier (Rule Engine)
    TRIVIAL_PATTERNS = [
        # Greetings
        lambda q: q.lower().strip() in ["hi", "hello", "hey", "good morning", "good afternoon", "good evening", "bye", "goodbye"],
        # Simple time/date
        lambda q: q.lower().strip() in ["what time is it", "what's the time", "what is the time", "current time", "today's date", "what's the date"],
        # Basic math (simple arithmetic)
        lambda q: _is_simple_arithmetic(q),
        # Yes/No questions that are trivial
        lambda q: q.lower().startswith(("is ", "are ", "can ", "do ", "does ")) and len(q.split()) < 6,
    ]
    
    # Patterns that always require BIG model
    COMPLEX_PATTERNS = [
        # Multi-step reasoning
        lambda q, f: f.has_reasoning and f.question_depth > 2,
        # Code with explanation
        lambda q, f: f.has_code and f.has_explanation and f.word_count > 50,
        # Complex math
        lambda q, f: f.has_math and any(
            kw in q.lower() for kw in ["prove", "derive", "integrate", "differentiate", "solve for"]
        ),
        # Multi-domain queries
        lambda q, f: len(f.detected_domains) >= 3,
        # Very long queries
        lambda q, f: f.word_count > 100,
    ]
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize classifier with optional pre-trained model"""
        self.settings = get_settings()
        self.model_path = model_path or self.settings.difficulty_model_path
        self.model = None
        self.analyzer = get_analyzer()
        self._load_model()
    
    def _load_model(self):
        """Load trained ML model if available"""
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                print(f"Loaded difficulty model from {self.model_path}")
            except Exception as e:
                print(f"Failed to load model: {e}")
                self.model = None
        else:
            print(f"No model found at {self.model_path}, using heuristics only")
    
    def predict(self, query: str, features: Optional[QueryFeatures] = None) -> DifficultyPrediction:
        """
        Predict the appropriate tier for a query
        
        Returns:
            DifficultyPrediction with tier, confidence, and method used
        """
        # Get features if not provided
        if features is None:
            features = self.analyzer.analyze(query, compute_embedding=True)
        
        # Stage 1: Rule-based pre-filter for trivial cases
        if self._is_trivial(query):
            return DifficultyPrediction(
                tier=TierType.RULE,
                confidence=0.95,
                method="rule"
            )
        
        # Stage 1b: Rule-based for obvious complex cases
        if self._is_definitely_complex(query, features):
            return DifficultyPrediction(
                tier=TierType.BIG,
                confidence=0.90,
                method="rule"
            )
        
        # Stage 2: ML model prediction
        if self.model is not None:
            try:
                return self._ml_predict(query, features)
            except Exception as e:
                print(f"ML prediction failed: {e}, falling back to heuristics")
        
        # Stage 3: Heuristic fallback
        return self._heuristic_predict(query, features)
    
    def _is_trivial(self, query: str) -> bool:
        """Check if query matches trivial patterns"""
        for pattern in self.TRIVIAL_PATTERNS:
            try:
                if pattern(query):
                    return True
            except:
                continue
        return False
    
    def _is_definitely_complex(self, query: str, features: QueryFeatures) -> bool:
        """Check if query definitely requires big model"""
        for pattern in self.COMPLEX_PATTERNS:
            try:
                if pattern(query, features):
                    return True
            except:
                continue
        return False
    
    def _ml_predict(self, query: str, features: QueryFeatures) -> DifficultyPrediction:
        """Use trained ML model for prediction"""
        # Combine numeric features with embedding
        numeric_features = features.to_vector()
        
        if features.embedding is not None:
            combined = np.concatenate([numeric_features, features.embedding])
        else:
            combined = numeric_features
        
        # Get prediction and probabilities
        combined_2d = combined.reshape(1, -1)
        prediction = self.model.predict(combined_2d)[0]
        
        # Get probabilities if available
        probabilities = None
        confidence = 0.8  # Default confidence
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(combined_2d)[0]
            confidence = float(max(proba))
            probabilities = {
                TierType.RULE.value: float(proba[0]) if len(proba) > 0 else 0,
                TierType.SMALL.value: float(proba[1]) if len(proba) > 1 else 0,
                TierType.BIG.value: float(proba[2]) if len(proba) > 2 else 0,
            }
        
        # Map prediction to tier
        tier_map = {0: TierType.RULE, 1: TierType.SMALL, 2: TierType.BIG}
        tier = tier_map.get(prediction, TierType.SMALL)
        
        return DifficultyPrediction(
            tier=tier,
            confidence=confidence,
            method="ml",
            probabilities=probabilities
        )
    
    def _heuristic_predict(self, query: str, features: QueryFeatures) -> DifficultyPrediction:
        """Fallback heuristic prediction based on features"""
        difficulty_score = self.analyzer.compute_heuristic_difficulty(features)
        
        # Thresholds for tier assignment
        if difficulty_score < 0.2:
            tier = TierType.RULE
            confidence = 0.7 + (0.2 - difficulty_score)
        elif difficulty_score < 0.5:
            tier = TierType.SMALL
            confidence = 0.6 + (0.5 - difficulty_score) * 0.2
        else:
            tier = TierType.BIG
            confidence = 0.5 + difficulty_score * 0.3
        
        return DifficultyPrediction(
            tier=tier,
            confidence=min(confidence, 0.85),  # Cap confidence for heuristics
            method="heuristic",
            probabilities={
                TierType.RULE.value: max(0, 0.3 - difficulty_score),
                TierType.SMALL.value: max(0, 0.5 - abs(difficulty_score - 0.35)),
                TierType.BIG.value: difficulty_score
            }
        )
    
    def batch_predict(self, queries: List[str]) -> List[DifficultyPrediction]:
        """Predict difficulty for multiple queries"""
        return [self.predict(q) for q in queries]


def _is_simple_arithmetic(query: str) -> bool:
    """Check if query is simple arithmetic"""
    import re
    # Pattern: number operator number (optionally with equals)
    pattern = r'^[\s]*\d+[\s]*[\+\-\*\/][\s]*\d+[\s]*[=?]?[\s]*$'
    if re.match(pattern, query.strip()):
        return True
    
    # "what is X + Y" style
    pattern2 = r'^what\s*(is|\'s)\s*\d+\s*[\+\-\*\/]\s*\d+\s*\??$'
    if re.match(pattern2, query.lower().strip()):
        return True
    
    return False


# Singleton instance
_classifier_instance: Optional[DifficultyClassifier] = None


def get_classifier() -> DifficultyClassifier:
    """Get singleton classifier instance"""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = DifficultyClassifier()
    return _classifier_instance
