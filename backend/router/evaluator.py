"""
Answer Evaluator
Scores response quality to determine if escalation is needed
"""

import re
from dataclasses import dataclass
from typing import Optional, List

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class QualityScore:
    """Detailed quality assessment of a response"""
    overall: float  # 0.0 to 1.0
    relevance: float  # How relevant to the query
    coherence: float  # How coherent/well-structured
    completeness: float  # How complete the answer is
    confidence: float  # How confident the response sounds
    should_escalate: bool  # Recommendation to escalate
    reasons: List[str]  # Reasons for the score


class AnswerEvaluator:
    """
    Evaluates LLM responses for quality
    
    Quality signals:
    - Response length vs expected
    - Semantic similarity to query
    - Confidence markers detection
    - Coherence indicators
    - Format compliance
    """
    
    # Low confidence markers (reduce score)
    LOW_CONFIDENCE_PATTERNS = [
        r"\b(i think|i believe|maybe|perhaps|possibly|probably|might)\b",
        r"\b(i'm not sure|i don't know|uncertain|unclear)\b",
        r"\b(as far as i know|to my knowledge|i could be wrong)\b",
        r"\b(generally|typically|usually|often|sometimes)\b(?!.*\bspecifically\b)",
    ]
    
    # High confidence markers (increase score)
    HIGH_CONFIDENCE_PATTERNS = [
        r"\b(definitely|certainly|absolutely|clearly|obviously)\b",
        r"\b(the answer is|this is|it is)\b",
        r"\b(according to|based on|research shows)\b",
    ]
    
    # Incomplete response markers
    INCOMPLETE_PATTERNS = [
        r"\.\.\.$",  # Trailing ellipsis
        r"^(here|this|the|a)\s*$",  # Single word responses
        r"\b(etc|and so on|and more)\b\s*$",  # Trailing "etc"
        r"^I (can|will|would)(?!\s+\w)",  # Incomplete intentions
    ]
    
    # Refusal patterns
    REFUSAL_PATTERNS = [
        r"\b(i cannot|i can't|i'm unable|i am unable)\b",
        r"\b(i don't have|i lack|beyond my)\b",
        r"\b(please (provide|specify|clarify))\b",
        r"\b(not (able|possible|within my))\b",
    ]
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """Initialize evaluator with optional embedding model"""
        self._embedder: Optional[SentenceTransformer] = None
        self._embedding_model = embedding_model
    
    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy load embedding model"""
        if self._embedder is None:
            self._embedder = SentenceTransformer(self._embedding_model)
        return self._embedder
    
    def evaluate(
        self,
        query: str,
        response: str,
        min_length: int = 10,
        expected_format: Optional[str] = None
    ) -> QualityScore:
        """
        Evaluate response quality
        
        Args:
            query: Original query text
            response: LLM response text
            min_length: Minimum expected response length
            expected_format: Optional expected format (e.g., 'list', 'code', 'json')
        
        Returns:
            QualityScore with detailed assessment
        """
        reasons = []
        
        # Check for empty/very short responses
        if not response or len(response.strip()) < min_length:
            reasons.append("Response too short")
            return QualityScore(
                overall=0.1,
                relevance=0.0,
                coherence=0.0,
                completeness=0.1,
                confidence=0.0,
                should_escalate=True,
                reasons=reasons
            )
        
        # Check for refusals
        refusal_score = self._check_patterns(response, self.REFUSAL_PATTERNS)
        if refusal_score > 0.3:
            reasons.append("Response contains refusal")
            return QualityScore(
                overall=0.2,
                relevance=0.3,
                coherence=0.8,
                completeness=0.1,
                confidence=0.5,
                should_escalate=True,
                reasons=reasons
            )
        
        # Calculate individual scores
        relevance = self._calculate_relevance(query, response)
        coherence = self._calculate_coherence(response)
        completeness = self._calculate_completeness(response, expected_format)
        confidence = self._calculate_confidence(response)
        
        # Weighted overall score
        weights = {
            'relevance': 0.35,
            'coherence': 0.20,
            'completeness': 0.25,
            'confidence': 0.20
        }
        
        overall = (
            weights['relevance'] * relevance +
            weights['coherence'] * coherence +
            weights['completeness'] * completeness +
            weights['confidence'] * confidence
        )
        
        # Determine if escalation is recommended
        should_escalate = overall < 0.6 or relevance < 0.4
        
        if relevance < 0.5:
            reasons.append("Low relevance to query")
        if completeness < 0.5:
            reasons.append("Response appears incomplete")
        if confidence < 0.5:
            reasons.append("Low confidence indicators")
        
        return QualityScore(
            overall=round(overall, 3),
            relevance=round(relevance, 3),
            coherence=round(coherence, 3),
            completeness=round(completeness, 3),
            confidence=round(confidence, 3),
            should_escalate=should_escalate,
            reasons=reasons
        )
    
    def _calculate_relevance(self, query: str, response: str) -> float:
        """Calculate semantic relevance using embeddings"""
        try:
            query_emb = self.embedder.encode(query, convert_to_numpy=True)
            response_emb = self.embedder.encode(response[:500], convert_to_numpy=True)
            
            # Cosine similarity
            similarity = np.dot(query_emb, response_emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(response_emb)
            )
            
            # Scale to 0-1 (similarity can be negative)
            return max(0, min(1, (similarity + 1) / 2 + 0.2))
        except Exception:
            # Fallback: keyword overlap
            query_words = set(query.lower().split())
            response_words = set(response.lower().split())
            if len(query_words) == 0:
                return 0.5
            overlap = len(query_words & response_words) / len(query_words)
            return min(1.0, overlap + 0.3)
    
    def _calculate_coherence(self, response: str) -> float:
        """Assess response coherence and structure"""
        score = 0.7  # Base score
        
        # Check sentence structure
        sentences = re.split(r'[.!?]+', response)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) == 0:
            return 0.3
        
        # Good: has multiple sentences
        if len(sentences) >= 2:
            score += 0.1
        
        # Good: sentences have reasonable length
        avg_len = sum(len(s.split()) for s in sentences) / len(sentences)
        if 5 <= avg_len <= 25:
            score += 0.1
        
        # Good: has structure (bullets, numbers, paragraphs)
        if re.search(r'^[\s]*[-•*]\s', response, re.MULTILINE):
            score += 0.05
        if re.search(r'^[\s]*\d+[.)]\s', response, re.MULTILINE):
            score += 0.05
        
        return min(1.0, score)
    
    def _calculate_completeness(
        self,
        response: str,
        expected_format: Optional[str] = None
    ) -> float:
        """Assess response completeness"""
        score = 0.6  # Base score
        
        # Check for incomplete patterns
        incomplete_score = self._check_patterns(response, self.INCOMPLETE_PATTERNS)
        score -= incomplete_score * 0.3
        
        # Length-based assessment
        word_count = len(response.split())
        if word_count >= 20:
            score += 0.2
        if word_count >= 50:
            score += 0.1
        
        # Format compliance
        if expected_format:
            if expected_format == 'list' and re.search(r'^[\s]*[-•*\d]', response, re.MULTILINE):
                score += 0.1
            elif expected_format == 'code' and '```' in response:
                score += 0.1
            elif expected_format == 'json' and response.strip().startswith('{'):
                score += 0.1
        
        return max(0, min(1.0, score))
    
    def _calculate_confidence(self, response: str) -> float:
        """Assess confidence level from language patterns"""
        # Base score
        score = 0.6
        
        # Check low confidence patterns
        low_conf = self._check_patterns(response, self.LOW_CONFIDENCE_PATTERNS)
        score -= low_conf * 0.3
        
        # Check high confidence patterns
        high_conf = self._check_patterns(response, self.HIGH_CONFIDENCE_PATTERNS)
        score += high_conf * 0.2
        
        return max(0, min(1.0, score))
    
    def _check_patterns(self, text: str, patterns: List[str]) -> float:
        """Check how many patterns match in text, return 0-1 score"""
        text_lower = text.lower()
        matches = sum(1 for p in patterns if re.search(p, text_lower, re.IGNORECASE))
        return min(1.0, matches / max(len(patterns), 1))


# Singleton instance
_evaluator_instance: Optional[AnswerEvaluator] = None


def get_evaluator() -> AnswerEvaluator:
    """Get singleton evaluator instance"""
    global _evaluator_instance
    if _evaluator_instance is None:
        _evaluator_instance = AnswerEvaluator()
    return _evaluator_instance
