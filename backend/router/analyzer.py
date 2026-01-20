"""
Query Analyzer - Feature Extraction Pipeline
Extracts features from queries for difficulty classification
"""

import re
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class QueryFeatures:
    """Extracted features from a query"""
    # Basic statistics
    token_count: int
    word_count: int
    char_count: int
    avg_word_length: float
    sentence_count: int
    
    # Complexity indicators
    question_depth: int  # Nested questions or multi-part
    has_code: bool
    has_math: bool
    has_list_request: bool
    has_comparison: bool
    has_explanation: bool
    has_reasoning: bool
    
    # Domain detection
    domain_keywords: List[str]
    detected_domains: List[str]
    
    # Semantic features
    embedding: Optional[np.ndarray] = None
    embedding_hash: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (excluding embedding)"""
        d = asdict(self)
        d.pop("embedding", None)
        return d
    
    def to_vector(self) -> np.ndarray:
        """Convert numeric features to vector for ML"""
        return np.array([
            self.token_count,
            self.word_count,
            self.char_count,
            self.avg_word_length,
            self.sentence_count,
            self.question_depth,
            int(self.has_code),
            int(self.has_math),
            int(self.has_list_request),
            int(self.has_comparison),
            int(self.has_explanation),
            int(self.has_reasoning),
            len(self.domain_keywords),
            len(self.detected_domains)
        ], dtype=np.float32)


class QueryAnalyzer:
    """Analyzes queries and extracts features for routing decisions"""
    
    # Patterns for complexity detection
    CODE_PATTERNS = [
        r'```[\s\S]*?```',  # Code blocks
        r'`[^`]+`',  # Inline code
        r'\b(def|class|function|import|from|var|let|const|return)\b',
        r'[{}\[\]();]',  # Code syntax
        r'=>|->|::|&&|\|\|',  # Operators
    ]
    
    MATH_PATTERNS = [
        r'\$.*?\$',  # LaTeX inline
        r'\\\[.*?\\\]',  # LaTeX display
        r'\b(sqrt|log|sin|cos|tan|integral|derivative|matrix)\b',
        r'[∫∑∏√∂∇]',  # Math symbols
        r'\d+\s*[\+\-\*\/\^]\s*\d+',  # Arithmetic
        r'\b\d+\s*(km|m|cm|mm|kg|g|mg|lb|oz|°[CF])\b',  # Units
    ]
    
    LIST_PATTERNS = [
        r'\b(list|enumerate|give me|provide|name)\b.*\b(all|several|multiple|various)\b',
        r'\b(what are|list|show me)\b.*\b(types|kinds|examples|options)\b',
        r'\bsteps to\b',
        r'\bhow to\b.*\b(in \d+ steps|step by step)\b',
    ]
    
    COMPARISON_PATTERNS = [
        r'\b(compare|versus|vs\.?|difference between|better than|prefer)\b',
        r'\b(pros and cons|advantages|disadvantages)\b',
        r'\bwhich (is|are) (better|best|worse|faster|slower)\b',
    ]
    
    EXPLANATION_PATTERNS = [
        r'\b(explain|describe|elaborate|what is|what are|define|meaning of)\b',
        r'\b(how does|how do|why does|why do|why is|why are)\b',
        r'\b(tell me about|teach me|help me understand)\b',
    ]
    
    REASONING_PATTERNS = [
        r'\b(analyze|evaluate|critique|assess|reason|logic)\b',
        r'\b(implications|consequences|if.*then|therefore|hence)\b',
        r'\b(solve|calculate|derive|prove|demonstrate)\b',
        r'\b(multi-step|complex|advanced|difficult)\b',
        r'\b(consider|taking into account|assuming)\b',
    ]
    
    # Domain keywords
    DOMAIN_KEYWORDS = {
        "programming": ["code", "python", "javascript", "java", "c++", "rust", "api", "function", "debug", "compile"],
        "math": ["calculate", "equation", "formula", "algebra", "geometry", "calculus", "statistics"],
        "science": ["physics", "chemistry", "biology", "experiment", "hypothesis", "theory", "research"],
        "medicine": ["symptoms", "diagnosis", "treatment", "disease", "medication", "health"],
        "legal": ["law", "legal", "court", "contract", "rights", "liability", "attorney"],
        "business": ["revenue", "profit", "market", "strategy", "investment", "roi", "kpi"],
        "creative": ["write", "story", "poem", "creative", "fiction", "character", "plot"],
    }
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """Initialize the analyzer with embedding model"""
        self._embedder: Optional[SentenceTransformer] = None
        self._embedding_model = embedding_model
        self._embedding_cache: Dict[str, np.ndarray] = {}
    
    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy load embedding model"""
        if self._embedder is None:
            self._embedder = SentenceTransformer(self._embedding_model)
        return self._embedder
    
    def analyze(self, query: str, compute_embedding: bool = True) -> QueryFeatures:
        """Extract all features from a query"""
        query_lower = query.lower()
        words = query.split()
        sentences = re.split(r'[.!?]+', query)
        sentences = [s for s in sentences if s.strip()]
        
        # Basic statistics
        token_count = len(words)
        word_count = len(words)
        char_count = len(query)
        avg_word_length = sum(len(w) for w in words) / max(len(words), 1)
        sentence_count = len(sentences)
        
        # Question depth (count question marks and "and" conjunctions)
        question_marks = query.count("?")
        conjunctions = len(re.findall(r'\b(and|also|additionally|furthermore|moreover)\b', query_lower))
        question_depth = question_marks + (conjunctions if question_marks > 0 else 0)
        
        # Pattern matching
        has_code = any(re.search(p, query, re.IGNORECASE) for p in self.CODE_PATTERNS)
        has_math = any(re.search(p, query, re.IGNORECASE) for p in self.MATH_PATTERNS)
        has_list_request = any(re.search(p, query_lower) for p in self.LIST_PATTERNS)
        has_comparison = any(re.search(p, query_lower) for p in self.COMPARISON_PATTERNS)
        has_explanation = any(re.search(p, query_lower) for p in self.EXPLANATION_PATTERNS)
        has_reasoning = any(re.search(p, query_lower) for p in self.REASONING_PATTERNS)
        
        # Domain detection
        domain_keywords = []
        detected_domains = []
        for domain, keywords in self.DOMAIN_KEYWORDS.items():
            matches = [kw for kw in keywords if kw in query_lower]
            if matches:
                domain_keywords.extend(matches)
                detected_domains.append(domain)
        
        # Embedding
        embedding = None
        embedding_hash = None
        if compute_embedding:
            embedding = self._get_embedding(query)
            embedding_hash = hashlib.md5(query.encode()).hexdigest()[:16]
        
        return QueryFeatures(
            token_count=token_count,
            word_count=word_count,
            char_count=char_count,
            avg_word_length=avg_word_length,
            sentence_count=sentence_count,
            question_depth=question_depth,
            has_code=has_code,
            has_math=has_math,
            has_list_request=has_list_request,
            has_comparison=has_comparison,
            has_explanation=has_explanation,
            has_reasoning=has_reasoning,
            domain_keywords=domain_keywords,
            detected_domains=detected_domains,
            embedding=embedding,
            embedding_hash=embedding_hash
        )
    
    def _get_embedding(self, query: str) -> np.ndarray:
        """Get embedding with caching"""
        cache_key = hashlib.md5(query.encode()).hexdigest()
        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]
        
        embedding = self.embedder.encode(query, convert_to_numpy=True)
        self._embedding_cache[cache_key] = embedding
        
        # Limit cache size
        if len(self._embedding_cache) > 10000:
            # Remove oldest half
            keys = list(self._embedding_cache.keys())[:5000]
            for k in keys:
                del self._embedding_cache[k]
        
        return embedding
    
    def compute_heuristic_difficulty(self, features: QueryFeatures) -> float:
        """Compute a heuristic difficulty score (0-1) based on features"""
        score = 0.0
        max_score = 10.0
        
        # Token count contribution (longer = harder)
        if features.token_count > 50:
            score += 2.0
        elif features.token_count > 20:
            score += 1.0
        
        # Question depth
        score += min(features.question_depth * 0.5, 2.0)
        
        # Code presence
        if features.has_code:
            score += 2.0
        
        # Math presence
        if features.has_math:
            score += 1.5
        
        # Reasoning required
        if features.has_reasoning:
            score += 2.0
        
        # Multiple domains
        score += min(len(features.detected_domains) * 0.5, 1.5)
        
        return min(score / max_score, 1.0)


# Singleton analyzer instance
_analyzer_instance: Optional[QueryAnalyzer] = None


def get_analyzer() -> QueryAnalyzer:
    """Get the singleton analyzer instance"""
    global _analyzer_instance
    if _analyzer_instance is None:
        _analyzer_instance = QueryAnalyzer()
    return _analyzer_instance
