"""
Small LLM Engine
Interface for the small/fast local LLM tier
"""

import time
from typing import Optional

from backend.config import get_settings
from backend.db.models import TierType
from backend.router.routing import ExecutionResult
from backend.router.evaluator import get_evaluator
from backend.engines.ollama_client import OllamaClient, get_ollama_client


class SmallLLM:
    """
    Small LLM tier for quick, general queries
    
    Uses Llama-3-8B-Instruct or similar small model via Ollama
    Target latency: < 2-5 seconds
    """
    
    SYSTEM_PROMPT = """You are a helpful AI assistant. Provide clear, concise, and accurate responses.
Keep your answers focused and to the point. If you're unsure about something, say so clearly.
Aim to be helpful while being efficient with your responses."""
    
    def __init__(
        self,
        model: Optional[str] = None,
        client: Optional[OllamaClient] = None
    ):
        """Initialize small LLM"""
        self.settings = get_settings()
        self.model = model or self.settings.small_model
        self.client = client or get_ollama_client()
        self.evaluator = get_evaluator()
        
        # Configuration
        self.max_tokens = 512
        self.temperature = 0.7
        self.timeout = self.settings.default_timeout_small
    
    async def generate(
        self,
        query: str,
        context: Optional[str] = None,
        evaluate: bool = True
    ) -> ExecutionResult:
        """
        Generate response using small LLM
        
        Args:
            query: User query
            context: Optional conversation context
            evaluate: Whether to evaluate response quality
        
        Returns:
            ExecutionResult with response and metrics
        """
        start_time = time.time()
        
        try:
            response = await self.client.generate(
                model=self.model,
                prompt=query,
                system=self.SYSTEM_PROMPT,
                context=context,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            # Evaluate quality if requested
            quality_score = None
            if evaluate and response.content:
                quality = self.evaluator.evaluate(query, response.content)
                quality_score = quality.overall
            
            return ExecutionResult(
                tier=TierType.SMALL,
                content=response.content,
                latency_ms=latency_ms,
                tokens_in=response.prompt_tokens,
                tokens_out=response.completion_tokens,
                success=True,
                quality_score=quality_score
            )
        
        except TimeoutError:
            return ExecutionResult(
                tier=TierType.SMALL,
                content="",
                latency_ms=self.timeout * 1000,
                success=False,
                error=f"Request timed out after {self.timeout}s"
            )
        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            return ExecutionResult(
                tier=TierType.SMALL,
                content="",
                latency_ms=latency_ms,
                success=False,
                error=str(e)
            )
    
    async def health_check(self) -> bool:
        """Check if small LLM is available"""
        return await self.client.health_check()


# Singleton instance
_small_llm: Optional[SmallLLM] = None


def get_small_llm() -> SmallLLM:
    """Get singleton small LLM instance"""
    global _small_llm
    if _small_llm is None:
        _small_llm = SmallLLM()
    return _small_llm


async def small_llm_handler(query: str) -> ExecutionResult:
    """Handler function for routing engine"""
    llm = get_small_llm()
    return await llm.generate(query)
