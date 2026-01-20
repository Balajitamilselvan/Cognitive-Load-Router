"""
Big LLM Engine
Interface for the large reasoning model tier
"""

import time
from typing import Optional

from backend.config import get_settings
from backend.db.models import TierType
from backend.router.routing import ExecutionResult
from backend.router.evaluator import get_evaluator
from backend.engines.ollama_client import OllamaClient, get_ollama_client


class BigLLM:
    """
    Big LLM tier for complex reasoning queries
    
    Uses Llama-3-70B or Mixtral-8x7B via Ollama
    Target latency: < 30-60 seconds
    """
    
    SYSTEM_PROMPT = """You are an advanced AI assistant specialized in complex reasoning and analysis.
Take your time to think through problems carefully. Provide detailed, well-structured responses.
When solving complex problems:
1. Break down the problem into components
2. Analyze each component thoroughly
3. Synthesize your findings into a coherent answer
4. Explain your reasoning clearly

If a problem requires multiple steps, show your work. If you're uncertain, explain the sources of uncertainty."""
    
    def __init__(
        self,
        model: Optional[str] = None,
        client: Optional[OllamaClient] = None
    ):
        """Initialize big LLM"""
        self.settings = get_settings()
        self.model = model or self.settings.big_model
        self.client = client or get_ollama_client()
        self.evaluator = get_evaluator()
        
        # Configuration - more generous for complex queries
        self.max_tokens = 2048
        self.temperature = 0.5  # Lower for more focused reasoning
        self.timeout = self.settings.default_timeout_big
    
    async def generate(
        self,
        query: str,
        context: Optional[str] = None,
        evaluate: bool = True
    ) -> ExecutionResult:
        """
        Generate response using big LLM
        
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
                tier=TierType.BIG,
                content=response.content,
                latency_ms=latency_ms,
                tokens_in=response.prompt_tokens,
                tokens_out=response.completion_tokens,
                success=True,
                quality_score=quality_score
            )
        
        except TimeoutError:
            return ExecutionResult(
                tier=TierType.BIG,
                content="",
                latency_ms=self.timeout * 1000,
                success=False,
                error=f"Request timed out after {self.timeout}s"
            )
        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            return ExecutionResult(
                tier=TierType.BIG,
                content="",
                latency_ms=latency_ms,
                success=False,
                error=str(e)
            )
    
    async def generate_with_thinking(
        self,
        query: str,
        context: Optional[str] = None
    ) -> ExecutionResult:
        """
        Generate response with explicit chain-of-thought prompting
        
        Useful for very complex problems that benefit from step-by-step reasoning
        """
        cot_prompt = f"""Let's approach this step by step.

Question: {query}

Please think through this carefully:
1. First, identify what the question is really asking
2. Break down the problem into parts
3. Solve each part
4. Combine your findings

Your detailed response:"""
        
        return await self.generate(cot_prompt, context)
    
    async def health_check(self) -> bool:
        """Check if big LLM is available"""
        return await self.client.health_check()


# Singleton instance
_big_llm: Optional[BigLLM] = None


def get_big_llm() -> BigLLM:
    """Get singleton big LLM instance"""
    global _big_llm
    if _big_llm is None:
        _big_llm = BigLLM()
    return _big_llm


async def big_llm_handler(query: str) -> ExecutionResult:
    """Handler function for routing engine"""
    llm = get_big_llm()
    return await llm.generate(query)
