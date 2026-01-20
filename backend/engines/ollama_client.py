"""
Ollama Client
Shared client for interacting with Ollama API
"""

import asyncio
from dataclasses import dataclass
from typing import Optional, Dict, Any, AsyncIterator

import httpx

from backend.config import get_settings


@dataclass
class OllamaResponse:
    """Response from Ollama API"""
    content: str
    model: str
    total_duration_ns: int
    load_duration_ns: int
    prompt_eval_count: int
    eval_count: int
    done: bool
    
    @property
    def prompt_tokens(self) -> int:
        return self.prompt_eval_count
    
    @property
    def completion_tokens(self) -> int:
        return self.eval_count
    
    @property
    def latency_ms(self) -> int:
        return int(self.total_duration_ns / 1_000_000)


class OllamaClient:
    """
    Async client for Ollama API
    
    Supports:
    - Chat completions
    - Streaming responses
    - Model management
    """
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = 120.0
    ):
        """Initialize Ollama client"""
        self.settings = get_settings()
        self.base_url = base_url or self.settings.ollama_base_url
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None
    
    async def get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client"""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout)
            )
        return self._client
    
    async def close(self):
        """Close HTTP client"""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
    
    async def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        context: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False
    ) -> OllamaResponse:
        """
        Generate completion from Ollama
        
        Args:
            model: Model name (e.g., 'llama3:8b-instruct')
            prompt: User prompt
            system: Optional system prompt
            context: Optional context/history
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream response
        
        Returns:
            OllamaResponse with generated content
        """
        client = await self.get_client()
        
        # Build messages for chat format
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if context:
            messages.append({"role": "assistant", "content": context})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": model,
            "messages": messages,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            },
            "stream": stream
        }
        
        try:
            if stream:
                return await self._generate_streaming(client, payload)
            else:
                response = await client.post("/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
                
                return OllamaResponse(
                    content=data.get("message", {}).get("content", ""),
                    model=data.get("model", model),
                    total_duration_ns=data.get("total_duration", 0),
                    load_duration_ns=data.get("load_duration", 0),
                    prompt_eval_count=data.get("prompt_eval_count", 0),
                    eval_count=data.get("eval_count", 0),
                    done=data.get("done", True)
                )
        except httpx.TimeoutException:
            raise TimeoutError(f"Ollama request timed out after {self.timeout}s")
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"Ollama API error: {e.response.status_code}")
    
    async def _generate_streaming(
        self,
        client: httpx.AsyncClient,
        payload: Dict[str, Any]
    ) -> OllamaResponse:
        """Handle streaming response"""
        content_parts = []
        final_data = {}
        
        async with client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line:
                    import json
                    data = json.loads(line)
                    if "message" in data:
                        content_parts.append(data["message"].get("content", ""))
                    if data.get("done"):
                        final_data = data
        
        return OllamaResponse(
            content="".join(content_parts),
            model=final_data.get("model", payload["model"]),
            total_duration_ns=final_data.get("total_duration", 0),
            load_duration_ns=final_data.get("load_duration", 0),
            prompt_eval_count=final_data.get("prompt_eval_count", 0),
            eval_count=final_data.get("eval_count", 0),
            done=True
        )
    
    async def list_models(self) -> list:
        """List available models"""
        client = await self.get_client()
        try:
            response = await client.get("/api/tags")
            response.raise_for_status()
            return response.json().get("models", [])
        except Exception as e:
            print(f"Failed to list models: {e}")
            return []
    
    async def health_check(self) -> bool:
        """Check if Ollama is running and accessible"""
        try:
            client = await self.get_client()
            response = await client.get("/api/tags")
            return response.status_code == 200
        except Exception:
            return False


# Singleton instance
_ollama_client: Optional[OllamaClient] = None


def get_ollama_client() -> OllamaClient:
    """Get singleton Ollama client"""
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OllamaClient()
    return _ollama_client
