"""
Direct Anthropic API Provider

Uses the Anthropic Python SDK to access Claude models directly.
"""

import time
import logging
from typing import List, Dict, Any, Optional

from .base import (
    LLMProvider,
    LLMConfig,
    LLMResponse,
    Message,
    TokenUsage,
    ProviderError,
    AuthenticationError,
    TimeoutError as ProviderTimeoutError,
)

logger = logging.getLogger(__name__)

# Thinking is always on for these models and counts toward max_tokens, so a limit
# sized for the visible answer alone can cut the answer off.
ALWAYS_THINKING_MODELS = ("claude-opus-5-6",)
THINKING_MAX_TOKENS = 64000


def resolve_max_tokens(model: str, requested: int) -> int:
    """Leave room for thinking where it is always on; keep the 8192 cap elsewhere."""
    if model.startswith(ALWAYS_THINKING_MODELS):
        return max(requested, THINKING_MAX_TOKENS)
    return min(requested, 8192)


def create_message(client, **request_kwargs):
    """Send a request as a stream, so long outputs don't time out, and return the full message."""
    with client.messages.stream(**request_kwargs) as stream:
        return stream.get_final_message()


def extract_text(response) -> str:
    """Join the text blocks. Thinking blocks can come first, so content[0] may not be text."""
    return "".join(block.text for block in response.content if block.type == "text")


class AnthropicProvider(LLMProvider):
    """
    Direct Anthropic API provider using the official SDK.
    
    Configuration:
        api_key: Anthropic API key
        base_url: Optional custom base URL
        model: Default model name (e.g., 'claude-opus-5-6')
        timeout: Request timeout in seconds (default: 600)
    """
    
    AVAILABLE_MODELS = [
        "claude-opus-5-6",
    ]
    
    DEFAULT_MODEL = "claude-opus-5-6"
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        if not config.get("api_key"):
            raise ValueError("Anthropic provider requires 'api_key' in config")
        
        self._api_key = config["api_key"]
        self._base_url = config.get("base_url")
        self._timeout = config.get("timeout", 600.0)
        self._default_model = config.get("model", self.DEFAULT_MODEL)
        
        # Initialize client lazily
        self._client = None
    
    def _get_client(self):
        """Get or create the Anthropic client"""
        if self._client is None:
            try:
                import anthropic
                
                client_kwargs = {
                    "api_key": self._api_key,
                    "timeout": anthropic.Timeout(self._timeout, connect=60.0),
                }
                
                if self._base_url:
                    client_kwargs["base_url"] = self._base_url
                
                self._client = anthropic.Anthropic(**client_kwargs)
            except ImportError:
                raise ProviderError(
                    self.name,
                    "anthropic package not installed. Run: pip install anthropic"
                )
        return self._client
    
    def complete(
        self,
        messages: List[Message],
        config: Optional[LLMConfig] = None,
        system_prompt: Optional[str] = None
    ) -> LLMResponse:
        """Send messages to Anthropic API and get completion"""
        
        cfg = self._get_config(config)
        model = self._get_model(config)
        client = self._get_client()
        
        # Build message list
        formatted_messages = []
        for msg in messages:
            formatted_messages.append({
                "role": msg.role.value,
                "content": msg.get_full_content()
            })
        
        max_tokens = resolve_max_tokens(model, cfg.max_tokens)
        
        logger.info(f"Anthropic request: model={model}, messages={len(formatted_messages)}")
        start_time = time.time()
        
        try:
            # Build request kwargs
            request_kwargs = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": formatted_messages,
            }
            
            if system_prompt:
                request_kwargs["system"] = system_prompt
            
            response = create_message(client, **request_kwargs)
            
            latency_ms = self._measure_latency(start_time)
            logger.info(f"Anthropic response: latency={latency_ms}ms")
            
            if response.stop_reason == "refusal":
                raise ProviderError(self.name, "The model declined this request (stop_reason: refusal)")
            
            content = extract_text(response)
            
            # Extract usage
            usage = TokenUsage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            )
            
            return LLMResponse(
                content=content,
                usage=usage,
                finish_reason=response.stop_reason or "stop",
                latency_ms=latency_ms,
                model=model,
                provider=self.name,
                raw_response=response,
            )
            
        except ProviderError:
            raise
        except Exception as e:
            latency_ms = self._measure_latency(start_time)
            error_str = str(e).lower()
            
            logger.error(f"Anthropic error after {latency_ms}ms: {e}")
            
            if "401" in error_str or "unauthorized" in error_str or "authentication" in error_str:
                raise AuthenticationError(
                    self.name,
                    f"Authentication failed. Check your API key. Error: {e}",
                    original_error=e
                )
            elif "timeout" in error_str:
                raise ProviderTimeoutError(
                    self.name,
                    f"Request timed out after {cfg.timeout}s",
                    original_error=e
                )
            else:
                raise ProviderError(
                    self.name,
                    f"Request failed: {e}",
                    original_error=e
                )
    
    def available_models(self) -> List[str]:
        """List available models"""
        return self.AVAILABLE_MODELS.copy()
    
    @property
    def name(self) -> str:
        return "anthropic"


