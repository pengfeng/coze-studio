"""Model configuration management for LLM clients."""

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from llm_agent.utils.exceptions import LLMError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelConfig:
    """
    Configuration for LLM model settings.
    
    Manages model parameters, API settings, and generation options
    for different LLM providers and models.
    """
    
    model_name: str = "gpt-4"
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[List[str]] = None
    stream: bool = True
    timeout: int = 60
    max_retries: int = 3
    
    def __post_init__(self) -> None:
        """Validate and set default values after initialization."""
        # Get API key from environment if not provided
        if not self.api_key:
            self.api_key = os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise LLMError("OpenAI API key not provided and OPENAI_API_KEY env var not set")
        
        # Set model-specific defaults
        if self.model_name.startswith("gpt-4"):
            if self.max_tokens is None:
                self.max_tokens = 4096
        elif self.model_name.startswith("gpt-3.5"):
            if self.max_tokens is None:
                self.max_tokens = 4096
        
        # Validate parameters
        if not 0.0 <= self.temperature <= 2.0:
            raise LLMError("Temperature must be between 0.0 and 2.0")
        
        if not 0.0 <= self.top_p <= 1.0:
            raise LLMError("top_p must be between 0.0 and 1.0")
        
        if not -2.0 <= self.frequency_penalty <= 2.0:
            raise LLMError("frequency_penalty must be between -2.0 and 2.0")
        
        if not -2.0 <= self.presence_penalty <= 2.0:
            raise LLMError("presence_penalty must be between -2.0 and 2.0")
        
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise LLMError("max_tokens must be positive")
        
        if self.timeout <= 0:
            raise LLMError("timeout must be positive")
        
        if self.max_retries < 0:
            raise LLMError("max_retries must be non-negative")
        
        logger.debug(f"Initialized ModelConfig for {self.model_name}")
    
    def to_openai_params(self) -> Dict[str, Any]:
        """
        Convert to OpenAI API parameters.
        
        Returns:
            Dictionary of parameters for OpenAI API calls
        """
        params = {
            "model": self.model_name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "stream": self.stream
        }
        
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        
        if self.stop is not None:
            params["stop"] = self.stop
        
        return params
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "model_name": self.model_name,
            "api_base": self.api_base,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "stop": self.stop,
            "stream": self.stream,
            "timeout": self.timeout,
            "max_retries": self.max_retries
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        """Create configuration from dictionary."""
        return cls(**data)
    
    @classmethod
    def gpt4_default(cls, api_key: Optional[str] = None) -> "ModelConfig":
        """Create default GPT-4 configuration."""
        return cls(
            model_name="gpt-4",
            api_key=api_key,
            temperature=0.7,
            max_tokens=4096
        )
    
    @classmethod
    def gpt35_turbo_default(cls, api_key: Optional[str] = None) -> "ModelConfig":
        """Create default GPT-3.5 Turbo configuration."""
        return cls(
            model_name="gpt-3.5-turbo",
            api_key=api_key,
            temperature=0.7,
            max_tokens=4096
        )
    
    @classmethod
    def gpt4_turbo_default(cls, api_key: Optional[str] = None) -> "ModelConfig":
        """Create default GPT-4 Turbo configuration."""
        return cls(
            model_name="gpt-4-turbo-preview",
            api_key=api_key,
            temperature=0.7,
            max_tokens=4096
        )
    
    def with_streaming(self, enabled: bool = True) -> "ModelConfig":
        """Create a copy with streaming enabled/disabled."""
        config_dict = self.to_dict()
        config_dict["stream"] = enabled
        return self.__class__.from_dict(config_dict)
    
    def with_temperature(self, temperature: float) -> "ModelConfig":
        """Create a copy with different temperature."""
        config_dict = self.to_dict()
        config_dict["temperature"] = temperature
        return self.__class__.from_dict(config_dict)
    
    def with_max_tokens(self, max_tokens: int) -> "ModelConfig":
        """Create a copy with different max_tokens."""
        config_dict = self.to_dict()
        config_dict["max_tokens"] = max_tokens
        return self.__class__.from_dict(config_dict)
    
    def supports_tools(self) -> bool:
        """Check if the model supports tool/function calling."""
        return self.model_name in [
            "gpt-4",
            "gpt-4-turbo-preview", 
            "gpt-4-0613",
            "gpt-4-1106-preview",
            "gpt-3.5-turbo",
            "gpt-3.5-turbo-0613",
            "gpt-3.5-turbo-1106"
        ]
    
    def get_context_window(self) -> int:
        """Get the context window size for the model."""
        context_windows = {
            "gpt-4": 8192,
            "gpt-4-32k": 32768,
            "gpt-4-turbo-preview": 128000,
            "gpt-4-1106-preview": 128000,
            "gpt-3.5-turbo": 4096,
            "gpt-3.5-turbo-16k": 16384,
            "gpt-3.5-turbo-1106": 16384
        }
        
        return context_windows.get(self.model_name, 4096)
    
    def __str__(self) -> str:
        """String representation of the configuration."""
        return f"ModelConfig(model={self.model_name}, temp={self.temperature}, stream={self.stream})"