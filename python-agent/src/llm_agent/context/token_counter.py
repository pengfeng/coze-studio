"""Token counting utilities for context management."""

import re
from typing import Any, Dict, List, Optional

from llm_agent.utils.exceptions import TokenCountError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class TokenCounter:
    """
    Token counting utilities for managing context window limits.
    
    Provides token estimation and counting for messages and content
    to help manage LLM context window constraints.
    """
    
    def __init__(self, model_name: str = "gpt-4") -> None:
        """
        Initialize token counter.
        
        Args:
            model_name: Name of the LLM model for tokenization
        """
        self.model_name = model_name
        
        # Rough token estimation ratios (characters per token)
        self._char_per_token_ratios = {
            "gpt-4": 4.0,
            "gpt-3.5-turbo": 4.0,
            "claude": 5.0,
            "default": 4.0
        }
        
        logger.debug(f"Initialized TokenCounter for {model_name}")
    
    def count_message_tokens(self, message: Dict[str, Any]) -> int:
        """
        Count tokens in a single message.
        
        Args:
            message: Message dictionary with role and content
            
        Returns:
            Estimated token count
            
        Raises:
            TokenCountError: If token counting fails
        """
        try:
            total_tokens = 0
            
            # Count tokens in content
            content = message.get("content", "")
            if isinstance(content, str):
                total_tokens += self._estimate_text_tokens(content)
            
            # Count tokens in tool calls
            if "tool_calls" in message:
                for tool_call in message["tool_calls"]:
                    if "function" in tool_call:
                        function = tool_call["function"]
                        # Function name
                        name = function.get("name", "")
                        total_tokens += self._estimate_text_tokens(name)
                        
                        # Function arguments (JSON string)
                        arguments = function.get("arguments", "")
                        total_tokens += self._estimate_text_tokens(arguments)
            
            # Add overhead for message structure
            total_tokens += self._get_message_overhead()
            
            return total_tokens
            
        except Exception as e:
            error_msg = f"Failed to count message tokens: {e}"
            logger.error(error_msg)
            raise TokenCountError(error_msg, cause=e)
    
    def count_messages_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """
        Count tokens in a list of messages.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Total estimated token count
            
        Raises:
            TokenCountError: If token counting fails
        """
        try:
            total_tokens = 0
            
            for message in messages:
                total_tokens += self.count_message_tokens(message)
            
            # Add overhead for conversation structure
            total_tokens += self._get_conversation_overhead(len(messages))
            
            logger.debug(f"Counted {total_tokens} tokens in {len(messages)} messages")
            return total_tokens
            
        except Exception as e:
            error_msg = f"Failed to count messages tokens: {e}"
            logger.error(error_msg)
            raise TokenCountError(error_msg, cause=e)
    
    def count_text_tokens(self, text: str) -> int:
        """
        Count tokens in text content.
        
        Args:
            text: Text content to count
            
        Returns:
            Estimated token count
        """
        return self._estimate_text_tokens(text)
    
    def _estimate_text_tokens(self, text: str) -> int:
        """
        Estimate token count for text using character-based approximation.
        
        Args:
            text: Text to estimate
            
        Returns:
            Estimated token count
        """
        if not text:
            return 0
        
        # Get character per token ratio for model
        ratio = self._char_per_token_ratios.get(
            self.model_name,
            self._char_per_token_ratios["default"]
        )
        
        # Basic estimation based on character count
        char_count = len(text)
        token_estimate = max(1, int(char_count / ratio))
        
        # Adjust for different types of content
        # Code tends to have more tokens per character
        if self._is_code_content(text):
            token_estimate = int(token_estimate * 1.3)
        
        # JSON/structured data tends to have more tokens
        if self._is_json_content(text):
            token_estimate = int(token_estimate * 1.2)
        
        return token_estimate
    
    def _is_code_content(self, text: str) -> bool:
        """Check if text appears to be code."""
        code_indicators = [
            "def ", "class ", "function ", "import ", "from ",
            "if __name__", "return ", "print(", "console.log",
            "{", "}", "[", "]", "();", "=>", "::", "->",
            "```", "    "  # Code blocks or heavy indentation
        ]
        
        text_lower = text.lower()
        return any(indicator in text_lower for indicator in code_indicators)
    
    def _is_json_content(self, text: str) -> bool:
        """Check if text appears to be JSON."""
        text_stripped = text.strip()
        return (
            (text_stripped.startswith("{") and text_stripped.endswith("}")) or
            (text_stripped.startswith("[") and text_stripped.endswith("]"))
        )
    
    def _get_message_overhead(self) -> int:
        """Get token overhead per message."""
        # Each message has some overhead for role, formatting, etc.
        return 4
    
    def _get_conversation_overhead(self, message_count: int) -> int:
        """Get token overhead for conversation structure."""
        # Small overhead for conversation formatting
        return min(10, message_count)
    
    def estimate_completion_tokens(
        self,
        max_tokens: Optional[int] = None,
        response_length_factor: float = 0.3
    ) -> int:
        """
        Estimate tokens needed for completion response.
        
        Args:
            max_tokens: Maximum tokens configured for model
            response_length_factor: Factor to estimate response length
            
        Returns:
            Estimated completion tokens needed
        """
        if max_tokens:
            # Estimate based on max_tokens setting
            return min(max_tokens, int(max_tokens * response_length_factor))
        else:
            # Default estimate
            return 500
    
    def check_context_limit(
        self,
        messages: List[Dict[str, Any]],
        max_context_tokens: int,
        max_completion_tokens: Optional[int] = None
    ) -> tuple[bool, int, int]:
        """
        Check if messages fit within context limits.
        
        Args:
            messages: List of messages to check
            max_context_tokens: Maximum context window size
            max_completion_tokens: Maximum tokens for completion
            
        Returns:
            Tuple of (fits_in_context, current_tokens, available_tokens)
        """
        try:
            current_tokens = self.count_messages_tokens(messages)
            
            # Reserve tokens for completion
            completion_tokens = self.estimate_completion_tokens(max_completion_tokens)
            available_tokens = max_context_tokens - completion_tokens
            
            fits = current_tokens <= available_tokens
            
            logger.debug(
                f"Context check: {current_tokens}/{available_tokens} tokens "
                f"(fits: {fits})"
            )
            
            return fits, current_tokens, available_tokens
            
        except Exception as e:
            error_msg = f"Failed to check context limit: {e}"
            logger.error(error_msg)
            raise TokenCountError(error_msg, cause=e)
    
    def get_model_limits(self) -> Dict[str, int]:
        """
        Get token limits for the current model.
        
        Returns:
            Dictionary with model token limits
        """
        limits = {
            "gpt-4": {"context": 8192, "max_tokens": 4096},
            "gpt-4-32k": {"context": 32768, "max_tokens": 4096},
            "gpt-4-turbo-preview": {"context": 128000, "max_tokens": 4096},
            "gpt-3.5-turbo": {"context": 4096, "max_tokens": 4096},
            "gpt-3.5-turbo-16k": {"context": 16384, "max_tokens": 4096},
        }
        
        return limits.get(self.model_name, {"context": 4096, "max_tokens": 1000})
    
    def update_model(self, model_name: str) -> None:
        """Update the model for token counting."""
        self.model_name = model_name
        logger.debug(f"Updated token counter model to {model_name}")
    
    def __str__(self) -> str:
        """String representation of token counter."""
        return f"TokenCounter(model={self.model_name})"