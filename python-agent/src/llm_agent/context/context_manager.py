"""Context window management for conversation truncation and optimization."""

from typing import Any, Dict, List, Optional, Tuple

from llm_agent.context.token_counter import TokenCounter
from llm_agent.utils.exceptions import ContextError, TokenCountError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


def manage_context_window(
    messages: List[Dict[str, Any]],
    max_tokens: int,
    preserve_system: bool = True,
    compression_ratio: float = 0.7
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Manage conversation context to fit within model token limits.
    
    Implements intelligent message truncation, compression, and summarization
    to maintain conversation coherence while respecting token constraints.
    Preserves system messages and recent context.
    
    Args:
        messages: List of conversation messages with content and metadata
        max_tokens: Maximum token limit for the model context window
        preserve_system: Whether to always keep system/persona messages
        compression_ratio: Target compression ratio for older messages
        
    Returns:
        Tuple of (trimmed messages list, token usage statistics dict)
        
    Raises:
        ValueError: If max_tokens is too small for minimum context
        TokenCountError: If token counting fails
    """
    manager = ContextManager()
    return manager.manage_context(messages, max_tokens, preserve_system, compression_ratio)


class ContextManager:
    """
    Manages conversation context to fit within model token limits.
    
    Provides intelligent message truncation, compression, and summarization
    to maintain conversation coherence while respecting token constraints.
    """
    
    def __init__(self, model_name: str = "gpt-4") -> None:
        """
        Initialize context manager.
        
        Args:
            model_name: Name of the LLM model for token counting
        """
        self.model_name = model_name
        self.token_counter = TokenCounter(model_name)
        
        logger.debug(f"Initialized ContextManager for {model_name}")
    
    def manage_context(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        preserve_system: bool = True,
        compression_ratio: float = 0.7
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """
        Manage conversation context to fit within token limits.
        
        Args:
            messages: List of conversation messages
            max_tokens: Maximum token limit
            preserve_system: Whether to preserve system messages
            compression_ratio: Target compression ratio
            
        Returns:
            Tuple of (managed messages, statistics)
            
        Raises:
            ContextError: If context management fails
        """
        try:
            if max_tokens <= 0:
                raise ValueError("max_tokens must be positive")
            
            # Count current tokens
            current_tokens = self.token_counter.count_messages_tokens(messages)
            
            stats = {
                "original_tokens": current_tokens,
                "original_messages": len(messages),
                "max_tokens": max_tokens,
                "final_tokens": current_tokens,
                "final_messages": len(messages),
                "truncated": False,
                "compressed": False
            }
            
            # If within limits, return as-is
            if current_tokens <= max_tokens:
                logger.debug(f"Context within limits: {current_tokens}/{max_tokens} tokens")
                return messages, stats
            
            # Need to reduce context
            logger.debug(f"Context exceeds limits: {current_tokens}/{max_tokens} tokens")
            
            # Try truncation first
            truncated_messages, truncated_tokens = self._truncate_messages(
                messages, max_tokens, preserve_system
            )
            
            if truncated_tokens <= max_tokens:
                stats.update({
                    "final_tokens": truncated_tokens,
                    "final_messages": len(truncated_messages),
                    "truncated": True
                })
                return truncated_messages, stats
            
            # If still too large, try compression
            compressed_messages, compressed_tokens = self._compress_messages(
                truncated_messages, max_tokens, compression_ratio
            )
            
            stats.update({
                "final_tokens": compressed_tokens,
                "final_messages": len(compressed_messages),
                "truncated": True,
                "compressed": True
            })
            
            return compressed_messages, stats
            
        except Exception as e:
            error_msg = f"Failed to manage context: {e}"
            logger.error(error_msg)
            raise ContextError(error_msg, cause=e)
    
    def _truncate_messages(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        preserve_system: bool
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Truncate messages to fit within token limits.
        
        Args:
            messages: List of messages to truncate
            max_tokens: Maximum token limit
            preserve_system: Whether to preserve system messages
            
        Returns:
            Tuple of (truncated messages, token count)
        """
        # Separate system and other messages
        system_messages = []
        other_messages = []
        
        for msg in messages:
            if msg.get("role") == "system" and preserve_system:
                system_messages.append(msg)
            else:
                other_messages.append(msg)
        
        # Calculate tokens used by system messages
        system_tokens = 0
        if system_messages:
            system_tokens = self.token_counter.count_messages_tokens(system_messages)
        
        # Available tokens for other messages
        available_tokens = max_tokens - system_tokens
        
        if available_tokens <= 0:
            # System messages alone exceed limit
            logger.warning("System messages exceed token limit")
            return system_messages[:1] if system_messages else [], system_tokens
        
        # Keep recent messages that fit within available tokens
        kept_messages = []
        current_tokens = 0
        
        # Process messages in reverse order (keep most recent)
        for msg in reversed(other_messages):
            msg_tokens = self.token_counter.count_message_tokens(msg)
            if current_tokens + msg_tokens <= available_tokens:
                kept_messages.insert(0, msg)  # Insert at beginning to maintain order
                current_tokens += msg_tokens
            else:
                break
        
        # Combine system and kept messages
        final_messages = system_messages + kept_messages
        final_tokens = system_tokens + current_tokens
        
        logger.debug(f"Truncated to {len(final_messages)} messages, {final_tokens} tokens")
        return final_messages, final_tokens
    
    def _compress_messages(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        compression_ratio: float
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Compress messages by shortening content.
        
        Args:
            messages: List of messages to compress
            max_tokens: Maximum token limit
            compression_ratio: Target compression ratio
            
        Returns:
            Tuple of (compressed messages, token count)
        """
        compressed_messages = []
        
        for msg in messages:
            # Don't compress system messages
            if msg.get("role") == "system":
                compressed_messages.append(msg)
                continue
            
            # Compress content
            content = msg.get("content", "")
            if isinstance(content, str) and len(content) > 100:
                # Simple compression: truncate long content
                target_length = int(len(content) * compression_ratio)
                compressed_content = content[:target_length]
                if compressed_content != content:
                    compressed_content += "... [truncated]"
                
                compressed_msg = msg.copy()
                compressed_msg["content"] = compressed_content
                compressed_messages.append(compressed_msg)
            else:
                compressed_messages.append(msg)
        
        # Count tokens in compressed messages
        compressed_tokens = self.token_counter.count_messages_tokens(compressed_messages)
        
        logger.debug(f"Compressed to {len(compressed_messages)} messages, {compressed_tokens} tokens")
        return compressed_messages, compressed_tokens
    
    def estimate_tokens_needed(
        self,
        messages: List[Dict[str, Any]],
        completion_tokens: int = 500
    ) -> int:
        """
        Estimate total tokens needed for conversation.
        
        Args:
            messages: List of messages
            completion_tokens: Expected completion tokens
            
        Returns:
            Total estimated tokens needed
        """
        message_tokens = self.token_counter.count_messages_tokens(messages)
        return message_tokens + completion_tokens
    
    def get_context_summary(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get summary information about context.
        
        Args:
            messages: List of messages to analyze
            
        Returns:
            Dictionary with context summary
        """
        try:
            total_tokens = self.token_counter.count_messages_tokens(messages)
            model_limits = self.token_counter.get_model_limits()
            
            return {
                "total_messages": len(messages),
                "total_tokens": total_tokens,
                "model_context_limit": model_limits.get("context", 4096),
                "model_max_tokens": model_limits.get("max_tokens", 1000),
                "context_utilization": total_tokens / model_limits.get("context", 4096),
                "message_breakdown": self._get_message_breakdown(messages)
            }
            
        except Exception as e:
            logger.error(f"Failed to get context summary: {e}")
            return {"error": str(e)}
    
    def _get_message_breakdown(self, messages: List[Dict[str, Any]]) -> Dict[str, int]:
        """Get breakdown of messages by role."""
        breakdown = {}
        for msg in messages:
            role = msg.get("role", "unknown")
            breakdown[role] = breakdown.get(role, 0) + 1
        return breakdown