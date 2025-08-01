"""Message compression for context window management."""

import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from llm_agent.core.agent_state import Message
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CompressionResult:
    """Result of message compression operation."""
    
    compressed_messages: List[Message]
    original_count: int
    compressed_count: int
    compression_ratio: float
    tokens_saved: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "compressed_messages": [msg.to_dict() for msg in self.compressed_messages],
            "original_count": self.original_count,
            "compressed_count": self.compressed_count,
            "compression_ratio": self.compression_ratio,
            "tokens_saved": self.tokens_saved
        }


class MessageCompressor:
    """
    Compresses conversation messages to fit within context windows.
    
    Provides strategies for reducing message count while preserving
    important conversation context and system messages.
    """
    
    def __init__(
        self,
        preserve_system_messages: bool = True,
        preserve_recent_messages: int = 5,
        compression_strategy: str = "sliding_window"
    ) -> None:
        """
        Initialize message compressor.
        
        Args:
            preserve_system_messages: Keep all system messages
            preserve_recent_messages: Number of recent messages to always keep
            compression_strategy: Strategy to use ("sliding_window", "summary", "importance")
        """
        self.preserve_system_messages = preserve_system_messages
        self.preserve_recent_messages = preserve_recent_messages
        self.compression_strategy = compression_strategy
        
        logger.debug(f"Initialized MessageCompressor with strategy: {compression_strategy}")
    
    def compress_messages(
        self,
        messages: List[Message],
        target_count: Optional[int] = None,
        target_token_count: Optional[int] = None
    ) -> CompressionResult:
        """
        Compress messages based on specified targets.
        
        Args:
            messages: List of messages to compress
            target_count: Target number of messages to keep
            target_token_count: Target token count (requires token counter)
            
        Returns:
            CompressionResult with compressed messages and statistics
        """
        if not messages:
            return CompressionResult(
                compressed_messages=[],
                original_count=0,
                compressed_count=0,
                compression_ratio=1.0
            )
        
        original_count = len(messages)
        
        # If no target specified, use preservation settings
        if target_count is None and target_token_count is None:
            target_count = max(10, self.preserve_recent_messages)
        
        if self.compression_strategy == "sliding_window":
            compressed = self._sliding_window_compression(messages, target_count)
        elif self.compression_strategy == "summary":
            compressed = self._summary_compression(messages, target_count)
        elif self.compression_strategy == "importance":
            compressed = self._importance_based_compression(messages, target_count)
        else:
            # Default to sliding window
            compressed = self._sliding_window_compression(messages, target_count)
        
        compressed_count = len(compressed)
        compression_ratio = compressed_count / original_count if original_count > 0 else 1.0
        
        logger.debug(f"Compressed {original_count} messages to {compressed_count} (ratio: {compression_ratio:.2f})")
        
        return CompressionResult(
            compressed_messages=compressed,
            original_count=original_count,
            compressed_count=compressed_count,
            compression_ratio=compression_ratio
        )
    
    def _sliding_window_compression(self, messages: List[Message], target_count: Optional[int]) -> List[Message]:
        """Compress using sliding window approach."""
        if target_count is None or len(messages) <= target_count:
            return messages.copy()
        
        # Separate system messages if preserving them
        system_messages = []
        other_messages = []
        
        for msg in messages:
            if self.preserve_system_messages and msg.role == "system":
                system_messages.append(msg)
            else:
                other_messages.append(msg)
        
        # Calculate how many non-system messages to keep
        available_slots = target_count - len(system_messages)
        available_slots = max(available_slots, self.preserve_recent_messages)
        
        # Keep the most recent messages
        if len(other_messages) > available_slots:
            other_messages = other_messages[-available_slots:]
        
        # Combine system messages (at start) with recent messages
        result = system_messages + other_messages
        return result
    
    def _summary_compression(self, messages: List[Message], target_count: Optional[int]) -> List[Message]:
        """Compress using message summarization approach."""
        # For now, implement as sliding window with summary placeholder
        # In a full implementation, this would use LLM to create summaries
        
        compressed = self._sliding_window_compression(messages, target_count)
        
        # If we removed messages, add a summary placeholder
        if len(compressed) < len(messages):
            removed_count = len(messages) - len(compressed)
            summary_message = Message(
                role="system",
                content=f"[SUMMARY: {removed_count} earlier messages compressed]",
                metadata={"type": "compression_summary", "original_count": removed_count}
            )
            
            # Insert summary after system messages but before conversation
            insert_idx = 0
            for i, msg in enumerate(compressed):
                if msg.role == "system" and msg.metadata.get("type") != "compression_summary":
                    insert_idx = i + 1
                else:
                    break
            
            compressed.insert(insert_idx, summary_message)
        
        return compressed
    
    def _importance_based_compression(self, messages: List[Message], target_count: Optional[int]) -> List[Message]:
        """Compress based on message importance scoring."""
        if target_count is None or len(messages) <= target_count:
            return messages.copy()
        
        # Score messages by importance
        scored_messages = []
        for i, msg in enumerate(messages):
            score = self._calculate_importance_score(msg, i, len(messages))
            scored_messages.append((score, msg))
        
        # Sort by importance (descending)
        scored_messages.sort(key=lambda x: x[0], reverse=True)
        
        # Take top messages up to target count
        top_messages = [msg for _, msg in scored_messages[:target_count]]
        
        # Re-sort by original order (using timestamp or position)
        top_messages.sort(key=lambda msg: msg.timestamp)
        
        return top_messages
    
    def _calculate_importance_score(self, message: Message, position: int, total_messages: int) -> float:
        """Calculate importance score for a message."""
        score = 0.0
        
        # Role-based scoring
        if message.role == "system":
            score += 10.0  # System messages are very important
        elif message.role == "user":
            score += 5.0   # User messages are important
        elif message.role == "assistant":
            score += 3.0   # Assistant messages are moderately important
        elif message.role == "tool":
            score += 2.0   # Tool results are less important
        
        # Recency bonus (more recent = higher score)
        recency_ratio = position / total_messages
        score += recency_ratio * 5.0
        
        # Content length bonus (longer = potentially more important)
        content_length = len(message.content)
        if content_length > 100:
            score += 1.0
        elif content_length > 500:
            score += 2.0
        
        # Tool call bonus
        if message.tool_calls:
            score += 3.0
        
        # Metadata-based scoring
        if message.metadata.get("important", False):
            score += 5.0
        
        return score
    
    def estimate_token_savings(
        self,
        original_messages: List[Message],
        compressed_messages: List[Message],
        token_counter = None
    ) -> Optional[int]:
        """
        Estimate token savings from compression.
        
        Args:
            original_messages: Original message list
            compressed_messages: Compressed message list
            token_counter: Optional TokenCounter instance
            
        Returns:
            Estimated tokens saved, or None if token counter not available
        """
        if token_counter is None:
            return None
        
        try:
            original_tokens = sum(
                token_counter.count_message_tokens(msg.content)
                for msg in original_messages
            )
            
            compressed_tokens = sum(
                token_counter.count_message_tokens(msg.content)
                for msg in compressed_messages
            )
            
            return max(0, original_tokens - compressed_tokens)
            
        except Exception as e:
            logger.warning(f"Failed to estimate token savings: {e}")
            return None
    
    def get_compression_stats(self, result: CompressionResult) -> Dict[str, Any]:
        """Get detailed compression statistics."""
        return {
            "original_count": result.original_count,
            "compressed_count": result.compressed_count,
            "messages_removed": result.original_count - result.compressed_count,
            "compression_ratio": result.compression_ratio,
            "space_saved_percent": (1 - result.compression_ratio) * 100,
            "tokens_saved": result.tokens_saved,
            "strategy": self.compression_strategy
        }