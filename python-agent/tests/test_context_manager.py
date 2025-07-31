"""Tests for context window management."""

import pytest
from unittest.mock import Mock, patch
from llm_agent.context.context_manager import ContextManager, manage_context_window
from llm_agent.utils.exceptions import ContextError


class TestContextManager:
    """Test context window management."""
    
    def test_initialization(self):
        """Test context manager initialization."""
        manager = ContextManager(model_name="gpt-4")
        
        assert manager.model_name == "gpt-4"
        assert manager.token_counter is not None
    
    def test_initialization_default_model(self):
        """Test initialization with default model."""
        manager = ContextManager()
        
        assert manager.model_name == "gpt-4"
    
    def test_manage_context_within_limits(self, sample_messages):
        """Test context management when within token limits."""
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            mock_counter.count_messages_tokens.return_value = 1000
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            result_messages, stats = manager.manage_context(sample_messages, max_tokens=2000)
            
            assert result_messages == sample_messages
            assert stats["original_tokens"] == 1000
            assert stats["final_tokens"] == 1000
            assert stats["truncated"] == False
            assert stats["compressed"] == False
    
    def test_manage_context_requires_truncation(self, sample_messages):
        """Test context management requiring message truncation."""
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            # First call returns total tokens, subsequent calls return individual message tokens
            mock_counter.count_messages_tokens.side_effect = [3000, 100, 500]  # system msgs, final count
            mock_counter.count_message_tokens.side_effect = [100, 200, 300, 400]  # individual messages
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            result_messages, stats = manager.manage_context(sample_messages, max_tokens=1000)
            
            assert len(result_messages) < len(sample_messages)
            assert stats["truncated"] == True
    
    def test_manage_context_requires_compression(self, sample_messages):
        """Test context management requiring message compression."""
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            # Simulate scenario where truncation isn't enough, need compression
            mock_counter.count_messages_tokens.side_effect = [3000, 100, 1200, 800]  # original, system, after truncation, after compression
            mock_counter.count_message_tokens.side_effect = [100, 200, 300, 400] * 3  # individual messages
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            result_messages, stats = manager.manage_context(sample_messages, max_tokens=1000)
            
            assert stats["truncated"] == True
            assert stats["compressed"] == True
            assert stats["final_tokens"] <= 1000
    
    def test_manage_context_invalid_max_tokens(self, sample_messages):
        """Test context management with invalid max_tokens."""
        manager = ContextManager()
        
        with pytest.raises(ContextError):
            manager.manage_context(sample_messages, max_tokens=0)
    
    def test_truncate_messages_preserve_system(self):
        """Test message truncation preserving system messages."""
        messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Old message"},
            {"role": "assistant", "content": "Old response"},
            {"role": "user", "content": "Recent message"},
            {"role": "assistant", "content": "Recent response"}
        ]
        
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            mock_counter.count_messages_tokens.return_value = 50  # system message tokens
            mock_counter.count_message_tokens.side_effect = [50, 100, 100, 100, 100]  # individual tokens
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            result_messages, token_count = manager._truncate_messages(messages, max_tokens=200, preserve_system=True)
            
            # Should keep system message and most recent messages that fit
            assert len(result_messages) >= 1  # At least system message 
            assert result_messages[0]["role"] == "system"
            assert token_count <= 200
    
    def test_truncate_messages_no_system_preservation(self):
        """Test message truncation without system message preservation."""
        messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "User message"},
            {"role": "assistant", "content": "Assistant response"}
        ]
        
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            mock_counter.count_messages_tokens.return_value = 0  # no system messages preserved
            mock_counter.count_message_tokens.side_effect = [50, 100, 100]
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            result_messages, token_count = manager._truncate_messages(messages, max_tokens=150, preserve_system=False)
            
            # Should treat all messages equally
            assert len(result_messages) <= len(messages)
    
    def test_compress_messages(self):
        """Test message compression."""
        messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "This is a very long user message that should be compressed because it exceeds the minimum length threshold for compression"},
            {"role": "assistant", "content": "Short response"}
        ]
        
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            mock_counter.count_messages_tokens.return_value = 200
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            result_messages, token_count = manager._compress_messages(messages, max_tokens=300, compression_ratio=0.5)
            
            # System message should be unchanged
            assert result_messages[0]["content"] == "System prompt"
            
            # Long message should be compressed
            assert len(result_messages[1]["content"]) < len(messages[1]["content"])
            assert "[truncated]" in result_messages[1]["content"]
            
            # Short message should be unchanged
            assert result_messages[2]["content"] == "Short response"
    
    def test_estimate_tokens_needed(self, sample_messages):
        """Test token estimation."""
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            mock_counter.count_messages_tokens.return_value = 1000
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            total_tokens = manager.estimate_tokens_needed(sample_messages, completion_tokens=500)
            
            assert total_tokens == 1500  # 1000 + 500
    
    def test_get_context_summary(self, sample_messages):
        """Test getting context summary."""
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            mock_counter.count_messages_tokens.return_value = 1000
            mock_counter.get_model_limits.return_value = {"context": 4096, "max_tokens": 1000}
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            summary = manager.get_context_summary(sample_messages)
            
            assert summary["total_messages"] == len(sample_messages)
            assert summary["total_tokens"] == 1000
            assert summary["model_context_limit"] == 4096
            assert "message_breakdown" in summary
    
    def test_get_context_summary_error_handling(self, sample_messages):
        """Test context summary with error."""
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            mock_counter.count_messages_tokens.side_effect = Exception("Count error")
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            summary = manager.get_context_summary(sample_messages)
            
            assert "error" in summary
    
    def test_get_message_breakdown(self, sample_messages):
        """Test message breakdown by role."""
        manager = ContextManager()
        breakdown = manager._get_message_breakdown(sample_messages)
        
        # Count messages by role
        expected_counts = {}
        for msg in sample_messages:
            role = msg.get("role", "unknown")
            expected_counts[role] = expected_counts.get(role, 0) + 1
        
        assert breakdown == expected_counts
    
    def test_manage_context_window_function(self, sample_messages):
        """Test the standalone manage_context_window function."""
        with patch('llm_agent.context.context_manager.ContextManager') as mock_manager_class:
            mock_manager = Mock()
            mock_manager.manage_context.return_value = (sample_messages, {"test": "stats"})
            mock_manager_class.return_value = mock_manager
            
            result_messages, stats = manage_context_window(sample_messages, max_tokens=1000)
            
            assert result_messages == sample_messages
            assert stats == {"test": "stats"}
            mock_manager.manage_context.assert_called_once_with(sample_messages, 1000, True, 0.7)
    
    def test_system_messages_exceed_limit(self):
        """Test handling when system messages alone exceed token limit."""
        messages = [
            {"role": "system", "content": "Very long system prompt" * 100},
            {"role": "user", "content": "User message"}
        ]
        
        with patch('llm_agent.context.context_manager.TokenCounter') as mock_counter_class:
            mock_counter = Mock()
            mock_counter.count_messages_tokens.return_value = 2000  # system messages exceed limit
            mock_counter.count_message_tokens.return_value = 2000
            mock_counter_class.return_value = mock_counter
            
            manager = ContextManager()
            result_messages, token_count = manager._truncate_messages(messages, max_tokens=1000, preserve_system=True)
            
            # Should keep only first system message when they exceed limit
            assert len(result_messages) <= 1
            if result_messages:
                assert result_messages[0]["role"] == "system"