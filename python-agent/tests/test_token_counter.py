"""Tests for token counting utilities."""

import pytest
from llm_agent.context.token_counter import TokenCounter
from llm_agent.utils.exceptions import TokenCountError


class TestTokenCounter:
    """Test token counting functionality."""
    
    def test_initialization(self):
        """Test token counter initialization."""
        counter = TokenCounter(model_name="gpt-4")
        
        assert counter.model_name == "gpt-4"
    
    def test_initialization_default_model(self):
        """Test initialization with default model."""
        counter = TokenCounter()
        
        assert counter.model_name == "gpt-4"
    
    def test_count_message_tokens_simple(self):
        """Test counting tokens in a simple message."""
        counter = TokenCounter()
        
        message = {"role": "user", "content": "Hello world!"}
        token_count = counter.count_message_tokens(message)
        
        assert token_count > 0
        assert isinstance(token_count, int)
    
    def test_count_message_tokens_with_tool_calls(self):
        """Test counting tokens with tool calls."""
        counter = TokenCounter()
        
        message = {
            "role": "assistant",
            "content": "I'll help you with that.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"a": 1, "b": 2}'
                    }
                }
            ]
        }
        
        token_count = counter.count_message_tokens(message)
        
        assert token_count > 0
        # Should be more than just the content due to tool call overhead
        content_only_count = counter._estimate_text_tokens(message["content"])
        assert token_count > content_only_count
    
    def test_count_messages_tokens(self, sample_messages):
        """Test counting tokens in multiple messages."""
        counter = TokenCounter()
        
        total_tokens = counter.count_messages_tokens(sample_messages)
        
        assert total_tokens > 0
        assert isinstance(total_tokens, int)
        
        # Should be greater than sum of individual messages due to conversation overhead
        individual_sum = sum(counter.count_message_tokens(msg) for msg in sample_messages)
        assert total_tokens >= individual_sum
    
    def test_count_text_tokens(self):
        """Test counting tokens in text."""
        counter = TokenCounter()
        
        text = "This is a test message for token counting."
        token_count = counter.count_text_tokens(text)
        
        assert token_count > 0
        assert isinstance(token_count, int)
    
    def test_estimate_text_tokens_empty(self):
        """Test token estimation with empty text."""
        counter = TokenCounter()
        
        assert counter._estimate_text_tokens("") == 0
        assert counter._estimate_text_tokens(None) == 0
    
    def test_estimate_text_tokens_code_content(self):
        """Test token estimation for code content."""
        counter = TokenCounter()
        
        code_text = """
        def hello_world():
            print("Hello, world!")
            return True
        """
        
        regular_text = "This is just regular text with the same length as code."
        
        code_tokens = counter._estimate_text_tokens(code_text)
        regular_tokens = counter._estimate_text_tokens(regular_text)
        
        # Code should have more tokens due to multiplier
        assert code_tokens > regular_tokens
    
    def test_estimate_text_tokens_json_content(self):
        """Test token estimation for JSON content."""
        counter = TokenCounter()
        
        json_text = '{"key": "value", "number": 42, "array": [1, 2, 3]}'
        regular_text = "This is regular text of similar length to JSON."
        
        json_tokens = counter._estimate_text_tokens(json_text)
        regular_tokens = counter._estimate_text_tokens(regular_text)
        
        # JSON should have more tokens due to multiplier
        assert json_tokens > regular_tokens
    
    def test_is_code_content(self):
        """Test code content detection."""
        counter = TokenCounter()
        
        code_examples = [
            "def function():",
            "class MyClass:",
            "import os",
            "console.log('hello')",
            "if __name__ == '__main__':",
            "    indented code"
        ]
        
        non_code_examples = [
            "This is regular text",
            "No code here",
            "Just a sentence"
        ]
        
        for code in code_examples:
            assert counter._is_code_content(code) == True
        
        for text in non_code_examples:
            assert counter._is_code_content(text) == False
    
    def test_is_json_content(self):
        """Test JSON content detection."""
        counter = TokenCounter()
        
        json_examples = [
            '{"key": "value"}',
            '[1, 2, 3]',
            '{"nested": {"key": "value"}}'
        ]
        
        non_json_examples = [
            "Not JSON",
            "{incomplete json",
            "array without brackets"
        ]
        
        for json_text in json_examples:
            assert counter._is_json_content(json_text) == True
        
        for text in non_json_examples:
            assert counter._is_json_content(text) == False
    
    def test_get_message_overhead(self):
        """Test message overhead calculation."""
        counter = TokenCounter()
        
        overhead = counter._get_message_overhead()
        
        assert overhead > 0
        assert isinstance(overhead, int)
    
    def test_get_conversation_overhead(self):
        """Test conversation overhead calculation."""
        counter = TokenCounter()
        
        # Test with different message counts
        overhead_5 = counter._get_conversation_overhead(5)
        overhead_20 = counter._get_conversation_overhead(20)
        
        assert overhead_5 > 0
        assert overhead_20 > 0
        assert overhead_20 <= 10  # Should be capped at 10
    
    def test_estimate_completion_tokens(self):
        """Test completion token estimation."""
        counter = TokenCounter()
        
        # With max_tokens specified
        estimated = counter.estimate_completion_tokens(max_tokens=1000)
        assert estimated <= 1000
        assert estimated > 0
        
        # Without max_tokens
        estimated_default = counter.estimate_completion_tokens()
        assert estimated_default == 500  # Default value
    
    def test_check_context_limit(self, sample_messages):
        """Test context limit checking."""
        counter = TokenCounter()
        
        fits, current_tokens, available_tokens = counter.check_context_limit(
            sample_messages, 
            max_context_tokens=4000,
            max_completion_tokens=1000
        )
        
        assert isinstance(fits, bool)
        assert isinstance(current_tokens, int)
        assert isinstance(available_tokens, int)
        assert current_tokens > 0
        assert available_tokens == 3500  # 4000 - 500 (default completion estimate)
    
    def test_get_model_limits(self):
        """Test getting model token limits."""
        # Test known model
        counter = TokenCounter("gpt-4")
        limits = counter.get_model_limits()
        
        assert "context" in limits
        assert "max_tokens" in limits
        assert limits["context"] == 8192
        assert limits["max_tokens"] == 4096
        
        # Test unknown model (should return defaults)
        counter = TokenCounter("unknown-model")
        limits = counter.get_model_limits()
        
        assert limits["context"] == 4096
        assert limits["max_tokens"] == 1000
    
    def test_update_model(self):
        """Test updating the model."""
        counter = TokenCounter("gpt-4")
        
        counter.update_model("gpt-3.5-turbo")
        
        assert counter.model_name == "gpt-3.5-turbo"
    
    def test_string_representation(self):
        """Test string representation."""
        counter = TokenCounter("gpt-4")
        
        string_repr = str(counter)
        
        assert "TokenCounter" in string_repr
        assert "gpt-4" in string_repr
    
    def test_different_model_ratios(self):
        """Test different character-per-token ratios for different models."""
        gpt4_counter = TokenCounter("gpt-4")
        claude_counter = TokenCounter("claude")
        
        test_text = "This is a test message for comparing token counts."
        
        gpt4_tokens = gpt4_counter._estimate_text_tokens(test_text)
        claude_tokens = claude_counter._estimate_text_tokens(test_text)
        
        # Claude should have fewer tokens due to higher char/token ratio
        assert claude_tokens < gpt4_tokens
    
    def test_count_message_tokens_error_handling(self):
        """Test error handling in message token counting."""
        counter = TokenCounter()
        
        # Test with invalid message format
        with pytest.raises(TokenCountError):
            # Mock the _estimate_text_tokens to raise an exception
            counter._estimate_text_tokens = lambda x: 1/0
            counter.count_message_tokens({"role": "user", "content": "test"})
    
    def test_count_messages_tokens_error_handling(self):
        """Test error handling in messages token counting."""
        counter = TokenCounter()
        
        # Mock count_message_tokens to raise an exception
        original_method = counter.count_message_tokens
        counter.count_message_tokens = lambda x: 1/0
        
        with pytest.raises(TokenCountError):
            counter.count_messages_tokens([{"role": "user", "content": "test"}])
        
        # Restore original method
        counter.count_message_tokens = original_method
    
    def test_check_context_limit_error_handling(self, sample_messages):
        """Test error handling in context limit checking."""
        counter = TokenCounter()
        
        # Mock count_messages_tokens to raise an exception
        original_method = counter.count_messages_tokens
        counter.count_messages_tokens = lambda x: 1/0
        
        with pytest.raises(TokenCountError):
            counter.check_context_limit(sample_messages, 4000)
        
        # Restore original method
        counter.count_messages_tokens = original_method