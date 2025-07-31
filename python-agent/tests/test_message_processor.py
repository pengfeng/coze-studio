"""Tests for message processing."""

import pytest
from llm_agent.core.message_processor import MessageProcessor
from llm_agent.events.agent_events import ToolCall, ToolResult


class TestMessageProcessor:
    """Test message processing functionality."""
    
    def test_initialization(self):
        """Test processor initialization."""
        processor = MessageProcessor()
        assert processor is not None
    
    def test_process_user_message(self):
        """Test processing user message."""
        processor = MessageProcessor()
        
        result = processor.process_user_message(
            content="Hello world!",
            metadata={"timestamp": "2024-01-01"}
        )
        
        assert result["role"] == "user"
        assert result["content"] == "Hello world!"
        assert "timestamp" in result
    
    def test_process_assistant_message(self):
        """Test processing assistant message."""
        processor = MessageProcessor()
        
        result = processor.process_assistant_message(
            content="Hi there!",
            tool_calls=None
        )
        
        assert result["role"] == "assistant"
        assert result["content"] == "Hi there!"
        assert "timestamp" in result
    
    def test_process_assistant_message_with_tool_calls(self):
        """Test processing assistant message with tool calls."""
        processor = MessageProcessor()
        
        tool_calls = [
            ToolCall(id="call_1", name="calculator", arguments={"a": 1, "b": 2})
        ]
        
        result = processor.process_assistant_message(
            content="Let me calculate that.",
            tool_calls=tool_calls
        )
        
        assert result["role"] == "assistant"
        assert result["content"] == "Let me calculate that."
        assert "tool_calls" in result
        assert len(result["tool_calls"]) == 1
    
    def test_process_tool_result(self):
        """Test processing tool result."""
        processor = MessageProcessor()
        
        tool_result = ToolResult(
            tool_call_id="call_1",
            name="calculator",
            result={"result": 3, "success": True}
        )
        
        result = processor.process_tool_result(tool_result)
        
        assert result["role"] == "tool"
        assert result["tool_call_id"] == "call_1"
        assert result["name"] == "calculator"
        assert "timestamp" in result
    
    def test_process_system_message(self):
        """Test processing system message."""
        processor = MessageProcessor()
        
        result = processor.process_system_message("You are a helpful assistant.")
        
        assert result["role"] == "system"
        assert result["content"] == "You are a helpful assistant."
        assert "timestamp" in result
    
    def test_format_message_for_display(self):
        """Test formatting message for display."""
        processor = MessageProcessor()
        
        message = {
            "role": "user",
            "content": "Hello!",
            "timestamp": "2024-01-01T12:00:00"
        }
        
        formatted = processor.format_message_for_display(message)
        
        assert "User:" in formatted
        assert "Hello!" in formatted
    
    def test_format_assistant_message_with_tool_calls(self):
        """Test formatting assistant message with tool calls."""
        processor = MessageProcessor()
        
        message = {
            "role": "assistant",
            "content": "Let me help you.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"a": 1, "b": 2}'
                    }
                }
            ]
        }
        
        formatted = processor.format_message_for_display(message)
        
        assert "Assistant:" in formatted
        assert "Let me help you." in formatted
        assert "calculator" in formatted
    
    def test_extract_content(self):
        """Test extracting content from various message formats."""
        processor = MessageProcessor()
        
        # String content
        assert processor.extract_content("Hello") == "Hello"
        
        # Dict with content
        assert processor.extract_content({"content": "Hello"}) == "Hello"
        
        # List of content parts
        content_parts = [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world!"}
        ]
        assert processor.extract_content(content_parts) == "Hello world!"
    
    def test_validate_message_format(self):
        """Test message format validation."""
        processor = MessageProcessor()
        
        # Valid message
        valid_message = {"role": "user", "content": "Hello"}
        assert processor.validate_message_format(valid_message) == True
        
        # Missing role
        invalid_message = {"content": "Hello"}
        assert processor.validate_message_format(invalid_message) == False
        
        # Invalid role
        invalid_role = {"role": "invalid", "content": "Hello"}
        assert processor.validate_message_format(invalid_role) == False
    
    def test_clean_message_content(self):
        """Test cleaning message content."""
        processor = MessageProcessor()
        
        # Test whitespace cleanup
        messy_content = "  Hello   world!  \n\n  "
        cleaned = processor.clean_message_content(messy_content)
        assert cleaned == "Hello world!"
        
        # Test empty content
        assert processor.clean_message_content("") == ""
        assert processor.clean_message_content(None) == ""
    
    def test_add_metadata(self):
        """Test adding metadata to messages."""
        processor = MessageProcessor()
        
        message = {"role": "user", "content": "Hello"}
        metadata = {"source": "test", "priority": "high"}
        
        result = processor.add_metadata(message, metadata)
        
        assert result["source"] == "test"
        assert result["priority"] == "high"
        assert "timestamp" in result
    
    def test_merge_consecutive_messages(self):
        """Test merging consecutive messages from same role."""
        processor = MessageProcessor()
        
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I'm good!"},
            {"role": "assistant", "content": "Thanks for asking."}
        ]
        
        merged = processor.merge_consecutive_messages(messages)
        
        assert len(merged) == 2
        assert merged[0]["role"] == "user"
        assert "Hello" in merged[0]["content"] and "How are you?" in merged[0]["content"]
        assert merged[1]["role"] == "assistant"
        assert "I'm good!" in merged[1]["content"] and "Thanks for asking." in merged[1]["content"]