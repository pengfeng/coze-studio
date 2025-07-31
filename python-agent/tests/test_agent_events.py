"""Tests for agent event system."""

import pytest
from datetime import datetime
from llm_agent.events.agent_events import (
    EventType, AgentEvent, ToolCall, ToolResult, Document
)


class TestEventType:
    """Test EventType enum."""
    
    def test_event_types_exist(self):
        """Test that all expected event types exist."""
        expected_types = [
            "CONVERSATION_START",
            "CONVERSATION_COMPLETE", 
            "LLM_REQUEST_START",
            "RESPONSE_CHUNK",
            "RESPONSE_COMPLETE",
            "TOOL_CALLS_GENERATED",
            "TOOL_EXECUTION_START",
            "TOOL_EXECUTION_COMPLETE",
            "TOOL_EXECUTION_FAILED",
            "TOOL_VALIDATION_FAILED",
            "CONTEXT_TRUNCATED",
            "ERROR"
        ]
        
        for event_type in expected_types:
            assert hasattr(EventType, event_type)
    
    def test_event_type_values(self):
        """Test event type string values."""
        assert EventType.CONVERSATION_START.value == "conversation_start"
        assert EventType.ERROR.value == "error"
        assert EventType.TOOL_EXECUTION_START.value == "tool_execution_start"


class TestToolCall:
    """Test ToolCall dataclass."""
    
    def test_initialization(self):
        """Test ToolCall initialization."""
        tool_call = ToolCall(
            id="call_123",
            name="calculator",
            arguments={"a": 1, "b": 2}
        )
        
        assert tool_call.id == "call_123"
        assert tool_call.name == "calculator"
        assert tool_call.arguments == {"a": 1, "b": 2}
    
    def test_to_dict(self):
        """Test ToolCall serialization."""
        tool_call = ToolCall(
            id="call_123",
            name="calculator", 
            arguments={"a": 1, "b": 2}
        )
        
        data = tool_call.to_dict()
        
        assert data["id"] == "call_123"
        assert data["name"] == "calculator"
        assert data["arguments"] == {"a": 1, "b": 2}
    
    def test_from_dict(self):
        """Test ToolCall deserialization."""
        data = {
            "id": "call_123",
            "name": "calculator",
            "arguments": {"a": 1, "b": 2}
        }
        
        tool_call = ToolCall.from_dict(data)
        
        assert tool_call.id == "call_123"
        assert tool_call.name == "calculator"
        assert tool_call.arguments == {"a": 1, "b": 2}
    
    def test_from_openai_format(self):
        """Test creating ToolCall from OpenAI API format."""
        openai_data = {
            "id": "call_123",
            "type": "function",
            "function": {
                "name": "calculator",
                "arguments": '{"a": 1, "b": 2}'
            }
        }
        
        tool_call = ToolCall.from_openai_format(openai_data)
        
        assert tool_call.id == "call_123"
        assert tool_call.name == "calculator"
        assert tool_call.arguments == {"a": 1, "b": 2}
    
    def test_from_openai_format_invalid_json(self):
        """Test handling invalid JSON in OpenAI format."""
        openai_data = {
            "id": "call_123",
            "type": "function",
            "function": {
                "name": "calculator",
                "arguments": 'invalid json {'
            }
        }
        
        tool_call = ToolCall.from_openai_format(openai_data)
        
        assert tool_call.id == "call_123"
        assert tool_call.name == "calculator"
        assert tool_call.arguments == {}
    
    def test_string_representation(self):
        """Test string representation."""
        tool_call = ToolCall("call_123", "calculator", {"a": 1})
        
        string_repr = str(tool_call)
        
        assert "ToolCall" in string_repr
        assert "calculator" in string_repr
        assert "call_123" in string_repr


class TestToolResult:
    """Test ToolResult dataclass."""
    
    def test_initialization(self):
        """Test ToolResult initialization."""
        result = ToolResult(
            tool_call_id="call_123",
            name="calculator",
            result={"value": 3, "success": True}
        )
        
        assert result.tool_call_id == "call_123"
        assert result.name == "calculator"
        assert result.result == {"value": 3, "success": True}
    
    def test_to_dict(self):
        """Test ToolResult serialization."""
        result = ToolResult(
            tool_call_id="call_123",
            name="calculator",
            result={"value": 3}
        )
        
        data = result.to_dict()
        
        assert data["tool_call_id"] == "call_123"
        assert data["name"] == "calculator"
        assert data["result"] == {"value": 3}
    
    def test_from_dict(self):
        """Test ToolResult deserialization."""
        data = {
            "tool_call_id": "call_123",
            "name": "calculator",
            "result": {"value": 3}
        }
        
        result = ToolResult.from_dict(data)
        
        assert result.tool_call_id == "call_123"
        assert result.name == "calculator"
        assert result.result == {"value": 3}
    
    def test_is_success(self):
        """Test success checking."""
        # Successful result
        success_result = ToolResult(
            "call_1", "tool", {"success": True, "value": 42}
        )
        assert success_result.is_success() == True
        
        # Failed result
        failed_result = ToolResult(
            "call_1", "tool", {"success": False, "error": "Failed"}
        )
        assert failed_result.is_success() == False
        
        # No success field (default to True)
        no_success_field = ToolResult(
            "call_1", "tool", {"value": 42}
        )
        assert no_success_field.is_success() == True
    
    def test_get_error(self):
        """Test error extraction."""
        # Result with error
        error_result = ToolResult(
            "call_1", "tool", {"success": False, "error": "Something went wrong"}
        )
        assert error_result.get_error() == "Something went wrong"
        
        # Result without error
        success_result = ToolResult(
            "call_1", "tool", {"success": True, "value": 42}
        )
        assert success_result.get_error() is None
    
    def test_string_representation(self):
        """Test string representation."""
        result = ToolResult("call_123", "calculator", {"value": 3})
        
        string_repr = str(result)
        
        assert "ToolResult" in string_repr
        assert "calculator" in string_repr
        assert "call_123" in string_repr


class TestDocument:
    """Test Document dataclass."""
    
    def test_initialization(self):
        """Test Document initialization."""
        doc = Document(
            id="doc_123",
            title="Test Document",
            content="This is test content",
            metadata={"source": "test"}
        )
        
        assert doc.id == "doc_123"
        assert doc.title == "Test Document"
        assert doc.content == "This is test content"
        assert doc.metadata == {"source": "test"}
    
    def test_initialization_minimal(self):
        """Test Document with minimal required fields."""
        doc = Document(
            id="doc_123",
            title="Test",
            content="Content"
        )
        
        assert doc.metadata == {}
    
    def test_to_dict(self):
        """Test Document serialization."""
        doc = Document("doc_123", "Title", "Content", {"key": "value"})
        
        data = doc.to_dict()
        
        assert data["id"] == "doc_123"
        assert data["title"] == "Title"
        assert data["content"] == "Content"
        assert data["metadata"] == {"key": "value"}
    
    def test_from_dict(self):
        """Test Document deserialization."""
        data = {
            "id": "doc_123",
            "title": "Title",
            "content": "Content",
            "metadata": {"key": "value"}
        }
        
        doc = Document.from_dict(data)
        
        assert doc.id == "doc_123"
        assert doc.title == "Title"
        assert doc.content == "Content"
        assert doc.metadata == {"key": "value"}
    
    def test_get_preview(self):
        """Test content preview generation."""
        # Short content
        short_doc = Document("1", "Title", "Short content")
        assert short_doc.get_preview() == "Short content"
        
        # Long content
        long_content = "This is a very long document content " * 20
        long_doc = Document("1", "Title", long_content)
        preview = long_doc.get_preview(max_length=50)
        
        assert len(preview) <= 53  # 50 + "..."
        assert preview.endswith("...")
    
    def test_string_representation(self):
        """Test string representation."""
        doc = Document("doc_123", "Test Title", "Content")
        
        string_repr = str(doc)
        
        assert "Document" in string_repr
        assert "Test Title" in string_repr
        assert "doc_123" in string_repr


class TestAgentEvent:
    """Test AgentEvent dataclass."""
    
    def test_initialization(self):
        """Test AgentEvent initialization."""
        event = AgentEvent(
            type=EventType.CONVERSATION_START,
            data={"user_message": "Hello"}
        )
        
        assert event.type == EventType.CONVERSATION_START
        assert event.data == {"user_message": "Hello"}
        assert isinstance(event.timestamp, datetime)
    
    def test_initialization_with_timestamp(self):
        """Test initialization with custom timestamp."""
        custom_time = datetime.now()
        event = AgentEvent(
            type=EventType.ERROR,
            data={"error": "Test error"},
            timestamp=custom_time
        )
        
        assert event.timestamp == custom_time
    
    def test_to_dict(self):
        """Test AgentEvent serialization."""
        event = AgentEvent(
            type=EventType.RESPONSE_CHUNK,
            data={"content": "Hello"}
        )
        
        data = event.to_dict()
        
        assert data["type"] == "response_chunk"
        assert data["data"] == {"content": "Hello"}
        assert "timestamp" in data
    
    def test_from_dict(self):
        """Test AgentEvent deserialization."""
        timestamp_str = "2024-01-01T12:00:00"
        data = {
            "type": "conversation_start",
            "data": {"message": "test"},
            "timestamp": timestamp_str
        }
        
        event = AgentEvent.from_dict(data)
        
        assert event.type == EventType.CONVERSATION_START
        assert event.data == {"message": "test"}
        assert event.timestamp.isoformat().startswith("2024-01-01T12:00:00")
    
    def test_is_error(self):
        """Test error event checking."""
        error_event = AgentEvent(EventType.ERROR, {"error": "Test"})
        normal_event = AgentEvent(EventType.RESPONSE_CHUNK, {"content": "Hi"})
        
        assert error_event.is_error() == True
        assert normal_event.is_error() == False
    
    def test_is_final(self):
        """Test final event checking."""
        final_events = [
            AgentEvent(EventType.CONVERSATION_COMPLETE, {}),
            AgentEvent(EventType.RESPONSE_COMPLETE, {}),
            AgentEvent(EventType.ERROR, {})
        ]
        
        non_final_event = AgentEvent(EventType.RESPONSE_CHUNK, {})
        
        for event in final_events:
            assert event.is_final() == True
        
        assert non_final_event.is_final() == False
    
    def test_string_representation(self):
        """Test string representation."""
        event = AgentEvent(EventType.TOOL_EXECUTION_START, {"tool": "calculator"})
        
        string_repr = str(event)
        
        assert "AgentEvent" in string_repr
        assert "tool_execution_start" in string_repr
    
    def test_event_with_tool_call_data(self):
        """Test event containing ToolCall data."""
        tool_call = ToolCall("call_1", "calculator", {"a": 1, "b": 2})
        event = AgentEvent(
            type=EventType.TOOL_EXECUTION_START,
            data={"tool_call": tool_call}
        )
        
        assert event.data["tool_call"] == tool_call
    
    def test_event_with_tool_result_data(self):
        """Test event containing ToolResult data."""
        tool_result = ToolResult("call_1", "calculator", {"result": 3})
        event = AgentEvent(
            type=EventType.TOOL_EXECUTION_COMPLETE,
            data={"tool_result": tool_result}
        )
        
        assert event.data["tool_result"] == tool_result