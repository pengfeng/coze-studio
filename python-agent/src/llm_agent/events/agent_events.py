"""Agent event types and data structures."""

from enum import Enum
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime


class EventType(Enum):
    """Types of events that can occur during agent execution."""
    
    # Legacy event types
    FUNCTION_CALL = "function_call"
    TOOL_RESPONSE = "tool_response"
    MODEL_ANSWER = "model_answer"
    KNOWLEDGE = "knowledge"
    INTERRUPT = "interrupt"
    ERROR = "error"
    STREAM_DELTA = "stream_delta"
    CONTEXT_UPDATE = "context_update"
    
    # Expected event types from tests
    CONVERSATION_START = "conversation_start"
    CONVERSATION_COMPLETE = "conversation_complete"
    LLM_REQUEST_START = "llm_request_start"
    RESPONSE_CHUNK = "response_chunk"
    RESPONSE_COMPLETE = "response_complete"
    TOOL_CALLS_GENERATED = "tool_calls_generated"
    TOOL_EXECUTION_START = "tool_execution_start"
    TOOL_EXECUTION_COMPLETE = "tool_execution_complete"
    TOOL_EXECUTION_FAILED = "tool_execution_failed"
    TOOL_VALIDATION_FAILED = "tool_validation_failed"
    CONTEXT_TRUNCATED = "context_truncated"


@dataclass
class ToolCall:
    """Represents a tool call from the LLM."""
    
    id: str
    name: str
    arguments: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolCall":
        """Create ToolCall from dictionary."""
        return cls(
            id=data["id"],
            name=data["name"],
            arguments=data["arguments"]
        )
    
    @classmethod
    def from_openai_format(cls, data: Dict[str, Any]) -> "ToolCall":
        """Create ToolCall from OpenAI API format."""
        import json
        
        function_data = data["function"]
        
        # Parse arguments JSON string
        try:
            arguments = json.loads(function_data["arguments"])
        except json.JSONDecodeError:
            arguments = {}
        
        return cls(
            id=data["id"],
            name=function_data["name"],
            arguments=arguments
        )


@dataclass
class ToolResult:
    """Represents the result of a tool execution."""
    
    tool_call_id: str
    name: str
    result: Dict[str, Any]
    success: bool = True
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "result": self.result,
            "success": self.success,
            "error": self.error,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolResult":
        """Create ToolResult from dictionary."""
        return cls(
            tool_call_id=data["tool_call_id"],
            name=data["name"],
            result=data["result"],
            success=data.get("success", True),
            error=data.get("error"),
            metadata=data.get("metadata")
        )
    
    def is_success(self) -> bool:
        """Check if the tool execution was successful."""
        # Check both the success field and the result dict
        if not self.success:
            return False
        
        # Also check if result dict has success field
        if isinstance(self.result, dict) and "success" in self.result:
            return bool(self.result["success"])
        
        return self.success
    
    def get_error(self) -> Optional[str]:
        """Get the error message if any."""
        # First check the error field
        if self.error:
            return self.error
        
        # Also check if result dict has error field
        if isinstance(self.result, dict) and "error" in self.result:
            return self.result["error"]
        
        return None


@dataclass
class Document:
    """Represents a knowledge document."""
    
    id: str
    title: str
    content: str
    metadata: Optional[Dict[str, Any]] = None
    relevance_score: Optional[float] = None
    source: Optional[str] = None
    
    def __post_init__(self):
        """Initialize default values."""
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "metadata": self.metadata,
            "relevance_score": self.relevance_score,
            "source": self.source
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """Create Document from dictionary."""
        return cls(
            id=data["id"],
            title=data["title"],
            content=data["content"],
            metadata=data.get("metadata"),
            relevance_score=data.get("relevance_score"),
            source=data.get("source")
        )
    
    def get_preview(self, max_length: int = 100) -> str:
        """Get a preview of the document content."""
        if len(self.content) <= max_length:
            return self.content
        return self.content[:max_length] + "..."


@dataclass
class AgentEvent:
    """Represents an event during agent execution."""
    
    type: EventType
    data: Dict[str, Any]
    timestamp: Optional[datetime] = None
    
    def __post_init__(self):
        """Initialize default values."""
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "type": self.type.value,
            "data": self.data,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentEvent":
        """Create AgentEvent from dictionary."""
        event_type = EventType(data["type"])
        timestamp = None
        if data.get("timestamp"):
            timestamp = datetime.fromisoformat(data["timestamp"])
        
        return cls(
            type=event_type,
            data=data["data"],
            timestamp=timestamp
        )
    
    def is_error(self) -> bool:
        """Check if this is an error event."""
        return self.type == EventType.ERROR
    
    def is_final(self) -> bool:
        """Check if this is a final event that ends conversation flow."""
        final_types = {
            EventType.CONVERSATION_COMPLETE,
            EventType.RESPONSE_COMPLETE,
            EventType.ERROR
        }
        return self.type in final_types