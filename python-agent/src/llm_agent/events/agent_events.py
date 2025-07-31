"""Agent event types and data structures."""

from enum import Enum
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime


class EventType(Enum):
    """Types of events that can occur during agent execution."""
    
    FUNCTION_CALL = "function_call"
    TOOL_RESPONSE = "tool_response"
    MODEL_ANSWER = "model_answer"
    KNOWLEDGE = "knowledge"
    INTERRUPT = "interrupt"
    ERROR = "error"
    STREAM_DELTA = "stream_delta"
    CONTEXT_UPDATE = "context_update"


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


@dataclass
class ToolResult:
    """Represents the result of a tool execution."""
    
    tool_call_id: str
    content: str
    success: bool
    metadata: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "tool_call_id": self.tool_call_id,
            "content": self.content,
            "success": self.success,
            "metadata": self.metadata,
            "error": self.error
        }


@dataclass
class Document:
    """Represents a knowledge document."""
    
    content: str
    metadata: Dict[str, Any]
    relevance_score: float
    source: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "content": self.content,
            "metadata": self.metadata,
            "relevance_score": self.relevance_score,
            "source": self.source
        }


@dataclass
class AgentEvent:
    """Represents an event during agent execution."""
    
    event_type: EventType
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_results: Optional[List[ToolResult]] = None
    knowledge: Optional[List[Document]] = None
    metadata: Optional[Dict[str, Any]] = None
    timestamp: Optional[datetime] = None
    
    def __post_init__(self) -> None:
        """Set timestamp if not provided."""
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "event_type": self.event_type.value,
            "content": self.content,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls] if self.tool_calls else None,
            "tool_results": [tr.to_dict() for tr in self.tool_results] if self.tool_results else None,
            "knowledge": [doc.to_dict() for doc in self.knowledge] if self.knowledge else None,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None
        }
    
    @classmethod
    def function_call(
        cls, 
        tool_calls: List[ToolCall], 
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentEvent":
        """Create a function call event."""
        return cls(
            event_type=EventType.FUNCTION_CALL,
            tool_calls=tool_calls,
            metadata=metadata
        )
    
    @classmethod
    def tool_response(
        cls, 
        tool_results: List[ToolResult], 
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentEvent":
        """Create a tool response event."""
        return cls(
            event_type=EventType.TOOL_RESPONSE,
            tool_results=tool_results,
            metadata=metadata
        )
    
    @classmethod
    def model_answer(
        cls, 
        content: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentEvent":
        """Create a model answer event."""
        return cls(
            event_type=EventType.MODEL_ANSWER,
            content=content,
            metadata=metadata
        )
    
    @classmethod
    def knowledge_retrieval(
        cls, 
        knowledge: List[Document], 
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentEvent":
        """Create a knowledge retrieval event."""
        return cls(
            event_type=EventType.KNOWLEDGE,
            knowledge=knowledge,
            metadata=metadata
        )
    
    @classmethod
    def stream_delta(
        cls, 
        content: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentEvent":
        """Create a streaming delta event."""
        return cls(
            event_type=EventType.STREAM_DELTA,
            content=content,
            metadata=metadata
        )
    
    @classmethod
    def error(
        cls, 
        content: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> "AgentEvent":
        """Create an error event."""
        return cls(
            event_type=EventType.ERROR,
            content=content,
            metadata=metadata
        )