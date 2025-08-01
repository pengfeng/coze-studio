"""Agent state management for conversation context and history."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict

from llm_agent.events.agent_events import AgentEvent, ToolCall
from llm_agent.utils.exceptions import AgentError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Message:
    """Represents a conversation message."""
    
    role: str  # "user", "assistant", "system", "tool"
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary format."""
        result = {
            "role": self.role,
            "content": self.content,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat()
        }
        
        if self.tool_calls:
            result["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        
        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id
            
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Create message from dictionary."""
        tool_calls = None
        if data.get("tool_calls"):
            tool_calls = [
                ToolCall(
                    id=tc["id"],
                    name=tc["name"], 
                    arguments=tc["arguments"]
                )
                for tc in data["tool_calls"]
            ]
        
        return cls(
            role=data["role"],
            content=data["content"],
            metadata=data.get("metadata", {}),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            tool_calls=tool_calls,
            tool_call_id=data.get("tool_call_id")
        )


class AgentState:
    """
    Manages conversation context and message history for agent execution.
    
    Provides message history management, context tracking, and basic state
    serialization for maintaining conversation continuity across sessions.
    """
    
    def __init__(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        max_messages: int = 100
    ) -> None:
        """
        Initialize agent state.
        
        Args:
            session_id: Optional session identifier
            user_id: Optional user identifier  
            max_messages: Maximum number of messages to keep in history
        """
        self.session_id = session_id or f"session_{datetime.utcnow().isoformat()}"
        self.user_id = user_id
        self.max_messages = max_messages
        
        self._messages: List[Message] = []
        self.current_tool_calls: Dict[str, ToolCall] = {}
        self.execution_history: List[AgentEvent] = []
        self.context_variables: Dict[str, Any] = {}
        self.metadata: Dict[str, Any] = {}
        
        # For ConversationContext compatibility
        self.turn_count = 0
        
        self._created_at = datetime.utcnow()
        self._updated_at = datetime.utcnow()
        
        logger.debug(f"Initialized AgentState for session {self.session_id}")
    
    def add_message(
        self, 
        role: str, 
        content: str, 
        metadata: Optional[Dict[str, Any]] = None,
        tool_calls: Optional[List[ToolCall]] = None,
        tool_call_id: Optional[str] = None
    ) -> None:
        """
        Add a message to the conversation history.
        
        Args:
            role: Message role (user, assistant, system, tool)
            content: Message content
            metadata: Optional message metadata
            tool_calls: Optional tool calls for assistant messages
            tool_call_id: Optional tool call ID for tool messages
        """
        message = Message(
            role=role,
            content=content,
            metadata=metadata or {},
            tool_calls=tool_calls,
            tool_call_id=tool_call_id
        )
        
        self._messages.append(message)
        self._updated_at = datetime.utcnow()
        
        # Trim messages if we exceed max_messages
        if len(self._messages) > self.max_messages:
            # Keep system messages and trim from the middle
            system_messages = [m for m in self._messages if m.role == "system"]
            other_messages = [m for m in self._messages if m.role != "system"]
            
            if len(other_messages) > self.max_messages - len(system_messages):
                # Keep the most recent messages
                keep_count = self.max_messages - len(system_messages)
                other_messages = other_messages[-keep_count:]
            
            self._messages = system_messages + other_messages
            
        logger.debug(f"Added {role} message to state (total: {len(self._messages)})")
    
    def add_user_message(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add a user message to the conversation."""
        self.add_message("user", content, metadata)
        self.turn_count += 1
    
    def add_assistant_message(
        self, 
        content: str, 
        metadata: Optional[Dict[str, Any]] = None,
        tool_calls: Optional[List[ToolCall]] = None
    ) -> None:
        """Add an assistant message to the conversation."""
        self.add_message("assistant", content, metadata, tool_calls=tool_calls)
    
    def add_system_message(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add a system message to the conversation."""
        self.add_message("system", content, metadata)
    
    def add_tool_message(
        self, 
        content: str, 
        tool_call_id: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add a tool response message to the conversation."""
        self.add_message("tool", content, metadata, tool_call_id=tool_call_id)
    
    def set_tool_calls(self, tool_calls: List[ToolCall]) -> None:
        """Set current tool calls awaiting execution."""
        self.current_tool_calls = {tc.id: tc for tc in tool_calls}
        self._updated_at = datetime.utcnow()
        logger.debug(f"Set {len(tool_calls)} tool calls in state")
    
    def clear_tool_calls(self) -> None:
        """Clear current tool calls."""
        self.current_tool_calls.clear()
        self._updated_at = datetime.utcnow()
    
    def add_event(self, event: AgentEvent) -> None:
        """Add an execution event to the history."""
        self.execution_history.append(event)
        self._updated_at = datetime.utcnow()
        logger.debug(f"Added {event.event_type.value} event to execution history")
    
    def get_messages_for_llm(self) -> List[Dict[str, Any]]:
        """
        Get messages formatted for LLM API consumption.
        
        Returns:
            List of message dictionaries in OpenAI format
        """
        formatted_messages = []
        
        for message in self._messages:
            msg_dict = {
                "role": message.role,
                "content": message.content
            }
            
            if message.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments)
                        }
                    }
                    for tc in message.tool_calls
                ]
            
            if message.tool_call_id:
                msg_dict["tool_call_id"] = message.tool_call_id
            
            formatted_messages.append(msg_dict)
        
        return formatted_messages
    
    def update_context_variable(self, key: str, value: Any) -> None:
        """Update a context variable."""
        self.context_variables[key] = value
        self._updated_at = datetime.utcnow()
    
    def get_context_variable(self, key: str, default: Any = None) -> Any:
        """Get a context variable value."""
        return self.context_variables.get(key, default)
    
    def update_metadata(self, key: str, value: Any) -> None:
        """Update state metadata."""
        self.metadata[key] = value
        self._updated_at = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize agent state to dictionary.
        
        Returns:
            Dictionary representation of the agent state
        """
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "max_messages": self.max_messages,
            "messages": [msg.to_dict() for msg in self._messages],
            "current_tool_calls": {
                call_id: call.to_dict() 
                for call_id, call in self.current_tool_calls.items()
            },
            "execution_history": [event.to_dict() for event in self.execution_history],
            "context_variables": self.context_variables,
            "metadata": self.metadata,
            "created_at": self._created_at.isoformat(),
            "updated_at": self._updated_at.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentState":
        """
        Deserialize agent state from dictionary.
        
        Args:
            data: Dictionary representation of agent state
            
        Returns:
            AgentState instance
            
        Raises:
            AgentError: If deserialization fails
        """
        try:
            state = cls(
                session_id=data["session_id"],
                user_id=data.get("user_id"),
                max_messages=data.get("max_messages", 100)
            )
            
            # Restore messages
            for msg_data in data.get("messages", []):
                state._messages.append(Message.from_dict(msg_data))
            
            # Restore current tool calls
            for call_id, call_data in data.get("current_tool_calls", {}).items():
                state.current_tool_calls[call_id] = ToolCall(
                    id=call_data["id"],
                    name=call_data["name"],
                    arguments=call_data["arguments"]
                )
            
            # Restore execution history would require event deserialization
            # For now, skip execution history restoration
            
            state.context_variables = data.get("context_variables", {})
            state.metadata = data.get("metadata", {})
            
            if "created_at" in data:
                state._created_at = datetime.fromisoformat(data["created_at"])
            if "updated_at" in data:
                state._updated_at = datetime.fromisoformat(data["updated_at"])
            
            return state
            
        except Exception as e:
            raise AgentError(f"Failed to deserialize agent state: {e}", cause=e)
    
    def to_json(self) -> str:
        """Serialize agent state to JSON string."""
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> "AgentState":
        """Deserialize agent state from JSON string."""
        try:
            data = json.loads(json_str)
            return cls.from_dict(data)
        except json.JSONDecodeError as e:
            raise AgentError(f"Invalid JSON format: {e}", cause=e)
    
    def get_message_count(self) -> int:
        """Get the current number of messages in history."""
        return len(self._messages)
    
    def get_last_message(self) -> Optional[Message]:
        """Get the most recent message."""
        return self._messages[-1] if self._messages else None
    
    def clear_messages(self) -> None:
        """Clear all messages from history."""
        self._messages.clear()
        self._updated_at = datetime.utcnow()
        logger.debug("Cleared all messages from state")
    
    def __str__(self) -> str:
        """String representation of agent state."""
        return f"AgentState(session={self.session_id}, messages={len(self._messages)})"
    
    # ConversationContext compatibility methods
    def set_system_prompt(self, prompt: str) -> None:
        """Set system prompt (ConversationContext compatibility)."""
        self.add_system_message(prompt)
    
    def add_tool_result(self, tool_call_id: str, name: str, result: Dict[str, Any]) -> None:
        """Add tool result (ConversationContext compatibility)."""
        # Convert result to content string
        content = json.dumps(result) if isinstance(result, dict) else str(result)
        self.add_tool_message(content, tool_call_id)
    
    @property 
    def messages(self) -> List[Dict[str, Any]]:
        """Get messages in dictionary format for ConversationContext compatibility."""
        return self._get_messages_as_dicts()
    
    def _get_messages_as_dicts(self) -> List[Dict[str, Any]]:
        """Get messages in dictionary format for ConversationContext compatibility."""
        return self.get_messages_for_llm()


# Backward compatibility alias
ConversationContext = AgentState