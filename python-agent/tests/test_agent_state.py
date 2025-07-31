"""Tests for agent state management."""

import pytest
from llm_agent.core.agent_state import ConversationContext
from llm_agent.events.agent_events import ToolCall, ToolResult


class TestConversationContext:
    """Test conversation context management."""
    
    def test_initialization(self):
        """Test context initialization."""
        context = ConversationContext()
        assert len(context.messages) == 0
        assert context.turn_count == 0
    
    def test_set_system_prompt(self):
        """Test setting system prompt."""
        context = ConversationContext()
        system_prompt = "You are a helpful assistant."
        
        context.set_system_prompt(system_prompt)
        
        assert len(context.messages) == 1
        assert context.messages[0]["role"] == "system"
        assert context.messages[0]["content"] == system_prompt
    
    def test_add_user_message(self):
        """Test adding user message."""
        context = ConversationContext()
        user_message = "Hello!"
        
        context.add_user_message(user_message)
        
        assert len(context.messages) == 1
        assert context.messages[0]["role"] == "user"
        assert context.messages[0]["content"] == user_message
        assert context.turn_count == 1
    
    def test_add_assistant_message(self):
        """Test adding assistant message."""
        context = ConversationContext()
        assistant_message = "Hi there!"
        
        context.add_assistant_message(assistant_message)
        
        assert len(context.messages) == 1
        assert context.messages[0]["role"] == "assistant"
        assert context.messages[0]["content"] == assistant_message
    
    def test_add_tool_result(self):
        """Test adding tool result."""
        context = ConversationContext()
        
        # Add a tool call first (would normally come from LLM)
        context.add_assistant_message("")  # Empty message with tool calls would be added by runner
        
        context.add_tool_result(
            tool_call_id="call_1",
            name="calculator",
            result={"result": 4, "success": True}
        )
        
        assert len(context.messages) == 2
        assert context.messages[1]["role"] == "tool"
        assert context.messages[1]["tool_call_id"] == "call_1"
        assert context.messages[1]["name"] == "calculator"
    
    def test_get_messages_for_llm(self):
        """Test getting messages formatted for LLM."""
        context = ConversationContext()
        
        context.set_system_prompt("System prompt")
        context.add_user_message("User message")
        context.add_assistant_message("Assistant message")
        
        messages = context.get_messages_for_llm()
        
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user" 
        assert messages[2]["role"] == "assistant"
    
    def test_to_dict(self):
        """Test serialization to dictionary."""
        context = ConversationContext()
        context.add_user_message("Test message")
        
        data = context.to_dict()
        
        assert "messages" in data
        assert "turn_count" in data
        assert "created_at" in data
        assert len(data["messages"]) == 1
        assert data["turn_count"] == 1
    
    def test_from_dict(self):
        """Test deserialization from dictionary."""
        original_context = ConversationContext()
        original_context.add_user_message("Test message")
        
        data = original_context.to_dict()
        new_context = ConversationContext.from_dict(data)
        
        assert len(new_context.messages) == 1
        assert new_context.messages[0]["content"] == "Test message"
        assert new_context.turn_count == 1
    
    def test_clear_conversation(self):
        """Test clearing conversation history."""
        context = ConversationContext()
        context.set_system_prompt("System prompt")
        context.add_user_message("User message")
        context.add_assistant_message("Assistant message")
        
        context.clear_conversation()
        
        # Should keep system prompt but clear everything else
        assert len(context.messages) == 1
        assert context.messages[0]["role"] == "system"
        assert context.turn_count == 0
    
    def test_get_last_user_message(self):
        """Test getting last user message."""
        context = ConversationContext()
        context.add_user_message("First message")
        context.add_assistant_message("Response")
        context.add_user_message("Second message")
        
        last_message = context.get_last_user_message()
        
        assert last_message is not None
        assert last_message["content"] == "Second message"
    
    def test_get_last_user_message_empty(self):
        """Test getting last user message when none exists."""
        context = ConversationContext()
        
        last_message = context.get_last_user_message()
        
        assert last_message is None
    
    def test_message_count_by_role(self):
        """Test counting messages by role."""
        context = ConversationContext()
        context.set_system_prompt("System")
        context.add_user_message("User 1")
        context.add_assistant_message("Assistant 1")
        context.add_user_message("User 2") 
        context.add_assistant_message("Assistant 2")
        
        counts = context.get_message_count_by_role()
        
        assert counts["system"] == 1
        assert counts["user"] == 2
        assert counts["assistant"] == 2
        assert counts.get("tool", 0) == 0
    
    def test_update_last_assistant_message(self):
        """Test updating the last assistant message."""
        context = ConversationContext()
        context.add_assistant_message("Original message")
        
        context.update_last_assistant_message("Updated message")
        
        assert len(context.messages) == 1
        assert context.messages[0]["content"] == "Updated message"
    
    def test_update_last_assistant_message_no_message(self):
        """Test updating last assistant message when none exists."""
        context = ConversationContext()
        
        # Should not raise error, just do nothing
        context.update_last_assistant_message("New message")
        
        assert len(context.messages) == 0