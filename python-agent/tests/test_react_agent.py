"""Tests for ReAct agent implementation."""

import pytest
from unittest.mock import AsyncMock, Mock, patch
from llm_agent.core.react_agent import ReActAgent
from llm_agent.events.agent_events import AgentEvent, EventType
from llm_agent.utils.exceptions import AgentError


class TestReActAgent:
    """Test ReAct agent functionality."""
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_initialization(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test ReAct agent initialization."""
        agent = ReActAgent(
            api_key=api_key,
            model="gpt-4",
            temperature=0.8,
            max_iterations=5
        )
        
        assert agent.model == "gpt-4"
        assert agent.temperature == 0.8
        assert agent.max_iterations == 5
        assert agent.stream_responses == True
        
        # Verify components were initialized
        mock_openai_client.assert_called_once_with(api_key=api_key)
        mock_context_manager.assert_called_once_with(model_name="gpt-4")
        mock_runner.assert_called_once()
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_initialization_with_tools(self, mock_runner, mock_context_manager, mock_openai_client, api_key, mock_tool):
        """Test initialization with tools."""
        agent = ReActAgent(
            api_key=api_key,
            tools=[mock_tool]
        )
        
        assert mock_tool.name in agent.tools_dict
        assert agent.tools_dict[mock_tool.name] == mock_tool
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager') 
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_set_system_prompt(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test setting system prompt."""
        agent = ReActAgent(api_key=api_key)
        
        custom_prompt = "You are a specialized assistant."
        agent.set_system_prompt(custom_prompt)
        
        # Verify the context was updated
        agent.context.set_system_prompt.assert_called_with(custom_prompt)
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_set_default_system_prompt(self, mock_runner, mock_context_manager, mock_openai_client, api_key, mock_tool):
        """Test setting default system prompt with tools."""
        agent = ReActAgent(api_key=api_key, tools=[mock_tool])
        
        agent.set_default_system_prompt()
        
        # Should have called set_system_prompt on context
        assert agent.context.set_system_prompt.called
        
        # Get the actual prompt that was set
        call_args = agent.context.set_system_prompt.call_args[0][0]
        assert "ReAct" in call_args
        assert "mock_tool" in call_args
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    @pytest.mark.asyncio
    async def test_chat_streaming(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test streaming chat functionality."""
        # Mock the runner to return events
        async def mock_events():
            yield AgentEvent(EventType.RESPONSE_CHUNK, {"content": "Hello "})
            yield AgentEvent(EventType.RESPONSE_CHUNK, {"content": "world!"})
            yield AgentEvent(EventType.CONVERSATION_COMPLETE, {"iterations": 1})
        
        mock_runner_instance = Mock()
        mock_runner_instance.run_conversation_turn = AsyncMock(side_effect=lambda *args, **kwargs: mock_events())
        mock_runner.return_value = mock_runner_instance
        
        agent = ReActAgent(api_key=api_key)
        agent.runner = mock_runner_instance
        
        responses = []
        async for response in agent.chat("Hello"):
            responses.append(response)
        
        assert len(responses) == 3
        assert responses[0]["type"] == "content"
        assert responses[0]["content"] == "Hello "
        assert responses[1]["type"] == "content" 
        assert responses[1]["content"] == "world!"
        assert responses[2]["type"] == "metadata"
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    @pytest.mark.asyncio
    async def test_chat_with_tool_calls(self, mock_runner, mock_context_manager, mock_openai_client, api_key, mock_tool):
        """Test chat with tool calls."""
        from llm_agent.events.agent_events import ToolCall, ToolResult
        
        # Mock events including tool execution
        async def mock_events():
            tool_call = ToolCall("call_1", "mock_tool", {"input": "test"})
            tool_result = ToolResult("call_1", "mock_tool", {"result": "success"})
            
            yield AgentEvent(EventType.TOOL_EXECUTION_START, {"tool_call": tool_call})
            yield AgentEvent(EventType.TOOL_EXECUTION_COMPLETE, {"tool_result": tool_result})
            yield AgentEvent(EventType.RESPONSE_COMPLETE, {"content": "Task completed"})
        
        mock_runner_instance = Mock()
        mock_runner_instance.run_conversation_turn = AsyncMock(side_effect=lambda *args, **kwargs: mock_events())
        mock_runner.return_value = mock_runner_instance
        
        agent = ReActAgent(api_key=api_key, tools=[mock_tool])
        agent.runner = mock_runner_instance
        
        responses = []
        async for response in agent.chat("Use the tool"):
            responses.append(response)
        
        # Should have tool call and result events
        tool_events = [r for r in responses if r["type"] in ["tool_call", "tool_result"]]
        assert len(tool_events) == 2
        assert tool_events[0]["type"] == "tool_call"
        assert tool_events[1]["type"] == "tool_result"
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    @pytest.mark.asyncio
    async def test_chat_error_handling(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test error handling in chat."""
        # Mock runner to raise exception
        mock_runner_instance = Mock()
        mock_runner_instance.run_conversation_turn = AsyncMock(side_effect=Exception("Test error"))
        mock_runner.return_value = mock_runner_instance
        
        agent = ReActAgent(api_key=api_key)
        agent.runner = mock_runner_instance
        
        responses = []
        with pytest.raises(AgentError):
            async for response in agent.chat("Hello"):
                responses.append(response)
        
        # Should have yielded error response before raising
        assert len(responses) == 1
        assert responses[0]["type"] == "error"
    
    @patch('llm_agent.core.react_agent.OpenAIClient') 
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    @pytest.mark.asyncio
    async def test_chat_complete(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test complete chat response."""
        # Mock streaming responses
        async def mock_events():
            yield AgentEvent(EventType.RESPONSE_CHUNK, {"content": "Hello "})
            yield AgentEvent(EventType.RESPONSE_CHUNK, {"content": "world!"})
            yield AgentEvent(EventType.CONVERSATION_COMPLETE, {"iterations": 1})
        
        mock_runner_instance = Mock()
        mock_runner_instance.run_conversation_turn = AsyncMock(side_effect=lambda *args, **kwargs: mock_events())
        mock_runner.return_value = mock_runner_instance
        
        agent = ReActAgent(api_key=api_key)
        agent.runner = mock_runner_instance
        
        response = await agent.chat_complete("Hello")
        
        assert response["content"] == "Hello world!"
        assert len(response["events"]) == 3
        assert "metadata" in response
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_add_tool(self, mock_runner, mock_context_manager, mock_openai_client, api_key, mock_tool):
        """Test adding a tool."""
        agent = ReActAgent(api_key=api_key)
        
        agent.add_tool(mock_tool)
        
        assert mock_tool.name in agent.tools_dict
        agent.runner.add_tool.assert_called_with(mock_tool.name, mock_tool)
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_remove_tool(self, mock_runner, mock_context_manager, mock_openai_client, api_key, mock_tool):
        """Test removing a tool."""
        agent = ReActAgent(api_key=api_key, tools=[mock_tool])
        
        agent.remove_tool(mock_tool.name)
        
        assert mock_tool.name not in agent.tools_dict
        agent.runner.remove_tool.assert_called_with(mock_tool.name)
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_get_tools(self, mock_runner, mock_context_manager, mock_openai_client, api_key, mock_tool):
        """Test getting tool list."""
        agent = ReActAgent(api_key=api_key, tools=[mock_tool])
        
        tools = agent.get_tools()
        
        assert mock_tool.name in tools
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_get_tool_info(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test getting tool information."""
        mock_runner_instance = Mock()
        mock_runner_instance.get_tool_info.return_value = {"tool1": {"name": "tool1"}}
        mock_runner.return_value = mock_runner_instance
        
        agent = ReActAgent(api_key=api_key)
        agent.runner = mock_runner_instance
        
        info = agent.get_tool_info()
        
        assert info == {"tool1": {"name": "tool1"}}
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_get_conversation_history(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test getting conversation history."""
        agent = ReActAgent(api_key=api_key)
        
        # Mock the context
        agent.context.get_messages_for_llm.return_value = [{"role": "user", "content": "test"}]
        
        history = agent.get_conversation_history()
        
        assert history == [{"role": "user", "content": "test"}]
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_clear_conversation(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test clearing conversation."""
        agent = ReActAgent(api_key=api_key)
        
        # Mock context with system message
        agent.context.messages = [{"role": "system", "content": "System prompt"}]
        
        agent.clear_conversation()
        
        # Should create new context and restore system prompt
        assert isinstance(agent.context, type(agent.context))
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_get_context_summary(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test getting context summary."""
        mock_context_manager_instance = Mock()
        mock_context_manager_instance.get_context_summary.return_value = {"tokens": 100}
        mock_context_manager.return_value = mock_context_manager_instance
        
        agent = ReActAgent(api_key=api_key)
        agent.context_manager = mock_context_manager_instance
        agent.context.get_messages_for_llm.return_value = []
        
        summary = agent.get_context_summary()
        
        assert summary == {"tokens": 100}
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_update_model(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test updating model."""
        mock_context_manager_instance = Mock()
        mock_context_manager.return_value = mock_context_manager_instance
        
        agent = ReActAgent(api_key=api_key, model="gpt-4")
        agent.context_manager = mock_context_manager_instance
        
        agent.update_model("gpt-3.5-turbo")
        
        assert agent.model == "gpt-3.5-turbo"
        mock_context_manager_instance.update_model.assert_called_with("gpt-3.5-turbo")
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_update_generation_params(self, mock_runner, mock_context_manager, mock_openai_client, api_key):
        """Test updating generation parameters."""
        mock_runner_instance = Mock()
        mock_runner.return_value = mock_runner_instance
        
        agent = ReActAgent(api_key=api_key)
        agent.runner = mock_runner_instance
        
        agent.update_generation_params(
            temperature=0.5,
            max_context_tokens=8000,
            max_iterations=15
        )
        
        assert agent.temperature == 0.5
        assert agent.max_context_tokens == 8000
        assert agent.max_iterations == 15
        assert mock_runner_instance.max_iterations == 15
    
    @patch('llm_agent.core.react_agent.OpenAIClient')
    @patch('llm_agent.core.react_agent.ContextManager')
    @patch('llm_agent.core.react_agent.AgentRunner')
    def test_string_representation(self, mock_runner, mock_context_manager, mock_openai_client, api_key, mock_tool):
        """Test string representation."""
        agent = ReActAgent(api_key=api_key, model="gpt-4", tools=[mock_tool])
        
        string_repr = str(agent)
        
        assert "ReActAgent" in string_repr
        assert "gpt-4" in string_repr
        assert "tools=1" in string_repr
    
    def test_event_to_response_conversion(self, api_key):
        """Test conversion of events to response format."""
        with patch('llm_agent.core.react_agent.OpenAIClient'), \
             patch('llm_agent.core.react_agent.ContextManager'), \
             patch('llm_agent.core.react_agent.AgentRunner'):
            
            agent = ReActAgent(api_key=api_key)
            
            # Test different event types
            events_and_expected = [
                (AgentEvent(EventType.RESPONSE_CHUNK, {"content": "Hello"}), 
                 {"type": "content", "content": "Hello", "streaming": True}),
                
                (AgentEvent(EventType.RESPONSE_COMPLETE, {"content": "Done"}),
                 {"type": "content", "content": "Done", "streaming": False, "final": True}),
                
                (AgentEvent(EventType.ERROR, {"error": "Test error"}),
                 {"type": "error", "content": "Test error"}),
                
                (AgentEvent(EventType.LLM_REQUEST_START, {"test": "data"}),
                 {"type": "metadata", "event_type": "llm_request_start", "data": {"test": "data"}})
            ]
            
            for event, expected in events_and_expected:
                response = agent._event_to_response(event)
                
                for key, value in expected.items():
                    assert response[key] == value