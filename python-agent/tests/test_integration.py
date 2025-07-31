"""Integration tests for the complete agent system."""

import pytest
import asyncio
from unittest.mock import AsyncMock, Mock, patch
from llm_agent import ReActAgent, BaseTool
from llm_agent.events.agent_events import AgentEvent, EventType


class TestCalculatorTool(BaseTool):
    """Test calculator tool for integration tests."""
    
    def __init__(self):
        super().__init__("calculator", "Perform basic math operations")
    
    async def execute(self, operation: str, a: float, b: float):
        """Execute calculation."""
        if operation == "add":
            result = a + b
        elif operation == "subtract":
            result = a - b
        elif operation == "multiply":
            result = a * b
        elif operation == "divide":
            if b == 0:
                return {"success": False, "error": "Division by zero", "content": ""}
            result = a / b
        else:
            return {"success": False, "error": f"Unknown operation: {operation}", "content": ""}
        
        return {
            "success": True,
            "result": result,
            "content": f"{a} {operation} {b} = {result}"
        }
    
    def get_schema(self):
        """Get tool schema."""
        return {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Perform basic math operations",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "operation": {
                            "type": "string",
                            "enum": ["add", "subtract", "multiply", "divide"]
                        },
                        "a": {"type": "number"},
                        "b": {"type": "number"}
                    },
                    "required": ["operation", "a", "b"]
                }
            }
        }


class TestIntegration:
    """Integration tests for the complete system."""
    
    @pytest.fixture
    def calculator_tool(self):
        """Calculator tool fixture."""
        return TestCalculatorTool()
    
    @pytest.fixture
    def mock_openai_responses(self):
        """Mock OpenAI API responses."""
        responses = {
            "simple_response": {
                "choices": [Mock(message=Mock(content="Hello! I'm ready to help.", tool_calls=None))]
            },
            "tool_call_response": {
                "choices": [Mock(
                    message=Mock(
                        content="I'll calculate that for you.",
                        tool_calls=[Mock(
                            id="call_123",
                            type="function",
                            function=Mock(
                                name="calculator",
                                arguments='{"operation": "add", "a": 2, "b": 3}'
                            )
                        )]
                    )
                )]
            },
            "final_response": {
                "choices": [Mock(message=Mock(content="The result is 5.", tool_calls=None))]
            }
        }
        return responses
    
    @patch('llm_agent.llm.openai_client.OpenAI')
    @pytest.mark.asyncio
    async def test_simple_conversation_flow(self, mock_openai_class, mock_openai_responses, api_key):
        """Test a simple conversation without tools."""
        # Mock OpenAI client
        mock_client = Mock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_openai_responses["simple_response"])
        mock_openai_class.return_value = mock_client
        
        # Create agent
        agent = ReActAgent(
            api_key=api_key,
            model="gpt-4",
            stream_responses=False
        )
        
        # Test conversation
        response = await agent.chat_complete("Hello!")
        
        assert "Hello! I'm ready to help." in response["content"]
        assert len(agent.get_conversation_history()) == 2  # User + Assistant
    
    @patch('llm_agent.llm.openai_client.OpenAI')
    @pytest.mark.asyncio
    async def test_tool_usage_flow(self, mock_openai_class, mock_openai_responses, calculator_tool, api_key):
        """Test conversation flow with tool usage."""
        # Mock OpenAI client for multiple calls
        mock_client = Mock()
        
        # First call returns tool call, second call returns final response
        mock_client.chat.completions.create = AsyncMock(side_effect=[
            mock_openai_responses["tool_call_response"],
            mock_openai_responses["final_response"]
        ])
        mock_openai_class.return_value = mock_client
        
        # Create agent with calculator tool
        agent = ReActAgent(
            api_key=api_key,
            model="gpt-4",
            tools=[calculator_tool],
            stream_responses=False
        )
        
        # Test tool usage
        response = await agent.chat_complete("What is 2 + 3?")
        
        # Verify tool was called and result included
        history = agent.get_conversation_history()
        tool_messages = [msg for msg in history if msg.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert "5" in tool_messages[0]["content"]
    
    @patch('llm_agent.llm.openai_client.OpenAI')
    @pytest.mark.asyncio
    async def test_streaming_response_flow(self, mock_openai_class, api_key):
        """Test streaming response handling."""
        # Mock streaming response
        async def mock_stream():
            chunks = [
                Mock(choices=[Mock(delta=Mock(content="Hello "))]),
                Mock(choices=[Mock(delta=Mock(content="there! "))]),
                Mock(choices=[Mock(delta=Mock(content="How can I help?"))])
            ]
            for chunk in chunks:
                yield chunk
        
        mock_client = Mock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_stream())
        mock_openai_class.return_value = mock_client
        
        # Create agent with streaming enabled
        agent = ReActAgent(
            api_key=api_key,
            model="gpt-4",
            stream_responses=True
        )
        
        # Collect streaming responses
        responses = []
        async for response in agent.chat("Hello"):
            if response.get("type") == "content":
                responses.append(response["content"])
        
        # Should have received multiple content chunks
        assert len(responses) > 1
        full_content = "".join(responses)
        assert "Hello there! How can I help?" in full_content
    
    @pytest.mark.asyncio
    async def test_tool_validation_integration(self, calculator_tool):
        """Test tool validation integration."""
        # Test valid tool call
        valid_params = {"operation": "add", "a": 5, "b": 3}
        result = await calculator_tool.safe_execute(**valid_params)
        
        assert result["success"] == True
        assert result["result"] == 8
        
        # Test invalid parameters
        invalid_params = {"operation": "add", "a": 5}  # Missing 'b'
        result = await calculator_tool.safe_execute(**invalid_params)
        
        assert result["success"] == False
        assert "Invalid parameters" in result["error"]
    
    @pytest.mark.asyncio
    async def test_context_management_integration(self, api_key):
        """Test context window management."""
        with patch('llm_agent.llm.openai_client.OpenAI') as mock_openai_class:
            # Mock client
            mock_client = Mock()
            mock_client.chat.completions.create = AsyncMock(return_value=Mock(
                choices=[Mock(message=Mock(content="Response", tool_calls=None))]
            ))
            mock_openai_class.return_value = mock_client
            
            # Create agent with small context limit
            agent = ReActAgent(
                api_key=api_key,
                max_context_tokens=100  # Very small limit to trigger truncation
            )
            
            # Add many messages to exceed context
            for i in range(10):
                await agent.chat_complete(f"This is message number {i} with some content.")
            
            # Context should be managed (truncated/compressed)
            summary = agent.get_context_summary()
            assert "total_messages" in summary
            assert "total_tokens" in summary
    
    @pytest.mark.asyncio
    async def test_error_handling_integration(self, api_key):
        """Test error handling throughout the system."""
        with patch('llm_agent.llm.openai_client.OpenAI') as mock_openai_class:
            # Mock client to raise exception
            mock_client = Mock()
            mock_client.chat.completions.create = AsyncMock(side_effect=Exception("API Error"))
            mock_openai_class.return_value = mock_client
            
            agent = ReActAgent(api_key=api_key, stream_responses=False)
            
            # Should handle API errors gracefully
            with pytest.raises(Exception):  # Specific exception type depends on implementation
                await agent.chat_complete("Test message")
    
    @pytest.mark.asyncio
    async def test_tool_execution_error_handling(self, api_key):
        """Test handling of tool execution errors."""
        # Create a tool that always fails
        class FailingTool(BaseTool):
            async def execute(self, **kwargs):
                raise Exception("Tool execution failed")
            
            def get_schema(self):
                return {
                    "type": "function",
                    "function": {
                        "name": "failing_tool",
                        "parameters": {"type": "object"}
                    }
                }
        
        failing_tool = FailingTool("failing_tool", "A tool that always fails")
        
        with patch('llm_agent.llm.openai_client.OpenAI') as mock_openai_class:
            # Mock OpenAI to return tool call
            mock_client = Mock()
            mock_client.chat.completions.create = AsyncMock(return_value=Mock(
                choices=[Mock(
                    message=Mock(
                        content="I'll use the tool.",
                        tool_calls=[Mock(
                            id="call_1",
                            type="function", 
                            function=Mock(name="failing_tool", arguments="{}")
                        )]
                    )
                )]
            ))
            mock_openai_class.return_value = mock_client
            
            agent = ReActAgent(
                api_key=api_key,
                tools=[failing_tool],
                stream_responses=False
            )
            
            # Should handle tool execution errors
            response = await agent.chat_complete("Use the failing tool")
            
            # Check that error was handled in conversation history
            history = agent.get_conversation_history()
            tool_messages = [msg for msg in history if msg.get("role") == "tool"]
            assert len(tool_messages) == 1
            assert not tool_messages[0]["content"].get("success", True)
    
    @pytest.mark.asyncio
    async def test_multiple_tool_calls_integration(self, api_key):
        """Test handling multiple tool calls in sequence."""
        calculator = TestCalculatorTool()
        
        with patch('llm_agent.llm.openai_client.OpenAI') as mock_openai_class:
            # Mock multiple tool calls
            mock_client = Mock()
            mock_client.chat.completions.create = AsyncMock(return_value=Mock(
                choices=[Mock(
                    message=Mock(
                        content="I'll do both calculations.",
                        tool_calls=[
                            Mock(
                                id="call_1",
                                type="function",
                                function=Mock(name="calculator", arguments='{"operation": "add", "a": 2, "b": 3}')
                            ),
                            Mock(
                                id="call_2", 
                                type="function",
                                function=Mock(name="calculator", arguments='{"operation": "multiply", "a": 4, "b": 5}')
                            )
                        ]
                    )
                )]
            ))
            mock_openai_class.return_value = mock_client
            
            agent = ReActAgent(
                api_key=api_key,
                tools=[calculator],
                stream_responses=False
            )
            
            response = await agent.chat_complete("Calculate 2+3 and 4*5")
            
            # Should have executed both tools
            history = agent.get_conversation_history()
            tool_messages = [msg for msg in history if msg.get("role") == "tool"]
            assert len(tool_messages) == 2
            
            # Verify results
            results = [msg["content"] for msg in tool_messages]
            assert any("5" in str(result) for result in results)  # 2+3=5
            assert any("20" in str(result) for result in results)  # 4*5=20
    
    def test_agent_configuration_integration(self, api_key, calculator_tool):
        """Test various agent configuration options."""
        with patch('llm_agent.llm.openai_client.OpenAI'), \
             patch('llm_agent.context.context_manager.ContextManager'), \
             patch('llm_agent.core.agent_runner.AgentRunner'):
            
            # Test different configurations
            configs = [
                {"model": "gpt-4", "temperature": 0.0, "max_iterations": 5},
                {"model": "gpt-3.5-turbo", "temperature": 1.0, "max_iterations": 10},
                {"model": "gpt-4", "stream_responses": False, "max_context_tokens": 2000}
            ]
            
            for config in configs:
                agent = ReActAgent(api_key=api_key, tools=[calculator_tool], **config)
                
                # Verify configuration was applied
                for key, value in config.items():
                    assert getattr(agent, key) == value
                
                # Verify tool was added
                assert "calculator" in agent.get_tools()
    
    @pytest.mark.asyncio
    async def test_conversation_persistence_integration(self, api_key):
        """Test conversation history persistence."""
        with patch('llm_agent.llm.openai_client.OpenAI') as mock_openai_class:
            mock_client = Mock()
            mock_client.chat.completions.create = AsyncMock(return_value=Mock(
                choices=[Mock(message=Mock(content="Response", tool_calls=None))]
            ))
            mock_openai_class.return_value = mock_client
            
            agent = ReActAgent(api_key=api_key, stream_responses=False)
            
            # Have multiple conversations
            await agent.chat_complete("First message")
            await agent.chat_complete("Second message")
            await agent.chat_complete("Third message")
            
            history = agent.get_conversation_history()
            
            # Should maintain conversation history
            user_messages = [msg for msg in history if msg.get("role") == "user"]
            assert len(user_messages) == 3
            assert user_messages[0]["content"] == "First message"
            assert user_messages[1]["content"] == "Second message"
            assert user_messages[2]["content"] == "Third message"
            
            # Test clearing conversation
            agent.clear_conversation()
            
            # Should only have system message left
            history_after_clear = agent.get_conversation_history()
            non_system_messages = [msg for msg in history_after_clear if msg.get("role") != "system"]
            assert len(non_system_messages) == 0