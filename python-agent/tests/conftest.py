"""Pytest configuration and fixtures."""

import pytest
from typing import Dict, Any, List
from unittest.mock import AsyncMock, MagicMock

from llm_agent.tools.base_tool import BaseTool
from llm_agent.events.agent_events import ToolCall, ToolResult


class MockTool(BaseTool):
    """Mock tool for testing."""
    
    def __init__(self, name: str = "mock_tool", should_fail: bool = False):
        super().__init__(name, f"Mock tool: {name}")
        self.should_fail = should_fail
        self.call_history = []
    
    async def execute(self, **kwargs: Any) -> Dict[str, Any]:
        """Mock execution."""
        self.call_history.append(kwargs)
        
        if self.should_fail:
            return {
                "success": False,
                "error": "Mock tool failure",
                "content": ""
            }
        
        return {
            "success": True,
            "result": f"Mock result for {kwargs}",
            "content": f"Executed {self.name} with {kwargs}"
        }
    
    def get_schema(self) -> Dict[str, Any]:
        """Mock schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": "Test input parameter"
                        }
                    },
                    "required": ["input"]
                }
            }
        }


@pytest.fixture
def mock_tool():
    """Fixture providing a mock tool."""
    return MockTool()


@pytest.fixture
def failing_mock_tool():
    """Fixture providing a failing mock tool."""
    return MockTool("failing_tool", should_fail=True)


@pytest.fixture
def sample_messages():
    """Sample conversation messages."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi there! How can I help you?"},
        {"role": "user", "content": "What's 2+2?"}
    ]


@pytest.fixture
def sample_tool_calls():
    """Sample tool calls."""
    return [
        {
            "id": "call_1",
            "name": "calculator",
            "arguments": {"operation": "add", "a": 2, "b": 2}
        },
        {
            "id": "call_2", 
            "name": "weather",
            "arguments": {"location": "New York"}
        }
    ]


@pytest.fixture
def sample_tool_schemas():
    """Sample tool schemas."""
    return {
        "calculator": {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Perform calculations",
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
        },
        "weather": {
            "type": "function", 
            "function": {
                "name": "weather",
                "description": "Get weather info",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": ["location"]
                }
            }
        }
    }


@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response."""
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "Mock response content"
    response.choices[0].message.tool_calls = None
    return response


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client."""
    client = AsyncMock()
    client.create_streaming_completion = AsyncMock()
    client.generate_response = AsyncMock()
    client.parse_tool_calls_from_response = MagicMock(return_value=[])
    return client


@pytest.fixture
def mock_streaming_response():
    """Mock streaming response chunks."""
    async def mock_stream():
        chunks = [
            {"content": "Hello "},
            {"content": "world!"},
            {"content": " How "},
            {"content": "can I help?"}
        ]
        for chunk in chunks:
            yield chunk
    
    return mock_stream()


@pytest.fixture
def api_key():
    """Mock API key for testing."""
    return "test-api-key-12345"