# Quick Start Guide

## Overview

This guide will help you get started with the Python ReAct Agent system quickly. You'll learn how to install, configure, and run your first agent with both simple chat and tool-enabled interactions.

## Prerequisites

- Python 3.11 or higher
- OpenAI API key
- Basic understanding of async/await in Python

## Installation

### 1. Clone and Install

```bash
# Clone the repository
git clone <repository-url>
cd python-agent

# Install the package
pip install -e .

# For development with all tools
pip install -e ".[dev]"
```

### 2. Set Up Environment

Create a `.env` file in the project root:

```bash
# OpenAI Configuration
OPENAI_API_KEY=your-api-key-here
OPENAI_MODEL=gpt-4
OPENAI_TEMPERATURE=0.7

# Optional: Logging Level
LOG_LEVEL=INFO
```

Alternatively, export environment variables:

```bash
export OPENAI_API_KEY="your-api-key-here"
export OPENAI_MODEL="gpt-4"
```

## Basic Usage

### 1. Simple Chat Agent

Create a basic chat agent without tools:

```python
import asyncio
import os
from llm_agent import ReActAgent

async def simple_chat():
    # Initialize agent
    agent = ReActAgent(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4",
        temperature=0.7
    )
    
    # Simple conversation
    question = "What is machine learning?"
    print(f"Question: {question}")
    print("Answer: ", end="")
    
    # Stream the response
    async for response in agent.chat(question):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
    
    print("\n")

# Run the example
asyncio.run(simple_chat())
```

### 2. Using AgentRunner for More Control

For more control over the conversation flow:

```python
import asyncio
import os
from llm_agent.core.agent_runner import AgentRunner
from llm_agent.core.agent_state import AgentState
from llm_agent.llm.openai_client import OpenAIClient

async def agent_runner_example():
    # Initialize components
    llm_client = OpenAIClient(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"
    )
    
    # Create agent state and runner
    state = AgentState(session_id="demo-session")
    runner = AgentRunner(llm_client=llm_client)
    
    # Run conversation turn
    user_message = "Explain quantum computing briefly"
    
    async for event in runner.run_conversation_turn(state, user_message):
        if event.type.value == "response_chunk":
            print(event.data.get("content", ""), end="", flush=True)
        elif event.type.value == "conversation_complete":
            print(f"\nCompleted in {event.data['iterations']} iterations")

asyncio.run(agent_runner_example())
```

## Adding Tools

### 1. Create a Simple Tool

```python
from llm_agent.tools.base_tool import BaseTool
from typing import Dict, Any

class CalculatorTool(BaseTool):
    """Simple calculator tool for basic math operations."""
    
    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Perform basic mathematical calculations",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "operation": {
                            "type": "string",
                            "enum": ["add", "subtract", "multiply", "divide"],
                            "description": "The mathematical operation to perform"
                        },
                        "a": {
                            "type": "number",
                            "description": "First number"
                        },
                        "b": {
                            "type": "number", 
                            "description": "Second number"
                        }
                    },
                    "required": ["operation", "a", "b"]
                }
            }
        }
    
    async def execute(self, operation: str, a: float, b: float) -> Dict[str, Any]:
        """Execute the calculation."""
        try:
            if operation == "add":
                result = a + b
            elif operation == "subtract":
                result = a - b
            elif operation == "multiply":
                result = a * b
            elif operation == "divide":
                if b == 0:
                    return {"success": False, "error": "Division by zero"}
                result = a / b
            else:
                return {"success": False, "error": f"Unknown operation: {operation}"}
            
            return {
                "success": True,
                "result": result,
                "operation": f"{a} {operation} {b} = {result}"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
```

### 2. Use the Tool with AgentRunner

```python
import asyncio
import os
from llm_agent.core.agent_runner import AgentRunner
from llm_agent.core.agent_state import AgentState
from llm_agent.llm.openai_client import OpenAIClient

async def tool_agent_example():
    # Initialize components
    llm_client = OpenAIClient(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"
    )
    
    # Create tools
    tools = {
        "calculator": CalculatorTool()
    }
    
    # Create agent state and runner with tools
    state = AgentState(session_id="tool-demo")
    runner = AgentRunner(llm_client=llm_client, tools=tools)
    
    # Ask a math question
    user_message = "What is 15 multiplied by 7, and then add 23 to the result?"
    print(f"Question: {user_message}")
    print("Agent response:\n")
    
    async for event in runner.run_conversation_turn(state, user_message):
        if event.type.value == "response_chunk":
            print(event.data.get("content", ""), end="", flush=True)
        elif event.type.value == "tool_execution_start":
            tool_call = event.data["tool_call"]
            print(f"\n[Executing {tool_call.name} with {tool_call.arguments}]")
        elif event.type.value == "tool_execution_complete":
            result = event.data["tool_result"]
            print(f"[Tool result: {result.result}]")

asyncio.run(tool_agent_example())
```

## Streaming Responses

### 1. Real-time Streaming

```python
import asyncio
from llm_agent import ReActAgent

async def streaming_example():
    agent = ReActAgent(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4",
        stream_responses=True  # Enable streaming (default)
    )
    
    question = "Write a short story about a robot learning to paint"
    
    print("Streaming response:")
    print("-" * 40)
    
    async for response in agent.chat(question):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
        elif response.get("type") == "metadata":
            # Handle metadata if needed
            pass
    
    print("\n" + "-" * 40)

asyncio.run(streaming_example())
```

### 2. Non-streaming (Complete Response)

```python
import asyncio
from llm_agent import ReActAgent

async def complete_response_example():
    agent = ReActAgent(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4",
        stream_responses=False  # Disable streaming
    )
    
    question = "Explain the benefits of renewable energy"
    
    # Get complete response at once
    response = await agent.chat_complete(question)
    
    print("Complete response:")
    print("-" * 40)
    print(response["content"])
    print("-" * 40)
    print(f"Metadata: {response.get('metadata', {})}")

asyncio.run(complete_response_example())
```

## Context Management

### 1. Multi-turn Conversations

```python
import asyncio
from llm_agent.core.agent_runner import AgentRunner
from llm_agent.core.agent_state import AgentState
from llm_agent.llm.openai_client import OpenAIClient

async def multi_turn_conversation():
    # Initialize components
    llm_client = OpenAIClient(api_key=os.getenv("OPENAI_API_KEY"))
    runner = AgentRunner(llm_client=llm_client)
    state = AgentState(session_id="multi-turn-demo")
    
    # First question
    await process_turn(runner, state, "What is photosynthesis?")
    
    print("\n" + "="*50 + "\n")
    
    # Follow-up question (uses previous context)
    await process_turn(runner, state, "How does it affect the environment?")
    
    print(f"\nTotal messages in context: {state.get_message_count()}")

async def process_turn(runner, state, question):
    print(f"Question: {question}")
    print("Answer: ", end="")
    
    async for event in runner.run_conversation_turn(state, question):
        if event.type.value == "response_chunk":
            print(event.data.get("content", ""), end="", flush=True)

asyncio.run(multi_turn_conversation())
```

### 2. Context Window Management

```python
import asyncio
from llm_agent.core.agent_state import AgentState
from llm_agent.context.context_manager import ContextManager

async def context_management_example():
    # Create state with message limit
    state = AgentState(max_messages=10)
    context_manager = ContextManager()
    
    # Add many messages to test truncation
    for i in range(15):
        state.add_user_message(f"This is message number {i}")
        state.add_assistant_message(f"Response to message {i}")
    
    print(f"Messages after adding 15 pairs: {state.get_message_count()}")
    
    # Test context window management
    messages = state.get_messages_for_llm()
    managed_messages, stats = context_manager.manage_context(
        messages, 
        max_tokens=1000
    )
    
    print(f"Original messages: {len(messages)}")
    print(f"Managed messages: {len(managed_messages)}")
    print(f"Truncated: {stats['truncated']}")
    print(f"Token usage: {stats['token_count']}")

asyncio.run(context_management_example())
```

## Error Handling

### 1. Basic Error Handling

```python
import asyncio
from llm_agent import ReActAgent, AgentError, LLMError

async def error_handling_example():
    try:
        agent = ReActAgent(
            api_key="invalid-key",  # This will cause an error
            model="gpt-4"
        )
        
        async for response in agent.chat("Hello"):
            print(response.get("content", ""), end="")
            
    except LLMError as e:
        print(f"LLM Error: {e}")
    except AgentError as e:
        print(f"Agent Error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")

asyncio.run(error_handling_example())
```

### 2. Tool Error Handling

```python
import asyncio
from llm_agent.tools.base_tool import BaseTool
from llm_agent.core.agent_runner import AgentRunner
from llm_agent.core.agent_state import AgentState
from llm_agent.llm.openai_client import OpenAIClient

class ErrorProneAPI(BaseTool):
    """Tool that demonstrates error handling."""
    
    def get_schema(self):
        return {
            "type": "function",
            "function": {
                "name": "api_call",
                "description": "Make an API call that might fail",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "endpoint": {"type": "string", "description": "API endpoint"}
                    },
                    "required": ["endpoint"]
                }
            }
        }
    
    async def execute(self, endpoint: str):
        if endpoint == "fail":
            raise Exception("API call failed")
        return {"success": True, "data": f"Result from {endpoint}"}

async def tool_error_example():
    llm_client = OpenAIClient(api_key=os.getenv("OPENAI_API_KEY"))
    tools = {"api_call": ErrorProneAPI()}
    runner = AgentRunner(llm_client=llm_client, tools=tools)
    state = AgentState()
    
    # This will cause the tool to fail
    question = "Call the 'fail' endpoint using the api_call tool"
    
    async for event in runner.run_conversation_turn(state, question):
        if event.type.value == "tool_execution_failed":
            print(f"Tool failed: {event.data['error']}")
        elif event.type.value == "response_chunk":
            print(event.data.get("content", ""), end="", flush=True)

asyncio.run(tool_error_example())
```

## Configuration Options

### 1. Agent Configuration

```python
from llm_agent import ReActAgent

agent = ReActAgent(
    api_key="your-api-key",
    model="gpt-4",                    # Model to use
    temperature=0.7,                  # Response randomness (0-1)
    max_tokens=2000,                  # Max tokens per response
    stream_responses=True,            # Enable streaming
    timeout=30,                       # Request timeout in seconds
    max_retries=3,                    # Retry failed requests
    retry_delay=1.0                   # Delay between retries
)
```

### 2. Context Management Configuration

```python
from llm_agent.context.context_manager import ContextManager

context_manager = ContextManager(
    max_tokens=4000,                  # Default max tokens
    preserve_system=True,             # Keep system messages
    compression_ratio=0.7,            # Compression target
    min_context_messages=5            # Minimum messages to keep
)
```

## Next Steps

### 1. Explore Examples
Check out the `examples/` directory for more comprehensive examples:
- `simple_example.py` - Basic usage patterns
- `parallel_tools_demo.py` - Parallel tool execution
- `rag_chatbot.py` - Knowledge retrieval integration
- `phase3_production_agent.py` - Production features

### 2. Add Custom Tools
Learn how to create custom tools by extending `BaseTool` and implementing the required methods.

### 3. Production Features
Explore advanced features like:
- Checkpoint management for resumable execution
- Interrupt handling for interactive flows
- Usage metrics and cost tracking
- Security policies and permissions

### 4. Integration
Integrate the agent into your applications using:
- FastAPI for web APIs
- WebSocket for real-time communication
- Background task processing
- Database persistence

## Common Issues

### 1. API Key Not Set
```
Error: OpenAI API key not provided
```
**Solution**: Set the `OPENAI_API_KEY` environment variable or pass it directly to the agent.

### 2. Model Not Available
```
Error: Model 'gpt-4' not available
```
**Solution**: Check your OpenAI account permissions or use a different model like 'gpt-3.5-turbo'.

### 3. Tool Schema Validation
```
Error: Tool call validation failed
```
**Solution**: Ensure your tool schema matches the OpenAI function calling format and all required parameters are provided.

### 4. Context Window Exceeded
```
Warning: Context truncated due to token limit
```
**Solution**: This is normal behavior. The system automatically manages context windows. Adjust `max_tokens` if needed.

For more detailed information, see the [Implementation Guidance](implementation_guidance.md) and [System Architecture](system_architecture.md) documentation.