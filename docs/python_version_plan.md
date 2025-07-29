# Python Agent Query Loop Implementation Plan

## Overview

Implement a Python version of the Coze Studio agent query loop using the ReAct (Reasoning + Acting) pattern, with support for streaming responses, tool calling, and context management.

## Core Architecture Components

### 1. Agent State Management

- AgentState class to maintain conversation context
- Fields: messages, user_input, current_tool_calls, execution_history
- Context window management with token counting

### 2. Agent Runner

- AgentRunner class as the main execution engine
- Async streaming execution with StreamExecute() method
- Support for tool-calling LLMs vs. regular LLMs
- Resumable execution with checkpointing

### 3. Tool Management System

- Extend existing ToolManager for ReAct pattern
- Support for parallel tool execution (already exists in execute_tool_calls_parallel)
- Plugin system for different tool types (MCP, local tools)
- Tool call validation and error handling

### 4. Message Processing Pipeline

- Event-driven message processing
- Support for different message types: question, function_call, tool_response, answer, knowledge, interrupt
- Streaming delta processing for real-time responses

### 5. Knowledge & RAG Integration

- Knowledge retrieval component
- Document packing and context injection
- Support for different knowledge sources

## Implementation Components

### Core Files to Create:

#### 1. agent_runner.py

```python
class AgentRunner:
    async def stream_execute(self, request: AgentRequest) -> AsyncGenerator[AgentEvent, None]
    async def _execute_react_loop(self) -> AsyncGenerator[AgentEvent, None]
    def _should_use_tools(self) -> bool
```

#### 2. agent_state.py

```python
class AgentState:
    messages: List[Dict[str, Any]]
    user_input: Dict[str, Any]
    tool_calls: Dict[str, Any]
    execution_context: Dict[str, Any]
```

#### 3. message_processor.py

```python
class MessageProcessor:
    async def process_function_call(self, event: AgentEvent) -> None
    async def process_tool_response(self, event: AgentEvent) -> None
    async def process_model_answer(self, event: AgentEvent) -> None
    async def handle_streaming_response(self, stream) -> AsyncGenerator[str, None]
```

#### 4. react_agent.py

```python
class ReActAgent:
    async def execute_with_tools(self, messages, tools) -> AsyncGenerator[AgentEvent, None]
    async def _process_llm_response(self, response) -> AgentEvent
    async def _execute_tool_calls(self, tool_calls) -> List[ToolResult]
```

#### 5. knowledge_retriever.py

```python
class KnowledgeRetriever:
    async def retrieve(self, query: str) -> List[Document]
    def pack_knowledge_context(self, docs: List[Document]) -> str
```

#### 6. agent_events.py

```python
class AgentEvent:
    event_type: EventType
    content: Optional[str]
    tool_calls: Optional[List[ToolCall]]
    knowledge: Optional[List[Document]]

enum EventType:
    FUNCTION_CALL, TOOL_RESPONSE, MODEL_ANSWER, KNOWLEDGE, INTERRUPT
```

## Key Functions to Implement

### Missing Core Functions:

1. build_agent_graph() - Create execution flow
2. render_persona() - Process agent persona/prompt
3. retrieve_knowledge() - RAG knowledge retrieval
4. pre_retrieve_tools() - Tool preparation
5. process_interrupts() - Handle interactive flows
6. manage_context_window() - Token limit management
7. handle_checkpointing() - Resumable execution
8. validate_tool_calls() - Tool call validation
9. format_streaming_response() - Response formatting
10. track_usage_metrics() - Token/cost tracking

### Enhanced Tool Management:

1. parallel_tool_executor() - Already exists, needs ReAct integration
2. tool_call_validator() - Validate tool calls before execution
3. tool_result_processor() - Process and format tool results
4. interrupt_handler() - Handle OAuth, user input interrupts

## Integration with Existing Code

### Reuse Existing Components:

- ToolManager class for tool discovery and execution
- execute_tool_calls_parallel() for parallel tool execution
- run_streaming_llm_request() for LLM communication
- handle_stream_tool_call_delta() for streaming tool calls
- OpenAI SDK integration patterns

### Extend Existing Patterns:

- run_query_loop() as base for ReAct loop
- Event-driven architecture from MCP utils
- Async streaming patterns from mcp_utils.py

## Implementation Strategy

### Phase 1: Core Loop

1. Implement basic AgentRunner with ReAct pattern
2. Create AgentState management
3. Basic tool calling integration

### Phase 2: Advanced Features

1. Knowledge retrieval integration
2. Streaming response handling
3. Context window management

### Phase 3: Production Features

1. Checkpointing and resumable execution
2. Interrupt handling (OAuth, user input)
3. Usage tracking and metrics
4. Error handling and retry logic

## Dependencies

- openai - LLM communication
- asyncio - Async execution
- typing - Type hints
- json - Data serialization
- logging - Event logging
- Existing mcp dependencies for tool execution

## Testing Strategy

- Unit tests for each component
- Integration tests for full agent loops
- Mock LLM responses for deterministic testing
- Tool execution simulation
- Streaming response validation

This implementation will provide a production-ready Python agent system following the ReAct pattern, with full streaming support, tool calling, and context management capabilities comparable to the Go implementation in Coze Studio.