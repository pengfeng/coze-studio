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

1. **build_agent_graph()**
```python
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

@dataclass
class AgentGraphNode:
    node_id: str
    node_type: str
    dependencies: List[str]
    config: Dict[str, Any]

def build_agent_graph(
    agent_config: Dict[str, Any],
    tools: List[Dict[str, Any]],
    knowledge_sources: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, AgentGraphNode]:
    """
    Create execution flow graph for ReAct agent pattern.

    Builds the execution nodes for persona rendering, knowledge retrieval,
    tool pre-retrieval, prompt template assembly, LLM execution, and
    suggestion generation following the Eino framework pattern.

    Args:
        agent_config: Agent configuration containing persona, prompts, model settings
        tools: List of available tools with their schemas and configurations
        knowledge_sources: Optional list of knowledge base configurations for RAG

    Returns:
        Dictionary mapping node IDs to AgentGraphNode objects representing
        the execution flow graph

    Raises:
        ValueError: If agent_config is missing required fields
        TypeError: If tools list contains invalid tool definitions
    """
    pass

2. **render_persona()**
```python
from typing import Dict, Any, Optional

def render_persona(
    persona_template: str,
    user_input: Dict[str, Any],
    context_variables: Optional[Dict[str, Any]] = None
) -> str:
    """
    Process agent persona and prompt templates with dynamic context.

    Renders the agent's persona prompt by substituting template variables
    with user input and context data, following Jinja2-style templating.

    Args:
        persona_template: Template string containing the agent's personality and instructions
        user_input: User's current input containing query and metadata
        context_variables: Optional additional variables for template rendering

    Returns:
        Rendered persona string ready for LLM consumption

    Raises:
        TemplateError: If template contains invalid syntax
        KeyError: If required template variables are missing
    """
    pass

3. **retrieve_knowledge()**
```python
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

@dataclass
class KnowledgeDocument:
    content: str
    metadata: Dict[str, Any]
    relevance_score: float
    source: str

def retrieve_knowledge(
    query: str,
    knowledge_sources: List[Dict[str, Any]],
    max_results: int = 10,
    similarity_threshold: float = 0.7,
    rerank: bool = True
) -> Tuple[List[KnowledgeDocument], Dict[str, Any]]:
    """
    Perform RAG knowledge retrieval for agent context enhancement.

    Searches knowledge bases using vector similarity and optional reranking
    to find relevant documents for the user query. Supports multiple
    knowledge sources with weighted retrieval.

    Args:
        query: User's search query for knowledge retrieval
        knowledge_sources: List of knowledge base configurations with endpoints
        max_results: Maximum number of documents to retrieve per source
        similarity_threshold: Minimum similarity score for document inclusion
        rerank: Whether to apply semantic reranking to results

    Returns:
        Tuple of (retrieved documents list, retrieval metadata dict)

    Raises:
        ConnectionError: If knowledge base is unavailable
        ValueError: If query is empty or invalid
    """
    pass

4. **pre_retrieve_tools()**
```python
from typing import List, Dict, Any, Optional, Set

def pre_retrieve_tools(
    user_query: str,
    available_tools: List[Dict[str, Any]],
    agent_config: Dict[str, Any],
    max_tools: int = 20,
    use_semantic_matching: bool = True
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    Prepare and filter tools based on query relevance for agent execution.

    Analyzes user query to identify potentially relevant tools, reducing
    the tool context sent to LLM while maintaining capability coverage.
    Uses semantic similarity and keyword matching.

    Args:
        user_query: User's input query for tool relevance analysis
        available_tools: Complete list of tools with schemas and descriptions
        agent_config: Agent configuration containing tool preferences
        max_tools: Maximum number of tools to include in LLM context
        use_semantic_matching: Whether to use embedding-based tool matching

    Returns:
        Tuple of (filtered tools list, set of excluded tool names)

    Raises:
        ValueError: If max_tools exceeds available tools
        RuntimeError: If semantic matching fails
    """
    pass

5. **process_interrupts()**
```python
from typing import Dict, Any, Optional, AsyncGenerator
from enum import Enum

class InterruptType(Enum):
    OAUTH_REQUIRED = "oauth_required"
    USER_INPUT_NEEDED = "user_input_needed"
    APPROVAL_REQUIRED = "approval_required"
    ERROR_RECOVERY = "error_recovery"

async def process_interrupts(
    interrupt_event: Dict[str, Any],
    agent_state: 'AgentState',
    timeout_seconds: int = 300
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Handle interactive flows requiring user intervention during agent execution.

    Manages OAuth flows, user input requests, approval dialogs, and error
    recovery scenarios. Supports resumable execution after interrupt resolution.

    Args:
        interrupt_event: Event data containing interrupt type and context
        agent_state: Current agent execution state for context preservation
        timeout_seconds: Maximum time to wait for user response

    Yields:
        Status updates and user interface events during interrupt handling

    Returns:
        Final resolution data when interrupt is resolved

    Raises:
        TimeoutError: If user doesn't respond within timeout
        InterruptError: If interrupt cannot be resolved
    """
    pass

6. **manage_context_window()**
```python
from typing import List, Dict, Any, Tuple, Optional

def manage_context_window(
    messages: List[Dict[str, Any]],
    max_tokens: int,
    preserve_system: bool = True,
    compression_ratio: float = 0.7
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Manage conversation context to fit within model token limits.

    Implements intelligent message truncation, compression, and summarization
    to maintain conversation coherence while respecting token constraints.
    Preserves system messages and recent context.

    Args:
        messages: List of conversation messages with content and metadata
        max_tokens: Maximum token limit for the model context window
        preserve_system: Whether to always keep system/persona messages
        compression_ratio: Target compression ratio for older messages

    Returns:
        Tuple of (trimmed messages list, token usage statistics dict)

    Raises:
        ValueError: If max_tokens is too small for minimum context
        TokenCountError: If token counting fails
    """
    pass

7. **handle_checkpointing()**
```python
from typing import Dict, Any, Optional, AsyncGenerator
import asyncio

async def handle_checkpointing(
    agent_state: 'AgentState',
    checkpoint_id: str,
    operation: str = "save",
    storage_backend: Optional[str] = None
) -> Dict[str, Any]:
    """
    Manage resumable execution state persistence for complex workflows.

    Provides checkpoint save/restore functionality for long-running agent
    executions. Supports multiple storage backends and incremental updates.

    Args:
        agent_state: Current agent execution state to checkpoint
        checkpoint_id: Unique identifier for the checkpoint
        operation: Either "save", "load", or "delete" checkpoint operation
        storage_backend: Storage backend type ("redis", "file", "database")

    Returns:
        Dictionary containing checkpoint metadata and operation status

    Raises:
        CheckpointError: If checkpoint operation fails
        StorageError: If storage backend is unavailable
    """
    pass

8. **validate_tool_calls()**
```python
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass

@dataclass
class ValidationResult:
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    corrected_calls: Optional[List[Dict[str, Any]]] = None

def validate_tool_calls(
    tool_calls: List[Dict[str, Any]],
    available_tools: Dict[str, Dict[str, Any]],
    strict_mode: bool = True,
    auto_correct: bool = False
) -> ValidationResult:
    """
    Validate LLM-generated tool calls against tool schemas before execution.

    Performs comprehensive validation including parameter types, required fields,
    tool availability, and security constraints. Can auto-correct minor issues.

    Args:
        tool_calls: List of tool calls from LLM with function names and arguments
        available_tools: Dictionary mapping tool names to their schemas
        strict_mode: Whether to enforce strict schema validation
        auto_correct: Whether to attempt automatic correction of minor errors

    Returns:
        ValidationResult containing validation status and any corrections

    Raises:
        SchemaError: If tool schema is malformed
        SecurityError: If tool call violates security constraints
    """
    pass

9. **format_streaming_response()**
```python
from typing import AsyncGenerator, Dict, Any, Optional, Union

async def format_streaming_response(
    response_stream: AsyncGenerator[Dict[str, Any], None],
    format_type: str = "markdown",
    include_metadata: bool = False,
    user_preferences: Optional[Dict[str, Any]] = None
) -> AsyncGenerator[Union[str, Dict[str, Any]], None]:
    """
    Format streaming agent responses for real-time user display.

    Processes raw agent events into formatted output suitable for different
    client interfaces. Handles markdown rendering, code highlighting,
    and metadata inclusion based on user preferences.

    Args:
        response_stream: Async generator of raw agent response events
        format_type: Output format ("markdown", "html", "plain", "json")
        include_metadata: Whether to include execution metadata in output
        user_preferences: Optional user formatting preferences

    Yields:
        Formatted response chunks ready for client consumption

    Raises:
        FormattingError: If response formatting fails
        StreamError: If input stream is corrupted
    """
    pass

10. **track_usage_metrics()**
```python
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from datetime import datetime

@dataclass
class UsageMetrics:
    tokens_used: int
    cost_usd: float
    execution_time_ms: int
    tool_calls_count: int
    model_calls_count: int
    timestamp: datetime

def track_usage_metrics(
    agent_execution: Dict[str, Any],
    pricing_config: Dict[str, float],
    session_id: Optional[str] = None,
    user_id: Optional[str] = None
) -> UsageMetrics:
    """
    Track and calculate token usage, costs, and performance metrics for agent execution.

    Monitors resource consumption across LLM calls, tool executions, and
    knowledge retrievals. Calculates costs based on current pricing models
    and tracks performance metrics for optimization.

    Args:
        agent_execution: Complete agent execution data with all events
        pricing_config: Dictionary containing model pricing per token/request
        session_id: Optional session identifier for metric aggregation
        user_id: Optional user identifier for usage tracking

    Returns:
        UsageMetrics object containing comprehensive usage statistics

    Raises:
        MetricsError: If metric calculation fails
        PricingError: If pricing configuration is invalid
    """
    pass

### Enhanced Tool Management:

1. **parallel_tool_executor()** - Already exists, needs ReAct integration
```python
from typing import List, Dict, Any, Optional, Tuple
import asyncio

async def parallel_tool_executor(
    tool_calls: List[Dict[str, Any]],
    available_tools: Dict[str, Any],
    max_concurrent: int = 5,
    timeout_per_tool: int = 30,
    retry_failed: bool = True
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Execute multiple tool calls concurrently with enhanced ReAct integration.

    Extends existing parallel execution with ReAct-specific features like
    dependency management, result correlation, and streaming updates.

    Args:
        tool_calls: List of tool calls to execute in parallel
        available_tools: Dictionary of available tool implementations
        max_concurrent: Maximum number of concurrent tool executions
        timeout_per_tool: Timeout in seconds for each individual tool
        retry_failed: Whether to retry failed tool calls once

    Returns:
        List of tuples containing (tool_call_id, execution_result)

    Raises:
        ToolExecutionError: If critical tool execution fails
        TimeoutError: If tool execution exceeds timeout
    """
    pass

2. **tool_call_validator()**
```python
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass

@dataclass
class ToolValidationError:
    tool_name: str
    error_type: str
    message: str
    suggested_fix: Optional[str] = None

def tool_call_validator(
    tool_calls: List[Dict[str, Any]],
    tool_schemas: Dict[str, Dict[str, Any]],
    security_policies: Optional[Dict[str, Any]] = None,
    user_permissions: Optional[Set[str]] = None
) -> Tuple[List[Dict[str, Any]], List[ToolValidationError]]:
    """
    Validate tool calls before execution with comprehensive checks.

    Performs parameter validation, security checks, permission verification,
    and schema compliance. Filters out invalid calls and provides detailed
    error information for debugging.

    Args:
        tool_calls: List of tool calls from LLM to validate
        tool_schemas: Dictionary mapping tool names to their JSON schemas
        security_policies: Optional security constraints for tool execution
        user_permissions: Optional set of permissions for the current user

    Returns:
        Tuple of (valid tool calls list, validation errors list)

    Raises:
        SchemaValidationError: If tool schema is malformed
        SecurityViolationError: If tool call violates security policy
    """
    pass

3. **tool_result_processor()**
```python
from typing import Dict, Any, List, Optional, Union
from enum import Enum

class ResultFormat(Enum):
    RAW = "raw"
    MARKDOWN = "markdown"
    JSON = "json"
    SUMMARY = "summary"

def tool_result_processor(
    tool_results: List[Dict[str, Any]],
    format_preference: ResultFormat = ResultFormat.MARKDOWN,
    max_content_length: int = 2000,
    include_metadata: bool = True,
    correlation_map: Optional[Dict[str, str]] = None
) -> List[Dict[str, Any]]:
    """
    Process and format tool execution results for LLM consumption.

    Transforms raw tool outputs into structured format suitable for
    feeding back to the LLM in ReAct loop. Handles content truncation,
    error formatting, and result correlation.

    Args:
        tool_results: List of raw tool execution results
        format_preference: Desired output format for tool results
        max_content_length: Maximum length for tool result content
        include_metadata: Whether to include execution metadata
        correlation_map: Optional mapping of tool calls to original requests

    Returns:
        List of processed tool results ready for LLM context

    Raises:
        ProcessingError: If result processing fails
        FormatError: If result formatting is invalid
    """
    pass

4. **interrupt_handler()**
```python
from typing import Dict, Any, Optional, AsyncGenerator, Callable
from enum import Enum
import asyncio

class InterruptReason(Enum):
    OAUTH_FLOW = "oauth_flow"
    USER_CONFIRMATION = "user_confirmation"
    PERMISSION_REQUEST = "permission_request"
    ERROR_RECOVERY = "error_recovery"
    RATE_LIMIT = "rate_limit"

async def interrupt_handler(
    interrupt_reason: InterruptReason,
    context_data: Dict[str, Any],
    callback_url: Optional[str] = None,
    timeout_seconds: int = 300,
    notification_callback: Optional[Callable] = None
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Handle OAuth flows, user input requests, and other execution interrupts.

    Manages complex interrupt scenarios that require external interaction
    or user intervention. Provides status updates and handles timeout
    scenarios gracefully.

    Args:
        interrupt_reason: Type of interrupt requiring handling
        context_data: Relevant context and state data for the interrupt
        callback_url: Optional URL for external callback handling
        timeout_seconds: Maximum time to wait for interrupt resolution
        notification_callback: Optional function to call for status updates

    Yields:
        Status updates and progress information during interrupt handling

    Returns:
        Final resolution data when interrupt is successfully handled

    Raises:
        InterruptTimeoutError: If interrupt isn't resolved within timeout
        InterruptHandlingError: If interrupt handling fails
    """
    pass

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

### Phase 1: Core Loop Foundation (Weeks 1-2)

**Objective**: Establish ReAct agent execution with streaming, context management, and tool calling capabilities

**Functions to Implement**:
1. **AgentState class** (`agent_state.py`)
   - Message history management
   - Context tracking
   - Basic state serialization

2. **AgentRunner class** (`agent_runner.py`)
   - `stream_execute()` method
   - `_execute_react_loop()` core loop
   - `_should_use_tools()` decision logic

3. **ReActAgent class** (`react_agent.py`)
   - `execute_with_tools()` main execution
   - `_process_llm_response()` response parsing
   - `_execute_tool_calls()` basic tool execution

4. **validate_tool_calls()** (`tool_validation.py`)
   - Basic parameter validation
   - Schema compliance checking
   - Simple error reporting

5. **MessageProcessor class** (`message_processor.py`)
   - `process_function_call()` handling
   - `process_tool_response()` processing
   - `process_model_answer()` text responses

6. **OpenAIClient class** (`openai_client.py`)
   - LLM API integration
   - Streaming response handling
   - Model configuration management

7. **format_streaming_response()** (`response_formatter.py`)
   - Real-time response streaming
   - Multiple output formats (markdown, JSON)
   - Metadata inclusion

8. **manage_context_window()** (`context_manager.py`)
   - Token counting and limits
   - Message truncation strategies
   - Context compression

**Phase 1 Deliverables**:
- Working ReAct loop with LLM and tools
- Real-time streaming responses
- Context window management
- Basic conversation state management
- Tool call validation and execution
- Multi-format response output

**Testing Strategy**:
```python
# Unit Tests
test_agent_state_management()           # State creation, updates, serialization
test_basic_tool_call_validation()       # Schema validation, parameter checking
test_react_loop_execution()             # End-to-end loop with mock LLM
test_message_processing()               # Event handling and message routing
test_llm_client_integration()           # OpenAI API integration
test_streaming_response_format()        # Response formatting and streaming
test_context_window_management()        # Token limits and message truncation

# Integration Tests
test_single_tool_execution()            # Execute one tool successfully
test_multi_turn_conversation()          # Multiple user inputs with memory
test_tool_call_error_handling()         # Invalid tool calls and recovery
test_llm_response_parsing()             # Parse function calls from LLM
test_streaming_with_tools()             # Real-time streaming + tool execution
test_context_overflow_handling()        # Large conversation management

# End-to-End Tests
test_simple_calculator_agent()          # Agent with math tools
test_weather_query_agent()              # Agent with API tools
test_conversation_continuity()          # Multi-turn with context
test_streaming_conversation()           # Real-time streaming conversation
test_context_aware_agent()              # Context window management in action

# Success Criteria
- Agent completes 10+ tool calls successfully
- Streaming responses with < 200ms first token latency
- Context window management prevents token overflow
- Conversation state persists across turns
- Invalid tool calls are rejected gracefully
- Multi-format output (markdown, JSON, plain) works correctly
```

### Phase 2: Advanced Features (Weeks 3-4)

**Objective**: Add knowledge retrieval (RAG) and enhanced parallel tool execution

**Functions to Implement**:
1. **retrieve_knowledge()** (`knowledge_retriever.py`)
   - Vector similarity search
   - Document ranking and selection
   - Multiple knowledge source support

2. **KnowledgeRetriever class** (`knowledge_retriever.py`)
   - `retrieve()` async search
   - `pack_knowledge_context()` formatting

3. **parallel_tool_executor()** (enhance existing)
   - Concurrent tool execution
   - Dependency management
   - Result correlation

4. **tool_result_processor()** (`tool_processor.py`)
   - Result formatting for LLM
   - Content truncation
   - Error handling

5. **DocumentProcessor class** (`document_processor.py`)
   - Document chunking and preprocessing
   - Metadata extraction
   - Content optimization

6. **VectorStore class** (`vector_store.py`)
   - Vector database integration
   - Similarity search optimization
   - Index management

**Phase 2 Deliverables**:
- RAG knowledge integration with vector search
- Enhanced parallel tool execution with dependency management
- Multi-source knowledge retrieval
- Optimized document processing pipeline
- Advanced tool result correlation and formatting

**Testing Strategy**:
```python
# Unit Tests
test_knowledge_retrieval()              # Vector search and ranking
test_parallel_tool_execution()          # Concurrent execution
test_tool_result_processing()           # Result formatting
test_document_processing()              # Document chunking and metadata
test_vector_store_operations()          # Vector DB integration

# Integration Tests
test_rag_enhanced_responses()           # Knowledge + LLM integration
test_parallel_api_calls()               # Multiple simultaneous tools
test_knowledge_source_failover()        # Multiple KB handling
test_document_to_vector_pipeline()      # End-to-end document processing
test_knowledge_context_injection()      # RAG context in conversations

# Performance Tests
test_parallel_execution_speed()         # 3x faster than sequential
test_knowledge_retrieval_speed()        # < 1s for query results
test_vector_search_performance()        # Sub-second similarity search
test_memory_usage_scaling()             # Stable with large knowledge bases

# Success Criteria
- Knowledge retrieval in < 1 second
- Parallel tools 3x faster than sequential
- Vector search accuracy > 90% for relevant documents
- Support for 10+ concurrent knowledge sources
- Memory usage stable with 100k+ documents
```

### Phase 3: Production Features (Weeks 5-6)

**Objective**: Add enterprise-grade features for production deployment

**Functions to Implement**:
1. **handle_checkpointing()** (`checkpoint_manager.py`)
   - State persistence to Redis/Database
   - Resumable execution
   - Incremental updates

2. **process_interrupts()** (`interrupt_handler.py`)
   - OAuth flow management
   - User confirmation dialogs
   - Error recovery workflows

3. **interrupt_handler()** (`interrupt_handler.py`)
   - Timeout management
   - Callback URL handling
   - Status notifications

4. **track_usage_metrics()** (`metrics_tracker.py`)
   - Token consumption tracking
   - Cost calculation
   - Performance metrics

5. **build_agent_graph()** (`agent_builder.py`)
   - Execution flow optimization
   - Dependency resolution
   - Node scheduling

6. **render_persona()** (`persona_renderer.py`)
   - Template engine integration
   - Dynamic context injection
   - Persona customization

7. **pre_retrieve_tools()** (`tool_selector.py`)
   - Semantic tool matching
   - Query-based filtering
   - Tool relevance scoring

8. **tool_call_validator()** (enhance existing)
   - Security policy enforcement
   - Permission checking
   - Advanced validation rules

**Phase 3 Deliverables**:
- Checkpointing and resumable execution
- Complete interrupt handling system
- Usage tracking and cost monitoring
- Advanced tool selection and validation
- Persona and prompt templating
- Production monitoring and logging

**Testing Strategy**:
```python
# Unit Tests
test_checkpoint_save_restore()          # State persistence accuracy
test_interrupt_timeout_handling()       # Timeout scenarios
test_usage_metrics_calculation()        # Token and cost tracking
test_persona_template_rendering()       # Dynamic prompt generation
test_tool_selection_relevance()         # Semantic tool matching
test_security_policy_enforcement()      # Permission validation

# Integration Tests
test_resumable_execution_flow()         # Checkpoint -> restore -> continue
test_oauth_interrupt_flow()             # Full OAuth workflow
test_long_running_agent_stability()     # 24+ hour execution
test_multi_user_permission_isolation()  # User-specific tool access
test_knowledge_persona_integration()    # RAG + persona combination
test_cost_tracking_accuracy()           # Real vs calculated costs

# Load Tests
test_concurrent_agent_execution()       # 100+ simultaneous agents
test_checkpoint_storage_scaling()       # 10k+ checkpoints
test_metrics_collection_overhead()      # < 5% performance impact
test_interrupt_handling_load()          # Multiple simultaneous interrupts

# End-to-End Tests
test_production_workflow_simulation()   # Real-world usage patterns
test_disaster_recovery_scenarios()      # System failure and recovery
test_compliance_and_audit_logging()     # Security and compliance requirements

# Success Criteria
- 99.9% checkpoint restore success rate
- Interrupt resolution within SLA timeouts
- Usage tracking accuracy within 1%
- Support 1000+ concurrent agent sessions
- Zero data loss during system failures
- Full audit trail for compliance
- < 5% performance overhead for monitoring
```

### Cross-Phase Integration Testing

**Continuous Integration Tests**:
```python
# Regression Tests (run after each phase)
test_backward_compatibility()           # Previous features still work
test_performance_regression()           # No performance degradation
test_api_stability()                    # Public interface unchanged

# System Tests (run weekly)
test_full_stack_integration()          # All components working together
test_real_world_scenarios()            # Customer use case simulation
test_scalability_limits()              # Performance under load

# Acceptance Tests (run before release)
test_feature_completeness()            # All requirements implemented
test_user_experience_flows()           # End-user workflow validation
test_deployment_procedures()           # Installation and configuration
```

**Quality Gates**:
- **Phase 1**: Basic functionality, 90% test coverage, no critical bugs
- **Phase 2**: Performance targets met, streaming works reliably, 95% test coverage
- **Phase 3**: Production ready, security validated, 98% test coverage, load tested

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

## Project File Structure by Phase

### Phase 1: Core Loop Foundation

```
python-agent/
├── pyproject.toml                    # Project configuration and dependencies
├── README.md                         # Basic setup and usage instructions
├── .gitignore                        # Python standard gitignore
├── .github/
│   └── workflows/
│       └── ci.yml                    # GitHub Actions for testing
│
├── src/
│   └── llm_agent/
│       ├── __init__.py               # Package initialization
│       ├── core/
│       │   ├── __init__.py
│       │   ├── agent_state.py        # AgentState class for conversation context
│       │   ├── agent_runner.py       # Main AgentRunner execution engine
│       │   ├── react_agent.py        # ReAct pattern implementation
│       │   └── message_processor.py  # Event and message processing
│       │
│       ├── llm/
│       │   ├── __init__.py
│       │   ├── openai_client.py      # OpenAI API integration
│       │   ├── model_config.py       # Model configuration management
│       │   └── response_parser.py    # LLM response parsing
│       │
│       ├── streaming/
│       │   ├── __init__.py
│       │   ├── response_formatter.py # format_streaming_response()
│       │   ├── stream_processor.py   # Streaming event processing
│       │   └── websocket_handler.py  # WebSocket streaming support
│       │
│       ├── context/
│       │   ├── __init__.py
│       │   ├── context_manager.py    # manage_context_window()
│       │   ├── token_counter.py      # Token counting utilities
│       │   └── message_compressor.py # Message compression logic
│       │
│       ├── tools/
│       │   ├── __init__.py
│       │   ├── tool_validation.py    # validate_tool_calls() function
│       │   └── base_tool.py          # Base tool interface
│       │
│       ├── events/
│       │   ├── __init__.py
│       │   └── agent_events.py       # Event types and data structures
│       │
│       └── utils/
│           ├── __init__.py
│           ├── logging.py            # Logging configuration
│           └── exceptions.py         # Custom exception classes
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py                   # Pytest configuration and fixtures
│   ├── unit/
│   │   ├── __init__.py
│   │   ├── test_agent_state.py       # AgentState unit tests
│   │   ├── test_agent_runner.py      # AgentRunner unit tests
│   │   ├── test_react_agent.py       # ReAct agent unit tests
│   │   ├── test_message_processor.py # Message processing tests
│   │   ├── test_tool_validation.py   # Tool validation tests
│   │   ├── test_llm_client.py        # LLM client integration tests
│   │   ├── test_streaming_format.py  # Streaming response format tests
│   │   └── test_context_management.py # Context window management tests
│   │
│   ├── integration/
│   │   ├── __init__.py
│   │   ├── test_tool_execution.py    # Single tool execution tests
│   │   ├── test_conversation.py      # Multi-turn conversation tests
│   │   ├── test_error_handling.py    # Error recovery tests
│   │   ├── test_streaming_tools.py   # Streaming + tool execution
│   │   └── test_context_overflow.py  # Large conversation handling
│   │
│   ├── e2e/
│   │   ├── __init__.py
│   │   ├── test_calculator_agent.py  # Calculator agent end-to-end
│   │   └── test_weather_agent.py     # Weather query agent end-to-end
│   │
│   └── fixtures/
│       ├── mock_llm_responses.json   # Mock LLM response data
│       ├── sample_tools.json         # Sample tool definitions
│       └── test_conversations.json   # Test conversation data
│
├── examples/
│   ├── simple_calculator.py          # Basic calculator agent example
│   ├── weather_query.py              # Weather API agent example
│   ├── chat_bot.py                   # Simple chatbot implementation
│   ├── streaming_agent.py            # Real-time streaming agent
│   └── context_aware_bot.py          # Context window management demo
│
└── docs/
    ├── phase1_setup.md               # Phase 1 setup instructions
    ├── api_reference.md              # API documentation
    └── development_guide.md          # Development guidelines
```

### Phase 2: Advanced Features

```
python-agent/  (extends Phase 1 structure)
├── src/
│   └── llm_agent/
│       ├── knowledge/
│       │   ├── __init__.py
│       │   ├── knowledge_retriever.py    # retrieve_knowledge() and KnowledgeRetriever
│       │   ├── document_processor.py     # Document processing utilities
│       │   └── vector_store.py           # Vector database integration
│       │
│       └── tools/
│           ├── tool_executor.py          # Enhanced parallel_tool_executor()
│           ├── tool_processor.py         # tool_result_processor()
│           └── tool_registry.py          # Tool discovery and management
│
├── tests/
│   ├── unit/
│   │   ├── test_knowledge_retrieval.py   # Knowledge retrieval tests
│   │   ├── test_tool_execution.py        # Parallel tool execution tests
│   │   └── test_tool_processing.py       # Tool result processing tests
│   │
│   ├── integration/
│   │   ├── test_rag_integration.py       # RAG + LLM integration
│   │   ├── test_parallel_calls.py        # Multiple simultaneous tools
│   │   └── test_knowledge_failover.py    # Multiple KB handling
│   │
│   ├── performance/
│   │   ├── __init__.py
│   │   ├── test_parallel_speed.py        # Parallel execution benchmarks
│   │   ├── test_knowledge_speed.py       # Knowledge retrieval benchmarks
│   │   └── test_memory_usage.py          # Memory usage monitoring
│   │
│   └── fixtures/
│       ├── knowledge_documents/          # Sample knowledge base documents
│       └── performance_baselines.json   # Performance benchmark data
│
├── examples/
│   ├── rag_chatbot.py                    # RAG-enabled chatbot
│   └── parallel_tools_demo.py            # Parallel tool execution demo
│
├── config/
│   └── knowledge_sources.yaml           # Knowledge base configurations
│
└── docs/
    ├── phase2_setup.md                   # Phase 2 setup instructions
    ├── knowledge_integration.md          # RAG integration guide
    └── performance_tuning.md             # Performance optimization guide
```

### Phase 3: Production Features

```
python-agent/  (extends Phase 2 structure)
├── src/
│   └── llm_agent/
│       ├── checkpoint/
│       │   ├── __init__.py
│       │   ├── checkpoint_manager.py     # handle_checkpointing()
│       │   ├── redis_backend.py          # Redis storage backend
│       │   ├── file_backend.py           # File system backend
│       │   └── database_backend.py       # Database storage backend
│       │
│       ├── interrupts/
│       │   ├── __init__.py
│       │   ├── interrupt_processor.py    # process_interrupts()
│       │   ├── interrupt_handler.py      # interrupt_handler()
│       │   ├── oauth_handler.py          # OAuth flow management
│       │   └── user_input_handler.py     # User confirmation dialogs
│       │
│       ├── metrics/
│       │   ├── __init__.py
│       │   ├── metrics_tracker.py        # track_usage_metrics()
│       │   ├── cost_calculator.py        # Token cost calculations
│       │   ├── performance_monitor.py    # Performance metrics
│       │   └── usage_exporter.py         # Metrics export utilities
│       │
│       ├── graph/
│       │   ├── __init__.py
│       │   ├── agent_builder.py          # build_agent_graph()
│       │   ├── execution_graph.py        # Graph execution engine
│       │   ├── node_scheduler.py         # Node scheduling logic
│       │   └── dependency_resolver.py    # Dependency management
│       │
│       ├── persona/
│       │   ├── __init__.py
│       │   ├── persona_renderer.py       # render_persona()
│       │   ├── template_engine.py        # Template processing
│       │   └── context_injector.py       # Dynamic context injection
│       │
│       ├── security/
│       │   ├── __init__.py
│       │   ├── policy_enforcer.py        # Security policy enforcement
│       │   ├── permission_manager.py     # User permission management
│       │   └── audit_logger.py           # Security audit logging
│       │
│       ├── tools/
│       │   ├── tool_selector.py          # pre_retrieve_tools()
│       │   ├── semantic_matcher.py       # Tool semantic matching
│       │   └── advanced_validator.py     # Enhanced tool_call_validator()
│       │
│       └── monitoring/
│           ├── __init__.py
│           ├── health_checker.py         # System health monitoring
│           ├── alert_manager.py          # Alert and notification system
│           └── dashboard_exporter.py     # Dashboard metrics export
│
├── tests/
│   ├── unit/
│   │   ├── test_checkpointing.py         # Checkpoint save/restore tests
│   │   ├── test_interrupt_handling.py    # Interrupt timeout tests
│   │   ├── test_usage_metrics.py         # Metrics calculation tests
│   │   ├── test_persona_rendering.py     # Template rendering tests
│   │   ├── test_tool_selection.py        # Tool selection tests
│   │   └── test_security_policies.py     # Security policy tests
│   │
│   ├── integration/
│   │   ├── test_resumable_execution.py   # Checkpoint -> restore flow
│   │   ├── test_oauth_flow.py            # OAuth workflow tests
│   │   ├── test_agent_stability.py       # Long-running stability tests
│   │   ├── test_permission_isolation.py  # User permission tests
│   │   ├── test_persona_knowledge.py     # Persona + RAG integration
│   │   └── test_cost_tracking.py         # Cost accuracy tests
│   │
│   ├── load/
│   │   ├── __init__.py
│   │   ├── test_concurrent_agents.py     # Concurrent execution tests
│   │   ├── test_checkpoint_scaling.py    # Checkpoint storage scaling
│   │   ├── test_metrics_overhead.py      # Metrics collection impact
│   │   └── test_interrupt_load.py        # Multiple interrupt handling
│   │
│   ├── e2e/
│   │   ├── test_production_workflow.py   # Real-world usage simulation
│   │   ├── test_disaster_recovery.py     # System failure scenarios
│   │   └── test_compliance_audit.py      # Security compliance tests
│   │
│   └── fixtures/
│       ├── checkpoint_data/              # Sample checkpoint data
│       ├── interrupt_scenarios.json      # Interrupt test scenarios
│       ├── security_policies.yaml        # Test security policies
│       └── production_workloads.json     # Production test workloads
│
├── examples/
│   ├── production_agent.py              # Full-featured production agent
│   ├── resumable_workflow.py            # Checkpointing example
│   ├── oauth_integration.py             # OAuth flow example
│   ├── multi_user_agent.py              # Multi-user permission demo
│   └── enterprise_chatbot.py            # Enterprise-grade chatbot
│
├── config/
│   ├── production.yaml                  # Production configuration
│   ├── security_policies.yaml          # Security policy definitions
│   ├── checkpoint_backends.yaml         # Storage backend configs
│   ├── monitoring_config.yaml           # Monitoring and alerting
│   └── deployment/
│       ├── docker-compose.yml           # Docker deployment
│       ├── kubernetes/                  # Kubernetes manifests
│       └── terraform/                   # Infrastructure as code
│
├── scripts/
│   ├── setup_production.py              # Production setup script
│   ├── migrate_checkpoints.py           # Checkpoint migration utility
│   ├── performance_benchmark.py         # Performance benchmarking
│   └── security_audit.py                # Security audit script
│
└── docs/
    ├── phase3_setup.md                  # Phase 3 setup instructions
    ├── production_deployment.md         # Production deployment guide
    ├── security_guide.md                # Security configuration guide
    ├── monitoring_guide.md              # Monitoring and alerting guide
    ├── troubleshooting.md               # Common issues and solutions
    └── api/                             # Auto-generated API documentation
        ├── core.md
        ├── tools.md
        ├── knowledge.md
        └── streaming.md
```

## Key File Descriptions by Phase

### Phase 1 Core Files:
- **`agent_state.py`**: Conversation context and message history management
- **`agent_runner.py`**: Main execution engine with ReAct loop
- **`react_agent.py`**: ReAct pattern implementation with tool calling
- **`message_processor.py`**: Event processing and message routing
- **`tool_validation.py`**: Basic tool call validation and schema checking
- **`openai_client.py`**: OpenAI API integration and LLM communication
- **`response_formatter.py`**: Real-time streaming response formatting
- **`context_manager.py`**: Token management and conversation truncation

### Phase 2 Enhancement Files:
- **`knowledge_retriever.py`**: RAG knowledge retrieval with vector search
- **`tool_executor.py`**: Enhanced parallel tool execution with correlation
- **`tool_processor.py`**: Tool result processing and formatting

### Phase 3 Production Files:
- **`checkpoint_manager.py`**: State persistence with multiple backend support
- **`interrupt_processor.py`**: OAuth and user interaction handling
- **`metrics_tracker.py`**: Comprehensive usage and performance tracking
- **`agent_builder.py`**: Execution graph optimization and scheduling
- **`persona_renderer.py`**: Dynamic persona and prompt templating
- **`tool_selector.py`**: Semantic tool selection and relevance scoring

## Coding Standards

- **Python 3.11+** required
- **PEP 257** docstring style with Google format for structured info
- **Type annotations** required for all functions and classes
- **pytest** for testing (no unittest module)
- **Logging**: Use `from leettools.common.logging import logger`
- **Exceptions**: Use `from leettools.common import exceptions` and `raise exceptions.xxxException`
- **Code formatting**: Always remove extra whitespaces from line ends and empty lines
- **Testing**: DO NOT use magicmock library in tests

## Important Notes

- All tests should be in `./tests/` directory
- Keep existing comments when modifying files
- Never try/catch exceptions unless you know how to process them
- The system heavily uses async operations and modern Python frameworks
- Document processing pipeline handles ingestion, conversion, chunking, embedding, and indexing