# Example Walkthrough

## Overview

This document provides detailed walkthroughs of various examples in the Python ReAct Agent system. Each example demonstrates specific features and patterns, progressing from simple chat interactions to complex production scenarios with tools, RAG integration, and advanced features.

## Table of Contents

1. [Simple Chat Example](#simple-chat-example)
2. [Tool-Enabled Agent](#tool-enabled-agent)
3. [RAG Chatbot Example](#rag-chatbot-example)
4. [Parallel Tools Demo](#parallel-tools-demo)
5. [Production Agent Example](#production-agent-example)
6. [Advanced Integration Patterns](#advanced-integration-patterns)

## Simple Chat Example

### File: `examples/simple_example.py`

This example demonstrates the most basic usage of the ReAct agent for simple conversational interactions without tools.

### Code Walkthrough

#### 1. Basic Setup
```python
import asyncio
import os
from llm_agent import ReActAgent

async def simple_chat_example():
    # Get API key from environment
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
```

**Key Points**:
- Environment variable for API key management
- Graceful handling of missing configuration
- Async function pattern for all agent interactions

#### 2. Agent Creation
```python
    # Create agent without tools
    agent = ReActAgent(
        api_key=api_key,
        model="gpt-4",
        temperature=0.7
    )
```

**Configuration Explanation**:
- `api_key`: OpenAI API authentication
- `model`: LLM model selection (gpt-4, gpt-3.5-turbo, etc.)
- `temperature`: Controls response randomness (0.0 = deterministic, 1.0 = creative)

#### 3. Streaming Conversation
```python
    question = "What is the capital of France?"
    print(f"Question: {question}")
    print("Answer: ", end="")
    
    async for response in agent.chat(question):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
```

**Streaming Pattern**:
- `agent.chat()` returns an async generator
- Response chunks arrive in real-time
- Filter for "content" type messages
- Use `flush=True` for immediate output

#### 4. Context Preservation
```python
    # Follow-up question uses previous context
    followup = "What's the population of that city?"
    print(f"Follow-up: {followup}")
    
    async for response in agent.chat(followup):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
```

**Context Management**:
- Agent automatically maintains conversation history
- Follow-up questions reference previous responses
- No explicit context management required

### Expected Output
```
=== Simple Chat Example ===
Question: What is the capital of France?
Answer: The capital of France is Paris.

Follow-up: What's the population of that city?
Answer: Paris has a population of approximately 2.1 million people within the city proper, and about 12.3 million in the greater metropolitan area.
```

### When to Use This Pattern
- Simple Q&A applications
- Chatbots without external data needs
- Prototyping and testing
- Educational demonstrations

## Tool-Enabled Agent

### Code Walkthrough: Calculator Tool

Let's examine how to create and use tools with the agent system.

#### 1. Tool Definition
```python
from llm_agent.tools.base_tool import BaseTool
from typing import Dict, Any

class CalculatorTool(BaseTool):
    """Calculator tool for mathematical operations."""
    
    def get_schema(self) -> Dict[str, Any]:
        """Define the tool's interface for the LLM."""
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
                            "description": "The mathematical operation"
                        },
                        "a": {"type": "number", "description": "First number"},
                        "b": {"type": "number", "description": "Second number"}
                    },
                    "required": ["operation", "a", "b"]
                }
            }
        }
```

**Schema Components**:
- **Function name**: How the LLM refers to the tool
- **Description**: Helps LLM understand when to use the tool  
- **Parameters**: JSON Schema defining input validation
- **Required fields**: Ensures necessary data is provided

#### 2. Tool Implementation
```python
    async def execute(self, operation: str, a: float, b: float) -> Dict[str, Any]:
        """Execute the calculation."""
        try:
            result = {
                "add": lambda x, y: x + y,
                "subtract": lambda x, y: x - y,
                "multiply": lambda x, y: x * y,
                "divide": lambda x, y: x / y if y != 0 else None
            }[operation](a, b)
            
            if result is None:
                return {"success": False, "error": "Division by zero"}
            
            return {
                "success": True,
                "result": result,
                "operation": f"{a} {operation} {b} = {result}"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
```

**Implementation Pattern**:
- Always return a dictionary with success/error status
- Include descriptive error messages
- Provide structured results for the LLM
- Handle edge cases (division by zero)

#### 3. Agent with Tools
```python
from llm_agent.core.agent_runner import AgentRunner
from llm_agent.core.agent_state import AgentState
from llm_agent.llm.openai_client import OpenAIClient

async def tool_agent_example():
    # Initialize components
    llm_client = OpenAIClient(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"
    )
    
    # Create tools dictionary
    tools = {"calculator": CalculatorTool()}
    
    # Create agent state and runner
    state = AgentState(session_id="tool-demo")
    runner = AgentRunner(llm_client=llm_client, tools=tools)
```

**Component Architecture**:
- **OpenAIClient**: Handles LLM communication
- **AgentState**: Manages conversation context
- **AgentRunner**: Orchestrates the execution flow
- **Tools**: Dictionary mapping names to tool instances

#### 4. Tool Execution Flow
```python
    user_message = "What is 15 multiplied by 7, and then add 23?"
    
    async for event in runner.run_conversation_turn(state, user_message):
        if event.type.value == "response_chunk":
            print(event.data.get("content", ""), end="", flush=True)
        elif event.type.value == "tool_execution_start":
            tool_call = event.data["tool_call"]
            print(f"\n[Executing {tool_call.name} with {tool_call.arguments}]")
        elif event.type.value == "tool_execution_complete":
            result = event.data["tool_result"]
            print(f"[Tool result: {result.result}]")
```

**Event-Driven Processing**:
- **response_chunk**: Stream LLM text responses
- **tool_execution_start**: Tool invocation begins
- **tool_execution_complete**: Tool returns results
- Real-time visibility into agent operations

### Expected Execution Flow
```
Question: What is 15 multiplied by 7, and then add 23?
I'll help you calculate that step by step.

[Executing calculator with {'operation': 'multiply', 'a': 15, 'b': 7}]
[Tool result: {'success': True, 'result': 105, 'operation': '15 multiply 7 = 105'}]

Now I'll add 23 to that result:

[Executing calculator with {'operation': 'add', 'a': 105, 'b': 23}]
[Tool result: {'success': True, 'result': 128, 'operation': '105 add 23 = 128'}]

The answer is 128. Here's how I calculated it:
1. First: 15 × 7 = 105
2. Then: 105 + 23 = 128
```

## RAG Chatbot Example

### File: `examples/rag_chatbot.py`

This example demonstrates knowledge retrieval integration for question-answering over documents.

### Code Walkthrough

#### 1. Knowledge Setup
```python
from llm_agent.knowledge.knowledge_retriever import KnowledgeRetriever
from llm_agent.knowledge.document_processor import DocumentProcessor

async def setup_knowledge_base():
    """Initialize knowledge base with sample documents."""
    # Create document processor
    doc_processor = DocumentProcessor()
    
    # Sample documents
    documents = [
        {
            "id": "doc1",
            "title": "Python Programming Basics",
            "content": "Python is a high-level programming language..."
        },
        {
            "id": "doc2", 
            "title": "Machine Learning Introduction",
            "content": "Machine learning is a subset of artificial intelligence..."
        }
    ]
    
    # Process and index documents
    processed_docs = []
    for doc in documents:
        processed = await doc_processor.process_document(doc)
        processed_docs.extend(processed)
    
    return processed_docs
```

**Knowledge Base Components**:
- **DocumentProcessor**: Handles document chunking and preprocessing
- **Document structure**: ID, title, content, and metadata
- **Processing pipeline**: Chunking, embedding, and indexing

#### 2. RAG Integration
```python
from llm_agent import ReActAgent

class RAGChatbot:
    """Chatbot with knowledge retrieval capabilities."""
    
    def __init__(self, api_key: str, knowledge_docs: List[Dict]):
        self.agent = ReActAgent(api_key=api_key, model="gpt-4")
        self.knowledge_retriever = KnowledgeRetriever(knowledge_docs)
    
    async def chat_with_knowledge(self, query: str):
        """Chat with knowledge augmentation."""
        # Retrieve relevant documents
        relevant_docs = await self.knowledge_retriever.retrieve(
            query, 
            max_results=3,
            similarity_threshold=0.7
        )
        
        # Augment query with context
        if relevant_docs:
            context = "\n\n".join([
                f"Document: {doc.title}\nContent: {doc.content}"
                for doc in relevant_docs
            ])
            
            augmented_query = f"""
            Based on the following knowledge:

            {context}

            Please answer this question: {query}
            """
        else:
            augmented_query = query
        
        # Stream response
        async for response in self.agent.chat(augmented_query):
            if response.get("type") == "content":
                yield response
```

**RAG Process**:
1. **Query Analysis**: Understand user's information need
2. **Document Retrieval**: Find relevant knowledge using similarity search
3. **Context Augmentation**: Inject relevant information into prompt
4. **Response Generation**: LLM generates answer using provided context

#### 3. Usage Pattern
```python
async def rag_demo():
    """Demonstrate RAG chatbot capabilities."""
    # Setup knowledge base
    knowledge_docs = await setup_knowledge_base()
    
    # Create RAG chatbot
    chatbot = RAGChatbot(
        api_key=os.getenv("OPENAI_API_KEY"),
        knowledge_docs=knowledge_docs
    )
    
    # Ask knowledge-based questions
    questions = [
        "What is Python programming?",
        "How does machine learning work?",
        "What are the benefits of Python for ML?"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        print("Answer: ", end="")
        
        async for response in chatbot.chat_with_knowledge(question):
            print(response.get("content", ""), end="", flush=True)
```

### Expected Output
```
Question: What is Python programming?
Answer: Based on the provided knowledge, Python is a high-level programming language that is widely used for various applications including web development, data analysis, and machine learning. It's known for its simple syntax and readability, making it an excellent choice for beginners and experienced programmers alike.

Question: How does machine learning work?
Answer: According to the knowledge base, machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed. It works by using algorithms to analyze data, identify patterns, and make predictions or decisions based on that analysis.
```

## Parallel Tools Demo

### File: `examples/parallel_tools_demo.py`

This example demonstrates concurrent tool execution for improved performance.

### Code Walkthrough

#### 1. Multiple Tool Setup
```python
from llm_agent.tools.base_tool import BaseTool
import asyncio
import aiohttp

class WeatherTool(BaseTool):
    """Mock weather API tool."""
    
    async def execute(self, city: str) -> Dict[str, Any]:
        # Simulate API delay
        await asyncio.sleep(1)
        return {
            "success": True,
            "city": city,
            "temperature": "22°C",
            "condition": "Sunny"
        }

class NewsAPI(BaseTool):
    """Mock news API tool."""
    
    async def execute(self, topic: str) -> Dict[str, Any]:
        # Simulate API delay
        await asyncio.sleep(1.5)
        return {
            "success": True,
            "topic": topic,
            "headlines": [
                f"Breaking: Latest developments in {topic}",
                f"Analysis: {topic} trends this week"
            ]
        }

class StockPrice(BaseTool):
    """Mock stock price tool."""
    
    async def execute(self, symbol: str) -> Dict[str, Any]:
        # Simulate API delay
        await asyncio.sleep(0.8)
        return {
            "success": True,
            "symbol": symbol,
            "price": "$150.25",
            "change": "+2.5%"
        }
```

**Tool Characteristics**:
- **Different execution times**: Simulates real-world API variability
- **Independent operations**: Tools don't depend on each other
- **Async implementation**: Allows for concurrent execution

#### 2. Parallel Execution
```python
from llm_agent.tools.tool_executor import ParallelToolExecutor

async def parallel_demo():
    """Demonstrate parallel tool execution."""
    # Setup tools
    tools = {
        "weather": WeatherTool(),
        "news": NewsAPI(), 
        "stock": StockPrice()
    }
    
    # Create parallel executor
    executor = ParallelToolExecutor(max_concurrent=3)
    
    # Define tool calls
    tool_calls = [
        {"id": "call1", "name": "weather", "arguments": {"city": "New York"}},
        {"id": "call2", "name": "news", "arguments": {"topic": "technology"}},
        {"id": "call3", "name": "stock", "arguments": {"symbol": "AAPL"}}
    ]
    
    print("Executing tools in parallel...")
    start_time = asyncio.get_event_loop().time()
    
    # Execute all tools concurrently
    results = await executor.execute_parallel(tool_calls, tools)
    
    end_time = asyncio.get_event_loop().time()
    execution_time = end_time - start_time
    
    print(f"Completed in {execution_time:.2f} seconds")
    
    # Display results
    for call_id, result in results:
        print(f"\nResult for {call_id}:")
        print(f"Success: {result.success}")
        print(f"Data: {result.result}")
```

**Performance Benefits**:
- **Sequential execution**: Would take ~3.3 seconds (1.0 + 1.5 + 0.8)
- **Parallel execution**: Takes ~1.5 seconds (max of individual times)
- **Throughput improvement**: ~2.2x faster for this example

#### 3. Error Handling in Parallel Execution
```python
class FailingTool(BaseTool):
    """Tool that demonstrates error handling."""
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        await asyncio.sleep(0.5)
        raise Exception("API service unavailable")

async def parallel_error_demo():
    """Demonstrate error handling in parallel execution."""
    tools = {
        "weather": WeatherTool(),
        "failing": FailingTool(),
        "stock": StockPrice()
    }
    
    tool_calls = [
        {"id": "call1", "name": "weather", "arguments": {"city": "London"}},
        {"id": "call2", "name": "failing", "arguments": {}},
        {"id": "call3", "name": "stock", "arguments": {"symbol": "GOOGL"}}
    ]
    
    executor = ParallelToolExecutor(max_concurrent=3)
    results = await executor.execute_parallel(tool_calls, tools)
    
    for call_id, result in results:
        if result.success:
            print(f"✓ {call_id}: {result.result}")
        else:
            print(f"✗ {call_id}: {result.get_error()}")
```

**Error Handling Features**:
- **Isolated failures**: One tool failure doesn't affect others
- **Graceful degradation**: Successful tools continue to work
- **Error reporting**: Detailed error information for debugging

### Expected Output
```
Executing tools in parallel...
Completed in 1.52 seconds

Result for call1:
Success: True
Data: {'city': 'New York', 'temperature': '22°C', 'condition': 'Sunny'}

Result for call2:
Success: True  
Data: {'topic': 'technology', 'headlines': ['Breaking: Latest developments in technology', 'Analysis: technology trends this week']}

Result for call3:
Success: True
Data: {'symbol': 'AAPL', 'price': '$150.25', 'change': '+2.5%'}
```

## Production Agent Example

### File: `examples/phase3_production_agent.py`

This example demonstrates enterprise-grade features for production deployment.

### Code Walkthrough

#### 1. Production Configuration
```python
from llm_agent import (
    ReActAgent, CheckpointManager, MetricsTracker, 
    InterruptHandler, SecurityPolicy
)
from llm_agent.checkpoint.redis_backend import RedisCheckpointBackend
from llm_agent.metrics.usage_exporter import PrometheusExporter

class ProductionAgentConfig:
    """Production configuration with all enterprise features."""
    
    def __init__(self):
        # Checkpoint management
        self.checkpoint_backend = RedisCheckpointBackend(
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379")
        )
        self.checkpoint_manager = CheckpointManager(
            backend=self.checkpoint_backend,
            checkpoint_interval=300,  # 5 minutes
            max_checkpoints=10
        )
        
        # Usage metrics
        self.metrics_exporter = PrometheusExporter(
            endpoint="/metrics",
            port=8000
        )
        self.metrics_tracker = MetricsTracker(
            exporters=[self.metrics_exporter],
            track_costs=True,
            track_performance=True
        )
        
        # Security policies
        self.security_policy = SecurityPolicy(
            max_input_length=10000,
            allowed_file_types=[".txt", ".pdf", ".docx"],
            rate_limit_per_user=100,
            rate_limit_window=3600
        )
        
        # Interrupt handling
        self.interrupt_handler = InterruptHandler(
            oauth_timeout=300,
            user_input_timeout=600,
            max_concurrent_interrupts=5
        )
```

**Enterprise Components**:
- **CheckpointManager**: State persistence and recovery
- **MetricsTracker**: Usage monitoring and cost tracking  
- **SecurityPolicy**: Input validation and rate limiting
- **InterruptHandler**: OAuth and user interaction flows

#### 2. Production Agent Class
```python
class ProductionAgent:
    """Enterprise-ready agent with full production features."""
    
    def __init__(self, config: ProductionAgentConfig):
        self.config = config
        
        # Initialize core agent
        self.agent = ReActAgent(
            api_key=os.getenv("OPENAI_API_KEY"),
            model="gpt-4",
            checkpoint_manager=config.checkpoint_manager,
            metrics_tracker=config.metrics_tracker,
            security_policy=config.security_policy,
            interrupt_handler=config.interrupt_handler
        )
        
        # Setup enterprise tools
        self._setup_enterprise_tools()
        
        # Configure monitoring
        self._setup_monitoring()
    
    def _setup_enterprise_tools(self):
        """Configure enterprise-grade tools."""
        # Database integration
        self.agent.add_tool("database", DatabaseTool(
            connection_string=os.getenv("DB_CONNECTION"),
            max_connections=10,
            query_timeout=30
        ))
        
        # File processing
        self.agent.add_tool("file_processor", FileProcessorTool(
            allowed_types=self.config.security_policy.allowed_file_types,
            max_file_size=10 * 1024 * 1024,  # 10MB
            virus_scan_endpoint=os.getenv("VIRUS_SCAN_URL")
        ))
        
        # API integration with authentication
        self.agent.add_tool("external_api", ExternalAPITool(
            oauth_config={
                "client_id": os.getenv("OAUTH_CLIENT_ID"),
                "client_secret": os.getenv("OAUTH_CLIENT_SECRET"),
                "token_url": os.getenv("OAUTH_TOKEN_URL")
            }
        ))
    
    def _setup_monitoring(self):
        """Configure production monitoring."""
        # Health checks
        self.agent.register_health_check("database", self._check_database_health)
        self.agent.register_health_check("redis", self._check_redis_health)
        
        # Alerting
        self.agent.register_alert_handler("high_error_rate", self._handle_high_errors)
        self.agent.register_alert_handler("high_latency", self._handle_high_latency)
    
    async def _check_database_health(self) -> Dict[str, Any]:
        """Check database connectivity."""
        try:
            # Database health check logic
            return {"status": "healthy", "response_time": "25ms"}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}
    
    async def _handle_high_errors(self, alert_data: Dict[str, Any]):
        """Handle high error rate alerts."""
        # Alert handling logic
        await self._send_alert("High error rate detected", alert_data)
```

#### 3. Resumable Execution
```python
async def resumable_conversation_demo():
    """Demonstrate checkpoint and resume functionality."""
    config = ProductionAgentConfig()
    agent = ProductionAgent(config)
    
    # Start conversation with checkpointing
    session_id = "production-session-123"
    
    print("Starting conversation with checkpointing...")
    
    # First part of conversation
    async for response in agent.chat(
        "Please analyze the quarterly sales data and prepare a summary report",
        session_id=session_id,
        enable_checkpointing=True
    ):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
        elif response.get("type") == "checkpoint_saved":
            print(f"\n[Checkpoint saved: {response['checkpoint_id']}]")
    
    print("\n\nSimulating interruption and resume...")
    
    # Resume from checkpoint
    restored_session = await agent.restore_from_checkpoint(session_id)
    
    # Continue conversation
    async for response in agent.chat(
        "Also include regional breakdown in the report",
        session_id=session_id,
        restore_from_checkpoint=True
    ):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
```

#### 4. Usage Metrics and Monitoring
```python
async def monitoring_demo():
    """Demonstrate production monitoring capabilities."""
    config = ProductionAgentConfig()
    agent = ProductionAgent(config)
    
    # Run some conversations to generate metrics
    conversations = [
        "What's the weather like today?",
        "Calculate the ROI for our marketing campaign",
        "Generate a customer segmentation analysis"
    ]
    
    for query in conversations:
        async for _ in agent.chat(query):
            pass  # Just execute to generate metrics
    
    # Retrieve usage metrics
    metrics = await agent.get_usage_metrics(
        start_time=datetime.utcnow() - timedelta(hours=1),
        end_time=datetime.utcnow(),
        group_by="user_id"
    )
    
    print("Usage Metrics:")
    print(f"Total tokens: {metrics['total_tokens']}")
    print(f"Total cost: ${metrics['total_cost']:.4f}")
    print(f"Average latency: {metrics['avg_latency']:.2f}ms")
    print(f"Success rate: {metrics['success_rate']:.1%}")
    
    # Cost breakdown
    print("\nCost Breakdown:")
    for model, cost in metrics['cost_by_model'].items():
        print(f"  {model}: ${cost:.4f}")
    
    # Performance metrics
    print("\nPerformance Metrics:")
    print(f"  95th percentile latency: {metrics['p95_latency']:.2f}ms")
    print(f"  Tool execution time: {metrics['tool_execution_time']:.2f}ms")
    print(f"  Context management time: {metrics['context_time']:.2f}ms")
```

### Expected Production Output
```
Starting conversation with checkpointing...
I'll analyze your quarterly sales data and prepare a comprehensive summary report.

[Checkpoint saved: ckpt_20241205_143052_abc123]

Let me start by examining the data structure and key metrics...

Simulating interruption and resume...
[Restored from checkpoint: ckpt_20241205_143052_abc123]

I'll now include the regional breakdown in the report as requested...

Usage Metrics:
Total tokens: 2,450
Total cost: $0.0735
Average latency: 1,234.56ms
Success rate: 98.5%

Cost Breakdown:
  gpt-4: $0.0680
  gpt-3.5-turbo: $0.0055

Performance Metrics:
  95th percentile latency: 2,100.00ms
  Tool execution time: 456.78ms
  Context management time: 123.45ms
```

## Advanced Integration Patterns

### WebSocket Integration

```python
import websockets
import json
from typing import AsyncGenerator

class WebSocketAgent:
    """Agent with WebSocket streaming support."""
    
    def __init__(self, agent: ReActAgent):
        self.agent = agent
        self.connections = set()
    
    async def handle_websocket_connection(self, websocket, path):
        """Handle WebSocket client connections."""
        self.connections.add(websocket)
        try:
            async for message in websocket:
                data = json.loads(message)
                
                if data["type"] == "chat":
                    await self._handle_chat_message(websocket, data)
                elif data["type"] == "interrupt":
                    await self._handle_interrupt(websocket, data)
                    
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.connections.remove(websocket)
    
    async def _handle_chat_message(self, websocket, data):
        """Process chat message and stream response."""
        message = data["message"]
        session_id = data.get("session_id", "default")
        
        async for response in self.agent.chat(message, session_id=session_id):
            await websocket.send(json.dumps({
                "type": "response",
                "data": response,
                "session_id": session_id
            }))
    
    async def start_server(self, host="localhost", port=8765):
        """Start WebSocket server."""
        server = await websockets.serve(
            self.handle_websocket_connection,
            host,
            port
        )
        print(f"WebSocket server started on ws://{host}:{port}")
        await server.wait_closed()

# Usage
async def websocket_demo():
    """Start WebSocket agent server."""
    agent = ReActAgent(api_key=os.getenv("OPENAI_API_KEY"))
    ws_agent = WebSocketAgent(agent)
    await ws_agent.start_server()
```

### FastAPI Integration

```python
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import asyncio

app = FastAPI(title="ReAct Agent API", version="1.0.0")

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    stream: bool = True

class ChatResponse(BaseModel):
    response: str
    session_id: str
    metadata: dict

# Initialize agent
agent = ReActAgent(api_key=os.getenv("OPENAI_API_KEY"))

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint with streaming support."""
    if request.stream:
        return StreamingResponse(
            stream_chat_response(request.message, request.session_id),
            media_type="text/plain"
        )
    else:
        response = await agent.chat_complete(
            request.message,
            session_id=request.session_id
        )
        return ChatResponse(
            response=response["content"],
            session_id=request.session_id,
            metadata=response.get("metadata", {})
        )

async def stream_chat_response(message: str, session_id: str):
    """Stream chat response for FastAPI."""
    async for response in agent.chat(message, session_id=session_id):
        if response.get("type") == "content":
            yield response.get("content", "")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

@app.get("/metrics")
async def get_metrics():
    """Get usage metrics."""
    metrics = await agent.get_usage_metrics()
    return metrics

# Run with: uvicorn main:app --reload
```

### Database Integration Example

```python
import asyncpg
from typing import List, Dict, Any

class DatabaseAgent:
    """Agent with database integration for persistent conversations."""
    
    def __init__(self, agent: ReActAgent, db_url: str):
        self.agent = agent
        self.db_url = db_url
        self.pool = None
    
    async def initialize(self):
        """Initialize database connection pool."""
        self.pool = await asyncpg.create_pool(self.db_url)
        await self._create_tables()
    
    async def _create_tables(self):
        """Create necessary database tables."""
        async with self.pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    session_id VARCHAR PRIMARY KEY,
                    user_id VARCHAR,
                    created_at TIMESTAMP DEFAULT NOW(),
                    updated_at TIMESTAMP DEFAULT NOW(),
                    metadata JSONB
                )
            """)
            
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id SERIAL PRIMARY KEY,
                    session_id VARCHAR REFERENCES conversations(session_id),
                    role VARCHAR NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """)
    
    async def chat_with_persistence(
        self,
        message: str,
        session_id: str,
        user_id: str = None
    ):
        """Chat with database persistence."""
        # Load conversation history
        await self._load_conversation_history(session_id)
        
        # Save user message
        await self._save_message(session_id, "user", message)
        
        # Generate response
        full_response = ""
        async for response in self.agent.chat(message, session_id=session_id):
            if response.get("type") == "content":
                content = response.get("content", "")
                full_response += content
                yield response
        
        # Save assistant response
        await self._save_message(session_id, "assistant", full_response)
    
    async def _load_conversation_history(self, session_id: str):
        """Load conversation history from database."""
        async with self.pool.acquire() as conn:
            messages = await conn.fetch("""
                SELECT role, content, metadata, created_at
                FROM messages
                WHERE session_id = $1
                ORDER BY created_at ASC
            """, session_id)
            
            # Reconstruct conversation in agent
            for msg in messages:
                self.agent.add_message_to_history(
                    role=msg["role"],
                    content=msg["content"],
                    metadata=msg["metadata"],
                    session_id=session_id
                )
    
    async def _save_message(self, session_id: str, role: str, content: str, metadata: Dict = None):
        """Save message to database."""
        async with self.pool.acquire() as conn:
            # Ensure conversation exists
            await conn.execute("""
                INSERT INTO conversations (session_id, updated_at)
                VALUES ($1, NOW())
                ON CONFLICT (session_id) DO UPDATE SET updated_at = NOW()
            """, session_id)
            
            # Save message
            await conn.execute("""
                INSERT INTO messages (session_id, role, content, metadata)
                VALUES ($1, $2, $3, $4)
            """, session_id, role, content, json.dumps(metadata or {}))

# Usage
async def database_agent_demo():
    """Demonstrate database-integrated agent."""
    agent = ReActAgent(api_key=os.getenv("OPENAI_API_KEY"))
    db_agent = DatabaseAgent(agent, os.getenv("DATABASE_URL"))
    
    await db_agent.initialize()
    
    # Persistent conversation
    session_id = "persistent-session-001"
    
    async for response in db_agent.chat_with_persistence(
        "Remember that my favorite color is blue",
        session_id=session_id
    ):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
    
    print("\n\nLater conversation:")
    
    async for response in db_agent.chat_with_persistence(
        "What's my favorite color?",
        session_id=session_id
    ):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
```

## Best Practices Summary

### Performance Optimization
1. **Use connection pooling** for external APIs
2. **Implement caching** for repeated queries  
3. **Enable parallel tool execution** when possible
4. **Optimize context window management**

### Error Handling
1. **Implement graceful degradation** for tool failures
2. **Use structured error responses** with clear messages
3. **Add retry logic** with exponential backoff
4. **Monitor error rates** and alert on anomalies

### Security
1. **Validate all inputs** before processing
2. **Sanitize outputs** to prevent injection attacks
3. **Implement rate limiting** per user/session
4. **Use secure storage** for sensitive data

### Production Deployment
1. **Enable comprehensive logging** and monitoring
2. **Implement health checks** for all dependencies
3. **Use checkpointing** for long-running processes
4. **Configure alerting** for critical failures

### Testing
1. **Mock external dependencies** in unit tests
2. **Test error scenarios** and edge cases
3. **Validate performance** under load
4. **Test recovery mechanisms** after failures

These examples demonstrate the progression from simple chat interactions to enterprise-grade production deployments, providing practical patterns for implementing robust ReAct agent systems.