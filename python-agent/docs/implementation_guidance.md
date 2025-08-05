# Implementation Guidance

## Overview

This document provides comprehensive guidance for implementing, extending, and customizing the Python ReAct Agent system. It covers best practices, common patterns, and detailed implementation strategies for different use cases.

## Table of Contents

1. [Architecture Guidelines](#architecture-guidelines)
2. [Custom Tool Development](#custom-tool-development)
3. [Agent Customization](#agent-customization)
4. [Production Deployment](#production-deployment)
5. [Performance Optimization](#performance-optimization)
6. [Error Handling Strategies](#error-handling-strategies)
7. [Testing Approaches](#testing-approaches)
8. [Security Considerations](#security-considerations)

## Architecture Guidelines

### 1. Component Design Principles

#### Single Responsibility
Each component should have a single, well-defined responsibility:

```python
# Good: Focused responsibility
class TokenCounter:
    """Handles token counting for different models."""
    
    def count_tokens(self, text: str, model: str) -> int:
        # Token counting logic
        pass
    
    def estimate_tokens(self, messages: List[Dict]) -> int:
        # Message token estimation
        pass

# Avoid: Multiple responsibilities
class ContextManagerAndValidator:  # Too many responsibilities
    def count_tokens(self, text: str) -> int: pass
    def validate_schema(self, data: Dict) -> bool: pass
    def compress_messages(self, messages: List) -> List: pass
```

#### Dependency Injection
Use dependency injection for better testability and flexibility:

```python
# Good: Dependencies injected
class AgentRunner:
    def __init__(
        self,
        llm_client: OpenAIClient,
        context_manager: ContextManager,
        tools: Optional[Dict[str, BaseTool]] = None
    ):
        self.llm_client = llm_client
        self.context_manager = context_manager
        self.tools = tools or {}

# Avoid: Hard-coded dependencies
class AgentRunner:
    def __init__(self):
        self.llm_client = OpenAIClient()  # Hard-coded
        self.context_manager = ContextManager()  # Hard-coded
```

#### Async/Await Pattern
Maintain async patterns throughout for non-blocking execution:

```python
# Good: Proper async implementation
class BaseTool:
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Async execution for non-blocking operations."""
        pass
    
    async def safe_execute(self, **kwargs) -> Dict[str, Any]:
        """Wrapper with error handling."""
        try:
            return await self.execute(**kwargs)
        except Exception as e:
            return {"success": False, "error": str(e)}

# Avoid: Mixing sync and async
class BadTool:
    def execute(self, **kwargs):  # Sync method in async context
        return {"result": "blocking operation"}
```

### 2. Event-Driven Architecture

#### Event Design
Design events to be informative and actionable:

```python
# Good: Descriptive event with useful data
@dataclass
class AgentEvent:
    type: EventType
    data: Dict[str, Any]
    timestamp: datetime
    
    def is_terminal(self) -> bool:
        """Check if event terminates the conversation."""
        return self.type in {
            EventType.CONVERSATION_COMPLETE,
            EventType.ERROR,
            EventType.INTERRUPT
        }

# Event emission with context
yield AgentEvent(
    type=EventType.TOOL_EXECUTION_START,
    data={
        "tool_name": tool.name,
        "tool_call_id": call.id,
        "arguments": call.arguments,
        "estimated_duration": tool.estimate_duration()
    }
)
```

#### Event Handling
Implement robust event processing:

```python
async def process_agent_events(event_stream: AsyncGenerator[AgentEvent, None]):
    """Process agent events with proper error handling."""
    async for event in event_stream:
        try:
            if event.type == EventType.ERROR:
                await handle_error_event(event)
            elif event.type == EventType.TOOL_EXECUTION_START:
                await handle_tool_start(event)
            elif event.is_terminal():
                break
        except Exception as e:
            logger.error(f"Event processing failed: {e}")
            # Don't break the stream for non-critical errors
```

## Custom Tool Development

### 1. Basic Tool Implementation

#### Tool Structure
Follow this pattern for all custom tools:

```python
from llm_agent.tools.base_tool import BaseTool
from typing import Dict, Any, Optional
import asyncio

class WeatherTool(BaseTool):
    """Example weather lookup tool."""
    
    def __init__(self, api_key: str, timeout: int = 30):
        super().__init__()
        self.api_key = api_key
        self.timeout = timeout
    
    def get_schema(self) -> Dict[str, Any]:
        """Return OpenAI function calling schema."""
        return {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather information for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City name or coordinates (lat,lon)"
                        },
                        "units": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "description": "Temperature units",
                            "default": "celsius"
                        }
                    },
                    "required": ["location"]
                }
            }
        }
    
    async def execute(self, location: str, units: str = "celsius") -> Dict[str, Any]:
        """Execute weather lookup."""
        try:
            # Simulate API call with timeout
            weather_data = await asyncio.wait_for(
                self._fetch_weather(location, units),
                timeout=self.timeout
            )
            
            return {
                "success": True,
                "location": location,
                "temperature": weather_data["temperature"],
                "description": weather_data["description"],
                "units": units
            }
            
        except asyncio.TimeoutError:
            return {
                "success": False,
                "error": f"Weather service timeout after {self.timeout}s"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Weather lookup failed: {str(e)}"
            }
    
    async def _fetch_weather(self, location: str, units: str) -> Dict[str, Any]:
        """Internal method to fetch weather data."""
        # Implementation would make actual API call
        await asyncio.sleep(1)  # Simulate network delay
        return {
            "temperature": 22 if units == "celsius" else 72,
            "description": "Partly cloudy"
        }
    
    def get_info(self) -> Dict[str, Any]:
        """Return tool information for introspection."""
        return {
            "name": "get_weather",
            "description": "Weather lookup tool",
            "version": "1.0.0",
            "requires_api_key": True,
            "estimated_latency": "1-3 seconds"
        }
```

### 2. Advanced Tool Features

#### Tool with Validation
Implement custom validation logic:

```python
class DatabaseTool(BaseTool):
    """Database query tool with SQL injection protection."""
    
    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "query_database",
                "description": "Execute safe database queries",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_type": {
                            "type": "string",
                            "enum": ["select", "count", "aggregate"],
                            "description": "Type of query to execute"
                        },
                        "table": {
                            "type": "string",
                            "description": "Table name to query"
                        },
                        "conditions": {
                            "type": "object",
                            "description": "Query conditions as key-value pairs"
                        }
                    },
                    "required": ["query_type", "table"]
                }
            }
        }
    
    async def execute(self, query_type: str, table: str, conditions: Optional[Dict] = None) -> Dict[str, Any]:
        """Execute database query with validation."""
        try:
            # Validate inputs
            if not self._validate_table_name(table):
                return {"success": False, "error": "Invalid table name"}
            
            if not self._validate_query_type(query_type):
                return {"success": False, "error": "Invalid query type"}
            
            # Build and execute safe query
            query = self._build_safe_query(query_type, table, conditions or {})
            result = await self._execute_query(query)
            
            return {
                "success": True,
                "query_type": query_type,
                "table": table,
                "result": result,
                "row_count": len(result) if isinstance(result, list) else 1
            }
            
        except Exception as e:
            return {"success": False, "error": f"Database query failed: {str(e)}"}
    
    def _validate_table_name(self, table: str) -> bool:
        """Validate table name against whitelist."""
        allowed_tables = {"users", "products", "orders", "analytics"}
        return table.lower() in allowed_tables
    
    def _validate_query_type(self, query_type: str) -> bool:
        """Validate query type."""
        return query_type in {"select", "count", "aggregate"}
    
    def _build_safe_query(self, query_type: str, table: str, conditions: Dict) -> str:
        """Build parameterized query to prevent SQL injection."""
        # Implementation would use parameterized queries
        # This is a simplified example
        base_queries = {
            "select": f"SELECT * FROM {table}",
            "count": f"SELECT COUNT(*) FROM {table}",
            "aggregate": f"SELECT AVG(*), MAX(*), MIN(*) FROM {table}"
        }
        return base_queries[query_type]
    
    async def _execute_query(self, query: str) -> List[Dict[str, Any]]:
        """Execute the database query."""
        # Mock implementation
        await asyncio.sleep(0.5)
        return [{"id": 1, "name": "Sample Data"}]
```

#### Tool with State Management
For tools that need to maintain state across calls:

```python
class SessionAwareTool(BaseTool):
    """Tool that maintains session state."""
    
    def __init__(self):
        super().__init__()
        self._sessions: Dict[str, Dict[str, Any]] = {}
    
    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "manage_session",
                "description": "Manage session-specific data",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "Session identifier"},
                        "action": {
                            "type": "string",
                            "enum": ["get", "set", "clear"],
                            "description": "Action to perform"
                        },
                        "key": {"type": "string", "description": "Data key"},
                        "value": {"type": "string", "description": "Data value (for set action)"}
                    },
                    "required": ["session_id", "action"]
                }
            }
        }
    
    async def execute(self, session_id: str, action: str, key: Optional[str] = None, value: Optional[str] = None) -> Dict[str, Any]:
        """Execute session management action."""
        try:
            if session_id not in self._sessions:
                self._sessions[session_id] = {}
            
            session_data = self._sessions[session_id]
            
            if action == "get":
                if key:
                    return {
                        "success": True,
                        "session_id": session_id,
                        "key": key,
                        "value": session_data.get(key)
                    }
                else:
                    return {
                        "success": True,
                        "session_id": session_id,
                        "data": session_data
                    }
            
            elif action == "set":
                if not key or value is None:
                    return {"success": False, "error": "Key and value required for set action"}
                
                session_data[key] = value
                return {
                    "success": True,
                    "session_id": session_id,
                    "key": key,
                    "value": value
                }
            
            elif action == "clear":
                if key:
                    session_data.pop(key, None)
                    return {"success": True, "session_id": session_id, "cleared_key": key}
                else:
                    self._sessions[session_id] = {}
                    return {"success": True, "session_id": session_id, "cleared": "all"}
            
        except Exception as e:
            return {"success": False, "error": f"Session management failed: {str(e)}"}
```

### 3. Tool Registry Pattern

Create a tool registry for better organization:

```python
from typing import Type, Dict, List
from llm_agent.tools.base_tool import BaseTool

class ToolRegistry:
    """Registry for managing and discovering tools."""
    
    def __init__(self):
        self._tools: Dict[str, Type[BaseTool]] = {}
        self._categories: Dict[str, List[str]] = {}
    
    def register(self, name: str, tool_class: Type[BaseTool], category: str = "general"):
        """Register a tool class."""
        self._tools[name] = tool_class
        
        if category not in self._categories:
            self._categories[category] = []
        self._categories[category].append(name)
    
    def create_tool(self, name: str, **kwargs) -> BaseTool:
        """Create a tool instance."""
        if name not in self._tools:
            raise ValueError(f"Unknown tool: {name}")
        
        tool_class = self._tools[name]
        return tool_class(**kwargs)
    
    def get_tools_by_category(self, category: str) -> List[str]:
        """Get all tools in a category."""
        return self._categories.get(category, [])
    
    def list_all_tools(self) -> Dict[str, str]:
        """List all registered tools with their categories."""
        result = {}
        for category, tools in self._categories.items():
            for tool in tools:
                result[tool] = category
        return result

# Usage
registry = ToolRegistry()
registry.register("weather", WeatherTool, "data")
registry.register("database", DatabaseTool, "data")
registry.register("calculator", CalculatorTool, "math")

# Create tools
weather_tool = registry.create_tool("weather", api_key="your-key")
db_tool = registry.create_tool("database")
```

## Agent Customization

### 1. Custom Agent Configurations

#### Configuration Management
Use configuration objects for complex setups:

```python
from dataclasses import dataclass
from typing import Optional, Dict, Any

@dataclass
class AgentConfig:
    """Configuration for agent behavior."""
    
    # LLM Configuration
    model: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout: int = 30
    
    # Behavior Configuration
    max_iterations: int = 10
    stream_responses: bool = True
    enable_tools: bool = True
    
    # Context Management
    max_context_tokens: int = 4000
    preserve_system_messages: bool = True
    compression_ratio: float = 0.7
    
    # Security
    enable_input_validation: bool = True
    enable_output_filtering: bool = True
    allowed_tool_categories: Optional[List[str]] = None
    
    # Metrics
    track_usage: bool = True
    track_performance: bool = True
    export_metrics: bool = False

class CustomAgent(ReActAgent):
    """Custom agent with specialized behavior."""
    
    def __init__(self, config: AgentConfig, **kwargs):
        self.config = config
        
        super().__init__(
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            stream_responses=config.stream_responses,
            **kwargs
        )
        
        # Apply custom configurations
        self._setup_custom_behavior()
    
    def _setup_custom_behavior(self):
        """Setup custom agent behavior based on configuration."""
        if self.config.enable_input_validation:
            self._setup_input_validation()
        
        if self.config.track_usage:
            self._setup_usage_tracking()
        
        if self.config.allowed_tool_categories:
            self._filter_tools_by_category()
    
    def _setup_input_validation(self):
        """Setup input validation filters."""
        # Custom input validation logic
        pass
    
    def _setup_usage_tracking(self):
        """Setup usage metrics tracking."""
        # Custom usage tracking logic
        pass
    
    def _filter_tools_by_category(self):
        """Filter tools by allowed categories."""
        # Tool filtering logic
        pass
```

### 2. Custom Response Processing

#### Response Filters
Implement custom response processing:

```python
from typing import AsyncGenerator, Dict, Any
import re

class ResponseFilter:
    """Filter and transform agent responses."""
    
    def __init__(self, enable_pii_filter: bool = True, enable_content_filter: bool = True):
        self.enable_pii_filter = enable_pii_filter
        self.enable_content_filter = enable_content_filter
        
        # PII patterns
        self.pii_patterns = {
            "email": re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
            "phone": re.compile(r'\b\d{3}-\d{3}-\d{4}\b'),
            "ssn": re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
        }
    
    async def filter_response_stream(
        self, 
        response_stream: AsyncGenerator[Dict[str, Any], None]
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Filter response stream for PII and inappropriate content."""
        
        async for response in response_stream:
            if response.get("type") == "content":
                content = response.get("content", "")
                
                # Apply filters
                if self.enable_pii_filter:
                    content = self._filter_pii(content)
                
                if self.enable_content_filter:
                    content = self._filter_content(content)
                
                response["content"] = content
            
            yield response
    
    def _filter_pii(self, text: str) -> str:
        """Remove or mask PII from text."""
        filtered_text = text
        
        for pii_type, pattern in self.pii_patterns.items():
            if pii_type == "email":
                filtered_text = pattern.sub("[EMAIL_REDACTED]", filtered_text)
            elif pii_type == "phone":
                filtered_text = pattern.sub("[PHONE_REDACTED]", filtered_text)
            elif pii_type == "ssn":
                filtered_text = pattern.sub("[SSN_REDACTED]", filtered_text)
        
        return filtered_text
    
    def _filter_content(self, text: str) -> str:
        """Filter inappropriate content."""
        # Content filtering logic
        # This is a simplified example
        inappropriate_words = ["badword1", "badword2"]
        
        filtered_text = text
        for word in inappropriate_words:
            filtered_text = filtered_text.replace(word, "[FILTERED]")
        
        return filtered_text

# Usage with custom agent
class FilteredAgent(CustomAgent):
    """Agent with response filtering."""
    
    def __init__(self, config: AgentConfig, **kwargs):
        super().__init__(config, **kwargs)
        self.response_filter = ResponseFilter()
    
    async def chat(self, message: str) -> AsyncGenerator[Dict[str, Any], None]:
        """Chat with response filtering."""
        raw_stream = super().chat(message)
        filtered_stream = self.response_filter.filter_response_stream(raw_stream)
        
        async for response in filtered_stream:
            yield response
```

## Production Deployment

### 1. Configuration Management

#### Environment-based Configuration
Structure configuration for different environments:

```python
import os
from enum import Enum
from dataclasses import dataclass
from typing import Optional

class Environment(Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"

@dataclass
class DeploymentConfig:
    """Production deployment configuration."""
    
    # Environment
    environment: Environment
    debug: bool = False
    
    # API Configuration
    api_key: str
    api_base_url: Optional[str] = None
    api_timeout: int = 30
    max_retries: int = 3
    
    # Performance
    max_concurrent_requests: int = 10
    request_queue_size: int = 100
    cache_ttl: int = 300
    
    # Monitoring
    enable_metrics: bool = True
    metrics_endpoint: Optional[str] = None
    log_level: str = "INFO"
    
    # Security
    enable_rate_limiting: bool = True
    rate_limit_requests: int = 100
    rate_limit_window: int = 60
    
    # Persistence
    checkpoint_backend: str = "redis"
    checkpoint_ttl: int = 3600
    redis_url: Optional[str] = None
    
    @classmethod
    def from_environment(cls) -> "DeploymentConfig":
        """Create configuration from environment variables."""
        env_name = os.getenv("ENVIRONMENT", "development")
        environment = Environment(env_name)
        
        return cls(
            environment=environment,
            debug=environment == Environment.DEVELOPMENT,
            api_key=os.getenv("OPENAI_API_KEY", ""),
            api_base_url=os.getenv("OPENAI_API_BASE"),
            api_timeout=int(os.getenv("API_TIMEOUT", "30")),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            max_concurrent_requests=int(os.getenv("MAX_CONCURRENT_REQUESTS", "10")),
            request_queue_size=int(os.getenv("REQUEST_QUEUE_SIZE", "100")),
            cache_ttl=int(os.getenv("CACHE_TTL", "300")),
            enable_metrics=os.getenv("ENABLE_METRICS", "true").lower() == "true",
            metrics_endpoint=os.getenv("METRICS_ENDPOINT"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            enable_rate_limiting=os.getenv("ENABLE_RATE_LIMITING", "true").lower() == "true",
            rate_limit_requests=int(os.getenv("RATE_LIMIT_REQUESTS", "100")),
            rate_limit_window=int(os.getenv("RATE_LIMIT_WINDOW", "60")),
            checkpoint_backend=os.getenv("CHECKPOINT_BACKEND", "redis"),
            checkpoint_ttl=int(os.getenv("CHECKPOINT_TTL", "3600")),
            redis_url=os.getenv("REDIS_URL")
        )
```

### 2. Application Factory Pattern

Create a factory for production deployment:

```python
import asyncio
from typing import Dict, Any, Optional
from llm_agent import ReActAgent, CheckpointManager, MetricsTracker
from llm_agent.tools.base_tool import BaseTool

class AgentFactory:
    """Factory for creating production-ready agents."""
    
    @staticmethod
    async def create_production_agent(
        config: DeploymentConfig,
        tools: Optional[Dict[str, BaseTool]] = None,
        custom_system_prompt: Optional[str] = None
    ) -> ReActAgent:
        """Create a production-ready agent instance."""
        
        # Setup checkpoint manager
        checkpoint_manager = None
        if config.checkpoint_backend == "redis" and config.redis_url:
            from llm_agent.checkpoint.redis_backend import RedisCheckpointBackend
            backend = RedisCheckpointBackend(config.redis_url)
            checkpoint_manager = CheckpointManager(backend)
        
        # Setup metrics tracking
        metrics_tracker = None
        if config.enable_metrics:
            metrics_tracker = MetricsTracker(
                export_endpoint=config.metrics_endpoint,
                export_interval=60
            )
        
        # Create agent
        agent = ReActAgent(
            api_key=config.api_key,
            api_base_url=config.api_base_url,
            timeout=config.api_timeout,
            max_retries=config.max_retries,
            checkpoint_manager=checkpoint_manager,
            metrics_tracker=metrics_tracker,
            tools=tools or {}
        )
        
        # Apply production configurations
        if custom_system_prompt:
            agent.set_system_prompt(custom_system_prompt)
        
        # Setup rate limiting if enabled
        if config.enable_rate_limiting:
            agent = await AgentFactory._setup_rate_limiting(agent, config)
        
        return agent
    
    @staticmethod
    async def _setup_rate_limiting(agent: ReActAgent, config: DeploymentConfig) -> ReActAgent:
        """Setup rate limiting for the agent."""
        # Rate limiting implementation
        # This would integrate with a rate limiting library
        return agent

# Usage
async def create_agent():
    config = DeploymentConfig.from_environment()
    
    # Create custom tools
    tools = {
        "weather": WeatherTool(api_key="weather-api-key"),
        "database": DatabaseTool()
    }
    
    # Create production agent
    agent = await AgentFactory.create_production_agent(
        config=config,
        tools=tools,
        custom_system_prompt="You are a helpful production assistant."
    )
    
    return agent
```

## Performance Optimization

### 1. Caching Strategies

#### Response Caching
Implement intelligent response caching:

```python
import asyncio
import hashlib
import json
from typing import Dict, Any, Optional, AsyncGenerator
from datetime import datetime, timedelta

class ResponseCache:
    """Cache for agent responses to improve performance."""
    
    def __init__(self, ttl: int = 300, max_size: int = 1000):
        self.ttl = ttl
        self.max_size = max_size
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._access_times: Dict[str, datetime] = {}
    
    def _generate_cache_key(self, messages: List[Dict[str, Any]], tools: List[str]) -> str:
        """Generate cache key from conversation context."""
        # Create deterministic hash from messages and tools
        content = {
            "messages": messages,
            "tools": sorted(tools)  # Sort for consistency
        }
        content_str = json.dumps(content, sort_keys=True)
        return hashlib.sha256(content_str.encode()).hexdigest()
    
    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Get cached response if available and not expired."""
        if cache_key not in self._cache:
            return None
        
        # Check if expired
        if self._is_expired(cache_key):
            self._remove(cache_key)
            return None
        
        # Update access time
        self._access_times[cache_key] = datetime.utcnow()
        return self._cache[cache_key]
    
    def set(self, cache_key: str, response: Dict[str, Any]) -> None:
        """Cache response with TTL."""
        # Ensure cache size limit
        if len(self._cache) >= self.max_size:
            self._evict_oldest()
        
        self._cache[cache_key] = response
        self._access_times[cache_key] = datetime.utcnow()
    
    def _is_expired(self, cache_key: str) -> bool:
        """Check if cache entry is expired."""
        access_time = self._access_times.get(cache_key)
        if not access_time:
            return True
        
        return datetime.utcnow() - access_time > timedelta(seconds=self.ttl)
    
    def _remove(self, cache_key: str) -> None:
        """Remove cache entry."""
        self._cache.pop(cache_key, None)
        self._access_times.pop(cache_key, None)
    
    def _evict_oldest(self) -> None:
        """Evict oldest cache entry."""
        if not self._access_times:
            return
        
        oldest_key = min(self._access_times.keys(), key=lambda k: self._access_times[k])
        self._remove(oldest_key)

# Usage in agent
class CachedAgent(ReActAgent):
    """Agent with response caching."""
    
    def __init__(self, cache_ttl: int = 300, **kwargs):
        super().__init__(**kwargs)
        self.response_cache = ResponseCache(ttl=cache_ttl)
    
    async def chat(self, message: str, use_cache: bool = True) -> AsyncGenerator[Dict[str, Any], None]:
        """Chat with caching support."""
        if not use_cache:
            async for response in super().chat(message):
                yield response
            return
        
        # Generate cache key
        context = self.get_conversation_context()
        cache_key = self.response_cache._generate_cache_key(
            context.messages,
            list(self.tools.keys()) if hasattr(self, 'tools') else []
        )
        
        # Check cache
        cached_response = self.response_cache.get(cache_key)
        if cached_response:
            # Yield cached response
            for chunk in cached_response.get("chunks", []):
                yield chunk
            return
        
        # Generate new response and cache it
        response_chunks = []
        async for response in super().chat(message):
            response_chunks.append(response)
            yield response
        
        # Cache the complete response
        self.response_cache.set(cache_key, {"chunks": response_chunks})
```

### 2. Connection Pooling

#### HTTP Client Optimization
Optimize HTTP connections for external APIs:

```python
import aiohttp
import asyncio
from typing import Optional, Dict, Any

class OptimizedHTTPClient:
    """Optimized HTTP client with connection pooling."""
    
    def __init__(
        self,
        max_connections: int = 100,
        max_connections_per_host: int = 30,
        timeout: int = 30,
        keepalive_expiry: int = 30
    ):
        # Connection pooling configuration
        connector = aiohttp.TCPConnector(
            limit=max_connections,
            limit_per_host=max_connections_per_host,
            keepalive_timeout=keepalive_expiry,
            enable_cleanup_closed=True
        )
        
        # Timeout configuration
        timeout_config = aiohttp.ClientTimeout(total=timeout)
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout_config
        )
    
    async def post(self, url: str, data: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Make optimized POST request."""
        async with self.session.post(url, json=data, headers=headers) as response:
            response.raise_for_status()
            return await response.json()
    
    async def get(self, url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Make optimized GET request."""
        async with self.session.get(url, params=params, headers=headers) as response:
            response.raise_for_status()
            return await response.json()
    
    async def close(self):
        """Close the session and cleanup connections."""
        await self.session.close()
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

# Usage in tools
class OptimizedAPITool(BaseTool):
    """Tool using optimized HTTP client."""
    
    def __init__(self, api_key: str):
        super().__init__()
        self.api_key = api_key
        self.http_client = OptimizedHTTPClient()
    
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute API call with optimized client."""
        try:
            response = await self.http_client.post(
                url="https://api.example.com/data",
                data=kwargs,
                headers={"Authorization": f"Bearer {self.api_key}"}
            )
            return {"success": True, "data": response}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def cleanup(self):
        """Cleanup HTTP client."""
        await self.http_client.close()
```

## Error Handling Strategies

### 1. Comprehensive Error Handling

#### Error Classification
Implement structured error handling:

```python
from enum import Enum
from typing import Optional, Dict, Any, Type
import logging

class ErrorSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class ErrorCategory(Enum):
    NETWORK = "network"
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    VALIDATION = "validation"
    TOOL_EXECUTION = "tool_execution"
    LLM_ERROR = "llm_error"
    SYSTEM = "system"

@dataclass
class ErrorContext:
    """Context information for errors."""
    
    category: ErrorCategory
    severity: ErrorSeverity
    message: str
    details: Optional[Dict[str, Any]] = None
    retry_after: Optional[int] = None
    recovery_suggestions: Optional[List[str]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category.value,
            "severity": self.severity.value,
            "message": self.message,
            "details": self.details or {},
            "retry_after": self.retry_after,
            "recovery_suggestions": self.recovery_suggestions or []
        }

class ErrorHandler:
    """Centralized error handling system."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self._error_counters: Dict[str, int] = {}
        self._recovery_strategies: Dict[ErrorCategory, callable] = {}
    
    def register_recovery_strategy(self, category: ErrorCategory, strategy: callable):
        """Register recovery strategy for error category."""
        self._recovery_strategies[category] = strategy
    
    async def handle_error(
        self,
        error: Exception,
        context: ErrorContext,
        agent_state: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Handle error with appropriate strategy."""
        
        # Log error
        self._log_error(error, context)
        
        # Update error counters
        error_key = f"{context.category.value}:{context.severity.value}"
        self._error_counters[error_key] = self._error_counters.get(error_key, 0) + 1
        
        # Apply recovery strategy
        recovery_result = await self._apply_recovery_strategy(error, context, agent_state)
        
        return {
            "error_handled": True,
            "error_context": context.to_dict(),
            "recovery_result": recovery_result,
            "error_count": self._error_counters[error_key]
        }
    
    def _log_error(self, error: Exception, context: ErrorContext):
        """Log error with appropriate level."""
        log_level = {
            ErrorSeverity.LOW: logging.INFO,
            ErrorSeverity.MEDIUM: logging.WARNING,
            ErrorSeverity.HIGH: logging.ERROR,
            ErrorSeverity.CRITICAL: logging.CRITICAL
        }[context.severity]
        
        self.logger.log(
            log_level,
            f"[{context.category.value}] {context.message}: {str(error)}",
            extra={
                "error_category": context.category.value,
                "error_severity": context.severity.value,
                "error_details": context.details
            }
        )
    
    async def _apply_recovery_strategy(
        self,
        error: Exception,
        context: ErrorContext,
        agent_state: Optional[Any]
    ) -> Dict[str, Any]:
        """Apply registered recovery strategy."""
        
        if context.category in self._recovery_strategies:
            strategy = self._recovery_strategies[context.category]
            try:
                return await strategy(error, context, agent_state)
            except Exception as recovery_error:
                self.logger.error(f"Recovery strategy failed: {recovery_error}")
                return {"recovery_failed": True, "recovery_error": str(recovery_error)}
        
        return {"recovery_strategy": "none", "recovered": False}

# Usage
error_handler = ErrorHandler()

# Register recovery strategies
async def network_error_recovery(error: Exception, context: ErrorContext, agent_state: Any) -> Dict[str, Any]:
    """Recovery strategy for network errors."""
    # Implement exponential backoff retry
    retry_delay = min(2 ** context.details.get("retry_count", 0), 60)
    await asyncio.sleep(retry_delay)
    return {"recovery_action": "retry", "delay": retry_delay}

async def rate_limit_recovery(error: Exception, context: ErrorContext, agent_state: Any) -> Dict[str, Any]:
    """Recovery strategy for rate limit errors."""
    # Wait for rate limit reset
    retry_after = context.retry_after or 60
    await asyncio.sleep(retry_after)
    return {"recovery_action": "retry_after_delay", "delay": retry_after}

error_handler.register_recovery_strategy(ErrorCategory.NETWORK, network_error_recovery)
error_handler.register_recovery_strategy(ErrorCategory.RATE_LIMIT, rate_limit_recovery)
```

## Testing Approaches

### 1. Unit Testing Patterns

#### Mock-based Testing
Test components in isolation:

```python
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from llm_agent.core.agent_runner import AgentRunner
from llm_agent.core.agent_state import AgentState
from llm_agent.events.agent_events import AgentEvent, EventType

class TestAgentRunner:
    """Test suite for AgentRunner."""
    
    @pytest.fixture
    def mock_llm_client(self):
        """Mock LLM client for testing."""
        client = AsyncMock()
        client.create_streaming_completion.return_value = self._mock_streaming_response()
        return client
    
    @pytest.fixture
    def mock_tools(self):
        """Mock tools for testing."""
        tool = AsyncMock()
        tool.get_schema.return_value = {
            "type": "function",
            "function": {
                "name": "test_tool",
                "description": "A test tool",
                "parameters": {"type": "object", "properties": {}}
            }
        }
        tool.safe_execute.return_value = {"success": True, "result": "test result"}
        return {"test_tool": tool}
    
    async def _mock_streaming_response(self):
        """Generate mock streaming response."""
        yield {"content": "Hello"}
        yield {"content": " world"}
        yield {"content": "!"}
    
    @pytest.mark.asyncio
    async def test_basic_conversation_turn(self, mock_llm_client, mock_tools):
        """Test basic conversation turn without tools."""
        # Setup
        runner = AgentRunner(llm_client=mock_llm_client)
        context = AgentState(session_id="test-session")
        
        # Execute
        events = []
        async for event in runner.run_conversation_turn(context, "Hello"):
            events.append(event)
        
        # Verify
        assert len(events) > 0
        assert any(event.type == EventType.CONVERSATION_START for event in events)
        assert any(event.type == EventType.RESPONSE_CHUNK for event in events)
        assert any(event.type == EventType.CONVERSATION_COMPLETE for event in events)
    
    @pytest.mark.asyncio
    async def test_tool_execution_flow(self, mock_llm_client, mock_tools):
        """Test tool execution in conversation turn."""
        # Setup - mock LLM to return tool calls
        mock_llm_client.create_streaming_completion.return_value = self._mock_tool_call_response()
        runner = AgentRunner(llm_client=mock_llm_client, tools=mock_tools)
        context = AgentState(session_id="test-session")
        
        # Execute
        events = []
        async for event in runner.run_conversation_turn(context, "Use test tool"):
            events.append(event)
        
        # Verify
        tool_events = [e for e in events if e.type == EventType.TOOL_EXECUTION_START]
        assert len(tool_events) > 0
        
        completion_events = [e for e in events if e.type == EventType.TOOL_EXECUTION_COMPLETE]
        assert len(completion_events) > 0
    
    async def _mock_tool_call_response(self):
        """Generate mock tool call response."""
        yield {
            "tool_calls": [{
                "id": "test_call_1",
                "name": "test_tool",
                "arguments": {}
            }]
        }
```

### 2. Integration Testing

#### End-to-End Testing
Test complete workflows:

```python
import pytest
import asyncio
from llm_agent import ReActAgent
from llm_agent.tools.base_tool import BaseTool
from typing import Dict, Any

class MockCalculatorTool(BaseTool):
    """Mock calculator for integration testing."""
    
    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Perform calculation",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Math expression"}
                    },
                    "required": ["expression"]
                }
            }
        }
    
    async def execute(self, expression: str) -> Dict[str, Any]:
        """Execute calculation."""
        # Simple mock implementation
        if expression == "2 + 2":
            return {"success": True, "result": 4}
        return {"success": True, "result": "calculated"}

class TestAgentIntegration:
    """Integration tests for agent workflows."""
    
    @pytest.fixture
    def agent_with_tools(self):
        """Create agent with mock tools for testing."""
        tools = {"calculate": MockCalculatorTool()}
        
        # Use mock API key for testing
        agent = ReActAgent(
            api_key="test-key",
            model="gpt-3.5-turbo",
            tools=tools,
            stream_responses=False  # Easier for testing
        )
        return agent
    
    @pytest.mark.asyncio
    @pytest.mark.integration
    async def test_simple_calculation_workflow(self, agent_with_tools):
        """Test complete calculation workflow."""
        # Mock the LLM client to return tool calls
        with patch.object(agent_with_tools.llm_client, 'generate_response') as mock_response:
            # Setup mock to return tool call
            mock_response.return_value = MagicMock()
            mock_response.return_value.choices[0].message.tool_calls = [
                MagicMock(
                    id="call_123",
                    function=MagicMock(
                        name="calculate",
                        arguments='{"expression": "2 + 2"}'
                    )
                )
            ]
            mock_response.return_value.choices[0].message.content = None
            
            # Execute workflow
            result = await agent_with_tools.chat_complete("What is 2 + 2?")
            
            # Verify results
            assert "success" in result
            mock_response.assert_called()
    
    @pytest.mark.asyncio 
    @pytest.mark.integration
    async def test_multi_turn_conversation_memory(self, agent_with_tools):
        """Test conversation memory across multiple turns."""
        # First turn
        await agent_with_tools.chat_complete("My name is Alice")
        
        # Second turn - should remember name
        result = await agent_with_tools.chat_complete("What is my name?")
        
        # Verify memory (this would require actual LLM integration)
        assert result is not None
    
    @pytest.mark.asyncio
    @pytest.mark.integration
    async def test_error_recovery_workflow(self, agent_with_tools):
        """Test error handling and recovery."""
        # Create a tool that fails
        class FailingTool(BaseTool):
            def get_schema(self):
                return {
                    "type": "function",
                    "function": {"name": "fail", "description": "Always fails"}
                }
            
            async def execute(self, **kwargs):
                raise Exception("Tool failure")
        
        agent_with_tools.tools["fail"] = FailingTool()
        
        # Test that agent handles tool failure gracefully
        with patch.object(agent_with_tools.llm_client, 'generate_response') as mock_response:
            mock_response.return_value.choices[0].message.tool_calls = [
                MagicMock(id="call_123", function=MagicMock(name="fail", arguments="{}"))
            ]
            
            # Should not raise exception
            result = await agent_with_tools.chat_complete("Use the failing tool")
            assert result is not None
```

## Security Considerations

### 1. Input Validation

#### Sanitization Strategies
Implement comprehensive input validation:

```python
import re
import html
from typing import Any, Dict, List, Optional

class InputValidator:
    """Validate and sanitize user inputs."""
    
    def __init__(self):
        # Define dangerous patterns
        self.sql_injection_patterns = [
            r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|EXEC|EXECUTE)\b)",
            r"(;|\||&|`|\$\(|\$\{)",
            r"(\'|\"|<|>)"
        ]
        
        self.xss_patterns = [
            r"<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>",
            r"javascript:",
            r"on\w+\s*=",
            r"<iframe\b[^<]*(?:(?!<\/iframe>)<[^<]*)*<\/iframe>"
        ]
        
        self.command_injection_patterns = [
            r"(\||&|;|`|\$\(|\$\{)",
            r"(rm\s|cat\s|ls\s|ps\s|kill\s|sudo\s)",
            r"\.\./",
            r"/etc/passwd",
            r"/bin/sh"
        ]
    
    def validate_user_input(self, user_input: str) -> Dict[str, Any]:
        """Validate user input for security threats."""
        issues = []
        sanitized_input = user_input
        
        # Check for SQL injection
        if self._check_patterns(user_input, self.sql_injection_patterns):
            issues.append("potential_sql_injection")
            sanitized_input = self._sanitize_sql(sanitized_input)
        
        # Check for XSS
        if self._check_patterns(user_input, self.xss_patterns):
            issues.append("potential_xss")
            sanitized_input = self._sanitize_xss(sanitized_input)
        
        # Check for command injection
        if self._check_patterns(user_input, self.command_injection_patterns):
            issues.append("potential_command_injection")
            sanitized_input = self._sanitize_commands(sanitized_input)
        
        # Length validation
        if len(user_input) > 10000:
            issues.append("input_too_long")
            sanitized_input = sanitized_input[:10000]
        
        return {
            "original_input": user_input,
            "sanitized_input": sanitized_input,
            "security_issues": issues,
            "is_safe": len(issues) == 0
        }
    
    def _check_patterns(self, text: str, patterns: List[str]) -> bool:
        """Check if text matches any dangerous patterns."""
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def _sanitize_sql(self, text: str) -> str:
        """Sanitize potential SQL injection attempts."""
        # Remove or escape SQL keywords and special characters
        dangerous_sql = ["SELECT", "INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER"]
        sanitized = text
        
        for keyword in dangerous_sql:
            sanitized = re.sub(
                rf"\b{keyword}\b",
                f"[{keyword}]",
                sanitized,
                flags=re.IGNORECASE
            )
        
        # Escape special characters
        sanitized = sanitized.replace("'", "''")
        sanitized = sanitized.replace(";", "\\;")
        
        return sanitized
    
    def _sanitize_xss(self, text: str) -> str:
        """Sanitize potential XSS attempts."""
        # HTML escape
        sanitized = html.escape(text)
        
        # Remove script tags
        sanitized = re.sub(r"<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>", "", sanitized, flags=re.IGNORECASE)
        
        # Remove javascript: URLs
        sanitized = re.sub(r"javascript:", "blocked:", sanitized, flags=re.IGNORECASE)
        
        return sanitized
    
    def _sanitize_commands(self, text: str) -> str:
        """Sanitize potential command injection attempts."""
        # Remove dangerous characters
        dangerous_chars = ["|", "&", ";", "`", "$"]
        sanitized = text
        
        for char in dangerous_chars:
            sanitized = sanitized.replace(char, f"[{char}]")
        
        # Remove path traversal attempts
        sanitized = sanitized.replace("../", "[../]")
        
        return sanitized

# Usage in agent
class SecureAgent(ReActAgent):
    """Agent with enhanced security validation."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.input_validator = InputValidator()
    
    async def chat(self, message: str) -> AsyncGenerator[Dict[str, Any], None]:
        """Chat with input validation."""
        # Validate input
        validation_result = self.input_validator.validate_user_input(message)
        
        if not validation_result["is_safe"]:
            # Log security issues
            logger.warning(
                f"Security issues detected: {validation_result['security_issues']}"
            )
            
            # Optionally reject or sanitize
            if "potential_command_injection" in validation_result["security_issues"]:
                yield {
                    "type": "error",
                    "content": "Input rejected due to security policy",
                    "security_issues": validation_result["security_issues"]
                }
                return
        
        # Use sanitized input
        sanitized_message = validation_result["sanitized_input"]
        async for response in super().chat(sanitized_message):
            yield response
```

This implementation guidance provides comprehensive coverage of advanced patterns, production considerations, and best practices for the Python ReAct Agent system. Developers can use these patterns to build robust, secure, and performant agent applications.