#!/usr/bin/env python3
"""Demonstration of parallel tool execution capabilities."""

import asyncio
import os
import time
from typing import Dict, Any

from llm_agent import ReActAgent
from llm_agent.tools import BaseTool, ParallelToolExecutor
from llm_agent.events.agent_events import ToolCall


class APICallTool(BaseTool):
    """Simulates an API call tool with configurable delay."""
    
    def __init__(self, api_name: str, delay_seconds: float = 1.0):
        super().__init__(
            name=f"call_{api_name.lower()}",
            description=f"Make API call to {api_name} service"
        )
        self.api_name = api_name
        self.delay_seconds = delay_seconds
    
    async def execute(self, query: str, **kwargs) -> Dict[str, Any]:
        """Simulate API call with delay."""
        start_time = time.time()
        
        # Simulate API call delay
        await asyncio.sleep(self.delay_seconds)
        
        # Mock response based on API type
        if "weather" in self.api_name.lower():
            result = {
                "temperature": "72°F",
                "condition": "sunny", 
                "location": query,
                "humidity": "45%"
            }
        elif "news" in self.api_name.lower():
            result = {
                "headlines": [
                    f"Breaking: {query} related news story",
                    f"Analysis: {query} market trends",
                    f"Update: {query} latest developments"
                ],
                "source": self.api_name
            }
        elif "stock" in self.api_name.lower():
            result = {
                "symbol": query.upper(),
                "price": "$123.45",
                "change": "+2.34%",
                "volume": "1.2M"
            }
        else:
            result = {
                "query": query,
                "api": self.api_name,
                "data": f"Mock data from {self.api_name} for '{query}'"
            }
        
        execution_time = time.time() - start_time
        
        return {
            "success": True,
            "result": result,
            "content": f"{self.api_name} API returned: {result}",
            "execution_time": execution_time
        }
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": f"Query parameter for {self.api_name} API"
                        }
                    },
                    "required": ["query"]
                }
            }
        }


class DatabaseQueryTool(BaseTool):
    """Simulates database query tool."""
    
    def __init__(self, db_name: str, delay_seconds: float = 0.5):
        super().__init__(
            name=f"query_{db_name.lower()}_db",
            description=f"Query {db_name} database"
        )
        self.db_name = db_name
        self.delay_seconds = delay_seconds
    
    async def execute(self, table: str, conditions: str = "", limit: int = 10) -> Dict[str, Any]:
        """Simulate database query."""
        start_time = time.time()
        
        # Simulate query execution time
        await asyncio.sleep(self.delay_seconds)
        
        # Mock query results
        mock_results = []
        for i in range(min(limit, 5)):  # Return up to 5 mock results
            mock_results.append({
                "id": i + 1,
                "name": f"Record_{i + 1}",
                "value": f"Data from {table}",
                "timestamp": "2024-01-01T12:00:00Z"
            })
        
        execution_time = time.time() - start_time
        
        return {
            "success": True,
            "result": {
                "database": self.db_name,
                "table": table,
                "conditions": conditions,
                "results": mock_results,
                "count": len(mock_results)
            },
            "content": f"Found {len(mock_results)} records in {self.db_name}.{table}",
            "execution_time": execution_time
        }
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "table": {
                            "type": "string",
                            "description": "Database table to query"
                        },
                        "conditions": {
                            "type": "string",
                            "description": "Query conditions (WHERE clause)",
                            "default": ""
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of results",
                            "default": 10
                        }
                    },
                    "required": ["table"]
                }
            }
        }


class ComputationTool(BaseTool):
    """Simulates computationally intensive tool."""
    
    def __init__(self, computation_type: str, delay_seconds: float = 2.0):
        super().__init__(
            name=f"compute_{computation_type.lower()}",
            description=f"Perform {computation_type} computation"
        )
        self.computation_type = computation_type
        self.delay_seconds = delay_seconds
    
    async def execute(self, data: str, iterations: int = 1000) -> Dict[str, Any]:
        """Simulate computation."""
        start_time = time.time()
        
        # Simulate computation time
        await asyncio.sleep(self.delay_seconds)
        
        # Mock computation result
        if "hash" in self.computation_type.lower():
            result = f"hash_{hash(data)}_{iterations}"
        elif "ml" in self.computation_type.lower():
            result = {
                "model": self.computation_type,
                "accuracy": 0.95,
                "predictions": ["class_A", "class_B", "class_C"],
                "confidence": [0.87, 0.92, 0.78]
            }
        else:
            result = f"Computed {self.computation_type} result for '{data}' with {iterations} iterations"
        
        execution_time = time.time() - start_time
        
        return {
            "success": True,
            "result": result,
            "content": f"{self.computation_type} computation completed: {result}",
            "execution_time": execution_time
        }
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "data": {
                            "type": "string",
                            "description": "Input data for computation"
                        },
                        "iterations": {
                            "type": "integer",
                            "description": "Number of computation iterations",
                            "default": 1000
                        }
                    },
                    "required": ["data"]
                }
            }
        }


async def demo_sequential_vs_parallel():
    """Compare sequential vs parallel execution times."""
    print("=== Sequential vs Parallel Execution Demo ===\n")
    
    # Create test tools with different delays
    tools = {
        "weather_api": APICallTool("Weather", 1.0),
        "news_api": APICallTool("News", 1.5),
        "stock_api": APICallTool("Stock", 0.8),
        "user_db": DatabaseQueryTool("UserDB", 0.6),
        "analytics_db": DatabaseQueryTool("AnalyticsDB", 1.2),
        "ml_compute": ComputationTool("ML_Model", 2.0)
    }
    
    # Create test tool calls
    test_calls = [
        ToolCall("call_1", "call_weather", {"query": "New York"}),
        ToolCall("call_2", "call_news", {"query": "technology"}),
        ToolCall("call_3", "call_stock", {"query": "AAPL"}),
        ToolCall("call_4", "query_user_db", {"table": "users", "limit": 5}),
        ToolCall("call_5", "query_analytics_db", {"table": "events", "conditions": "date > '2024-01-01'"}),
        ToolCall("call_6", "compute_ml_model", {"data": "sample_data", "iterations": 500})
    ]
    
    print(f"Testing with {len(test_calls)} tool calls...")
    print("Tools:", [call.name for call in test_calls])
    
    # Sequential execution simulation
    print("\n--- Sequential Execution ---")
    sequential_start = time.time()
    sequential_results = []
    
    for call in test_calls:
        if call.name in tools:
            tool = tools[call.name]
            print(f"Executing {call.name}...", end="", flush=True)
            result = await tool.safe_execute(**call.arguments)
            sequential_results.append(result)
            print(f" ✓ ({result.get('execution_time', 0):.2f}s)")
    
    sequential_time = time.time() - sequential_start
    print(f"Sequential total time: {sequential_time:.2f}s")
    
    # Parallel execution
    print("\n--- Parallel Execution ---")
    parallel_start = time.time()
    
    executor = ParallelToolExecutor(max_concurrent=3, timeout_per_tool=5)
    parallel_results = await executor.execute_tools(test_calls, tools)
    
    parallel_time = time.time() - parallel_start
    print(f"Parallel total time: {parallel_time:.2f}s")
    
    # Results analysis
    print(f"\n--- Performance Analysis ---")
    print(f"Sequential time: {sequential_time:.2f}s")
    print(f"Parallel time: {parallel_time:.2f}s")
    print(f"Speedup: {sequential_time / parallel_time:.2f}x")
    print(f"Time saved: {sequential_time - parallel_time:.2f}s ({((sequential_time - parallel_time) / sequential_time * 100):.1f}%)")
    
    # Show execution statistics
    stats = executor.get_execution_stats()
    print(f"\nExecution Statistics:")
    print(f"- Total executions: {stats['total_executions']}")
    print(f"- Success rate: {stats['success_rate']:.1%}")
    print(f"- Average execution time: {stats['avg_execution_time_ms']:.0f}ms")
    print(f"- Retry rate: {stats['retry_rate']:.1%}")


async def demo_agent_with_parallel_tools():
    """Demonstrate agent using parallel tools."""
    print("\n\n=== Agent with Parallel Tools Demo ===\n")
    
    # Get API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
    
    # Create tools
    weather_tool = APICallTool("Weather_Service", 0.8)
    news_tool = APICallTool("News_Service", 1.2)
    stock_tool = APICallTool("Financial_Service", 0.6)
    
    # Create agent with custom system prompt
    system_prompt = """You are a helpful assistant with access to multiple data services. You can:
- Get weather information using call_weather_service
- Get news updates using call_news_service  
- Get stock/financial data using call_financial_service

When users ask for information that requires multiple sources, feel free to use multiple tools to provide comprehensive answers. The tools will execute efficiently in parallel."""
    
    agent = ReActAgent(
        api_key=api_key,
        model="gpt-4",
        tools=[weather_tool, news_tool, stock_tool],
        system_prompt=system_prompt,
        temperature=0.7,
        stream_responses=True
    )
    
    print("Agent ready with parallel-capable tools!")
    print("\nTry asking questions like:")
    print("- 'What's the weather in Seattle and latest tech news?'")
    print("- 'Get me weather for NYC, TSLA stock price, and AI news'") 
    print("- 'I need weather, news, and stock market info'")
    print("\nType 'quit' to exit\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if not user_input:
                continue
            
            print("Assistant: ", end="", flush=True)
            
            tools_used = []
            start_time = time.time()
            
            async for response in agent.chat(user_input):
                if response.get("type") == "content":
                    content = response.get("content", "")
                    print(content, end="", flush=True)
                
                elif response.get("type") == "tool_call":
                    tool_name = response.get("tool_name", "unknown")
                    status = response.get("status", "unknown")
                    if status == "started":
                        tools_used.append(tool_name)
                        if len(tools_used) == 1:
                            print(f"\n[Using {tool_name}...]", end="", flush=True)
                        else:
                            print(f", {tool_name}...", end="", flush=True)
                
                elif response.get("type") == "tool_result":
                    status = response.get("status", "unknown")
                    if status == "completed":
                        print(" ✓", end="", flush=True)
                    elif status == "failed":
                        print(" ✗", end="", flush=True)
            
            total_time = time.time() - start_time
            if tools_used:
                print(f"\n[Used {len(tools_used)} tools in {total_time:.2f}s]")
            
            print("\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            continue


async def main():
    """Run all parallel tools demonstrations."""
    await demo_sequential_vs_parallel()
    await demo_agent_with_parallel_tools()


if __name__ == "__main__":
    asyncio.run(main())