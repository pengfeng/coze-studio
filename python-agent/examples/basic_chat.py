#!/usr/bin/env python3
"""Basic chat example using the ReAct agent."""

import asyncio
import os
from typing import Any, Dict

from llm_agent import ReActAgent
from llm_agent.tools import BaseTool


class CalculatorTool(BaseTool):
    """Simple calculator tool for basic math operations."""
    
    def __init__(self):
        super().__init__(
            name="calculator",
            description="Perform basic mathematical calculations (add, subtract, multiply, divide)"
        )
    
    async def execute(self, operation: str, a: float, b: float) -> Dict[str, Any]:
        """Execute a mathematical operation."""
        try:
            if operation == "add":
                result = a + b
            elif operation == "subtract":
                result = a - b
            elif operation == "multiply":
                result = a * b
            elif operation == "divide":
                if b == 0:
                    return {
                        "success": False,
                        "error": "Division by zero",
                        "content": ""
                    }
                result = a / b
            else:
                return {
                    "success": False,
                    "error": f"Unknown operation: {operation}",
                    "content": ""
                }
            
            return {
                "success": True,
                "result": result,
                "content": f"{a} {operation} {b} = {result}"
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "content": ""
            }
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the tool's parameter schema."""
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


class WeatherTool(BaseTool):
    """Mock weather tool for demonstration."""
    
    def __init__(self):
        super().__init__(
            name="get_weather",
            description="Get current weather information for a location"
        )
    
    async def execute(self, location: str) -> Dict[str, Any]:
        """Get weather for a location (mock implementation)."""
        # Mock weather data
        mock_weather = {
            "new york": {"temperature": 72, "condition": "sunny", "humidity": 45},
            "london": {"temperature": 18, "condition": "cloudy", "humidity": 80},
            "tokyo": {"temperature": 25, "condition": "rainy", "humidity": 90},
            "paris": {"temperature": 20, "condition": "partly cloudy", "humidity": 60}
        }
        
        location_key = location.lower()
        if location_key in mock_weather:
            weather = mock_weather[location_key]
            return {
                "success": True,
                "location": location,
                "weather": weather,
                "content": f"Weather in {location}: {weather['temperature']}°F, {weather['condition']}, {weather['humidity']}% humidity"
            }
        else:
            return {
                "success": True,
                "location": location,
                "weather": {"temperature": 70, "condition": "unknown", "humidity": 50},
                "content": f"Weather data for {location} not available. Showing default: 70°F, unknown conditions"
            }
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the tool's parameter schema."""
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
                            "description": "The city or location to get weather for"
                        }
                    },
                    "required": ["location"]
                }
            }
        }


async def main():
    """Main chat loop example."""
    # Get API key from environment
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
    
    # Create tools
    calculator = CalculatorTool()
    weather = WeatherTool()
    
    # Create agent
    agent = ReActAgent(
        api_key=api_key,
        model="gpt-4",
        tools=[calculator, weather],
        temperature=0.7,
        stream_responses=True
    )
    
    print("=== ReAct Agent Chat Example ===")
    print("Type 'quit' to exit")
    print("Try asking about math or weather!")
    print()
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if not user_input:
                continue
            
            print("Agent: ", end="", flush=True)
            
            # Stream response
            async for response in agent.chat(user_input):
                if response.get("type") == "content":
                    content = response.get("content", "")
                    print(content, end="", flush=True)
                
                elif response.get("type") == "tool_call":
                    tool_name = response.get("tool_name", "unknown")
                    status = response.get("status", "unknown")
                    if status == "started":
                        print(f"\n[Using {tool_name} tool...]", end="", flush=True)
                
                elif response.get("type") == "tool_result":
                    status = response.get("status", "unknown")
                    if status == "completed":
                        print(" ✓", end="", flush=True)
                    elif status == "failed":
                        error = response.get("error", "Unknown error")
                        print(f" ✗ ({error})", end="", flush=True)
                
                elif response.get("type") == "error":
                    error_msg = response.get("content", "Unknown error")
                    print(f"\n[Error: {error_msg}]")
            
            print("\n")  # New line after response
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            continue


if __name__ == "__main__":
    asyncio.run(main())