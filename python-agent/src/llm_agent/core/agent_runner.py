"""Agent execution runtime and coordination."""

import asyncio
from typing import Any, AsyncGenerator, Dict, List, Optional, Union

from llm_agent.core.agent_state import ConversationContext
from llm_agent.events.agent_events import AgentEvent, EventType, ToolCall, ToolResult
from llm_agent.llm.openai_client import OpenAIClient
from llm_agent.streaming.response_formatter import format_streaming_response
from llm_agent.tools.tool_validation import validate_tool_calls
from llm_agent.tools.base_tool import BaseTool
from llm_agent.context.context_manager import ContextManager
from llm_agent.utils.exceptions import AgentError, ToolError, LLMError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class AgentRunner:
    """
    Main agent execution runtime coordinating LLM, tools, and context management.
    
    Handles the execution flow of agent interactions, including:
    - Message processing and context management
    - Tool call validation and execution
    - Streaming response coordination
    - Event emission and state updates
    """
    
    def __init__(
        self,
        llm_client: OpenAIClient,
        tools: Optional[Dict[str, BaseTool]] = None,
        context_manager: Optional[ContextManager] = None,
        max_iterations: int = 10,
        stream_responses: bool = True
    ) -> None:
        """
        Initialize agent runner.
        
        Args:
            llm_client: OpenAI client for LLM interactions
            tools: Dictionary of available tools by name
            context_manager: Context window management
            max_iterations: Maximum iterations per conversation turn
            stream_responses: Whether to stream responses
        """
        self.llm_client = llm_client
        self.tools = tools or {}
        self.context_manager = context_manager or ContextManager()
        self.max_iterations = max_iterations
        self.stream_responses = stream_responses
        
        # Build tool schemas for validation
        self.tool_schemas = {}
        for name, tool in self.tools.items():
            self.tool_schemas[name] = tool.get_schema()
        
        logger.debug(f"Initialized AgentRunner with {len(self.tools)} tools")
    
    async def run_conversation_turn(
        self,
        context: ConversationContext,
        user_message: str,
        **kwargs: Any
    ) -> AsyncGenerator[AgentEvent, None]:
        """
        Execute a single conversation turn with the agent.
        
        Args:
            context: Current conversation context
            user_message: User's input message
            **kwargs: Additional parameters for LLM
            
        Yields:
            AgentEvent objects representing the conversation flow
            
        Raises:
            AgentError: If agent execution fails
        """
        try:
            # Add user message to context
            context.add_user_message(user_message)
            
            # Emit conversation start event
            yield AgentEvent(
                type=EventType.CONVERSATION_START,
                data={"user_message": user_message}
            )
            
            iteration = 0
            while iteration < self.max_iterations:
                logger.debug(f"Starting iteration {iteration + 1}")
                
                # Manage context window
                messages = context.get_messages_for_llm()
                managed_messages, stats = self.context_manager.manage_context(
                    messages, max_tokens=kwargs.get("max_context_tokens", 4000)
                )
                
                if stats["truncated"]:
                    yield AgentEvent(
                        type=EventType.CONTEXT_TRUNCATED,
                        data=stats
                    )
                
                # Generate LLM response
                async for event in self._generate_llm_response(managed_messages, **kwargs):
                    yield event
                    
                    # Check if we have tool calls to execute
                    if event.type == EventType.TOOL_CALLS_GENERATED:
                        tool_calls = event.data["tool_calls"]
                        
                        # Execute tool calls
                        async for tool_event in self._execute_tool_calls(tool_calls, context):
                            yield tool_event
                        
                        # Continue to next iteration for LLM to process tool results
                        iteration += 1
                        continue
                    
                    # If we get a final response, we're done
                    elif event.type == EventType.RESPONSE_COMPLETE:
                        yield AgentEvent(
                            type=EventType.CONVERSATION_COMPLETE,
                            data={"iterations": iteration + 1}
                        )
                        return
                
                iteration += 1
            
            # Max iterations reached
            yield AgentEvent(
                type=EventType.CONVERSATION_COMPLETE,
                data={
                    "iterations": iteration,
                    "max_iterations_reached": True
                }
            )
            
        except Exception as e:
            error_msg = f"Agent execution failed: {e}"
            logger.error(error_msg)
            yield AgentEvent(
                type=EventType.ERROR,
                data={"error": error_msg, "exception": str(e)}
            )
            raise AgentError(error_msg, cause=e)
    
    async def _generate_llm_response(
        self,
        messages: List[Dict[str, Any]],
        **kwargs: Any
    ) -> AsyncGenerator[AgentEvent, None]:
        """Generate LLM response and handle streaming."""
        try:
            yield AgentEvent(
                type=EventType.LLM_REQUEST_START,
                data={"message_count": len(messages)}
            )
            
            if self.stream_responses:
                # Stream response generation
                response_stream = self.llm_client.create_streaming_completion(
                    messages=messages,
                    tools=list(self.tool_schemas.values()) if self.tool_schemas else None,
                    **kwargs
                )
                
                # Format streaming response
                formatted_stream = format_streaming_response(
                    response_stream,
                    format_type=kwargs.get("format_type", "markdown")
                )
                
                accumulated_content = ""
                tool_calls = []
                
                async for chunk in formatted_stream:
                    if isinstance(chunk, dict):
                        # Handle tool calls
                        if "tool_calls" in chunk:
                            tool_calls.extend(chunk["tool_calls"])
                        
                        # Handle content chunks
                        if "content" in chunk:
                            content = chunk["content"]
                            accumulated_content += content
                            
                            yield AgentEvent(
                                type=EventType.RESPONSE_CHUNK,
                                data={"content": content}
                            )
                    
                    elif isinstance(chunk, str):
                        accumulated_content += chunk
                        yield AgentEvent(
                            type=EventType.RESPONSE_CHUNK,
                            data={"content": chunk}
                        )
                
                # Handle final response
                if tool_calls:
                    yield AgentEvent(
                        type=EventType.TOOL_CALLS_GENERATED,
                        data={"tool_calls": tool_calls}
                    )
                else:
                    yield AgentEvent(
                        type=EventType.RESPONSE_COMPLETE,
                        data={"content": accumulated_content}
                    )
            
            else:
                # Non-streaming response
                response = await self.llm_client.generate_response(
                    messages=messages,
                    tools=list(self.tool_schemas.values()) if self.tool_schemas else None,
                    **kwargs
                )
                
                # Parse tool calls from response
                tool_calls = self.llm_client.parse_tool_calls_from_response(response)
                
                if tool_calls:
                    yield AgentEvent(
                        type=EventType.TOOL_CALLS_GENERATED,
                        data={"tool_calls": tool_calls}
                    )
                else:
                    content = response.choices[0].message.content or ""
                    yield AgentEvent(
                        type=EventType.RESPONSE_COMPLETE,
                        data={"content": content}
                    )
            
        except Exception as e:
            error_msg = f"LLM generation failed: {e}"
            logger.error(error_msg)
            yield AgentEvent(
                type=EventType.ERROR,
                data={"error": error_msg, "exception": str(e)}
            )
            raise LLMError(error_msg, cause=e)
    
    async def _execute_tool_calls(
        self,
        tool_calls: List[Dict[str, Any]],
        context: ConversationContext
    ) -> AsyncGenerator[AgentEvent, None]:
        """Execute validated tool calls and handle results."""
        try:
            # Validate tool calls
            validation_result = validate_tool_calls(
                tool_calls,
                self.tool_schemas,
                strict_mode=True,
                auto_correct=True
            )
            
            if not validation_result.is_valid:
                yield AgentEvent(
                    type=EventType.TOOL_VALIDATION_FAILED,
                    data={
                        "errors": validation_result.errors,
                        "warnings": validation_result.warnings
                    }
                )
                
                # Add validation error to context
                error_msg = "Tool validation failed: " + "; ".join(validation_result.errors)
                context.add_tool_result(
                    tool_call_id="validation_error",
                    name="validation",
                    result={"error": error_msg, "success": False}
                )
                return
            
            # Use corrected calls if available
            calls_to_execute = validation_result.corrected_calls or tool_calls
            
            # Execute each tool call
            for call_data in calls_to_execute:
                tool_call = ToolCall(
                    id=call_data.get("id", "unknown"),
                    name=call_data["name"],
                    arguments=call_data.get("arguments", {})
                )
                
                yield AgentEvent(
                    type=EventType.TOOL_EXECUTION_START,
                    data={"tool_call": tool_call}
                )
                
                try:
                    # Execute tool
                    if tool_call.name not in self.tools:
                        raise ToolError(f"Unknown tool: {tool_call.name}")
                    
                    tool = self.tools[tool_call.name]
                    result = await tool.safe_execute(**tool_call.arguments)
                    
                    # Create tool result
                    tool_result = ToolResult(
                        tool_call_id=tool_call.id,
                        name=tool_call.name,
                        result=result
                    )
                    
                    # Add to context
                    context.add_tool_result(
                        tool_call_id=tool_call.id,
                        name=tool_call.name,
                        result=result
                    )
                    
                    yield AgentEvent(
                        type=EventType.TOOL_EXECUTION_COMPLETE,
                        data={"tool_result": tool_result}
                    )
                    
                except Exception as e:
                    error_msg = f"Tool execution failed: {e}"
                    logger.error(error_msg)
                    
                    # Add error result to context
                    error_result = {
                        "success": False,
                        "error": error_msg,
                        "content": ""
                    }
                    
                    context.add_tool_result(
                        tool_call_id=tool_call.id,
                        name=tool_call.name,
                        result=error_result
                    )
                    
                    yield AgentEvent(
                        type=EventType.TOOL_EXECUTION_FAILED,
                        data={
                            "tool_call": tool_call,
                            "error": error_msg
                        }
                    )
        
        except Exception as e:
            error_msg = f"Tool execution coordination failed: {e}"
            logger.error(error_msg)
            yield AgentEvent(
                type=EventType.ERROR,
                data={"error": error_msg, "exception": str(e)}
            )
            raise ToolError(error_msg, cause=e)
    
    def add_tool(self, name: str, tool: BaseTool) -> None:
        """
        Add a tool to the agent runtime.
        
        Args:
            name: Tool name
            tool: Tool instance
        """
        self.tools[name] = tool
        self.tool_schemas[name] = tool.get_schema()
        logger.debug(f"Added tool: {name}")
    
    def remove_tool(self, name: str) -> None:
        """
        Remove a tool from the agent runtime.
        
        Args:
            name: Tool name to remove
        """
        if name in self.tools:
            del self.tools[name]
            del self.tool_schemas[name]
            logger.debug(f"Removed tool: {name}")
    
    def get_available_tools(self) -> List[str]:
        """Get list of available tool names."""
        return list(self.tools.keys())
    
    def get_tool_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all available tools."""
        return {name: tool.get_info() for name, tool in self.tools.items()}
    
    def __str__(self) -> str:
        """String representation of agent runner."""
        return f"AgentRunner(tools={len(self.tools)}, max_iterations={self.max_iterations})"