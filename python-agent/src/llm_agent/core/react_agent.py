"""ReAct (Reasoning and Acting) agent implementation."""

import asyncio
from typing import Any, AsyncGenerator, Dict, List, Optional

from llm_agent.core.agent_state import ConversationContext
from llm_agent.core.agent_runner import AgentRunner
from llm_agent.events.agent_events import AgentEvent, EventType
from llm_agent.llm.openai_client import OpenAIClient
from llm_agent.tools.base_tool import BaseTool
from llm_agent.context.context_manager import ContextManager
from llm_agent.utils.exceptions import AgentError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class ReActAgent:
    """
    ReAct (Reasoning and Acting) agent implementation.
    
    Implements the ReAct pattern where the agent alternates between reasoning
    about the current situation and taking actions using available tools.
    The agent maintains conversation context and handles streaming responses.
    """
    
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4",
        tools: Optional[List[BaseTool]] = None,
        system_prompt: Optional[str] = None,
        max_iterations: int = 10,
        max_context_tokens: int = 4000,
        temperature: float = 0.7,
        stream_responses: bool = True
    ) -> None:
        """
        Initialize ReAct agent.
        
        Args:
            api_key: OpenAI API key
            model: LLM model to use
            tools: List of available tools
            system_prompt: System prompt for the agent
            max_iterations: Maximum iterations per conversation turn
            max_context_tokens: Maximum context window tokens
            temperature: LLM generation temperature
            stream_responses: Whether to stream responses
        """
        self.model = model
        self.max_iterations = max_iterations
        self.max_context_tokens = max_context_tokens
        self.temperature = temperature
        self.stream_responses = stream_responses
        
        # Initialize LLM client
        self.llm_client = OpenAIClient(api_key=api_key)
        
        # Initialize tools
        self.tools_dict = {}
        if tools:
            for tool in tools:
                self.tools_dict[tool.name] = tool
        
        # Initialize context manager
        self.context_manager = ContextManager(model_name=model)
        
        # Initialize agent runner
        self.runner = AgentRunner(
            llm_client=self.llm_client,
            tools=self.tools_dict,
            context_manager=self.context_manager,
            max_iterations=max_iterations,
            stream_responses=stream_responses
        )
        
        # Initialize conversation context
        self.context = ConversationContext()
        
        # Set system prompt
        if system_prompt:
            self.set_system_prompt(system_prompt)
        else:
            self.set_default_system_prompt()
        
        logger.info(f"Initialized ReActAgent with model {model} and {len(self.tools_dict)} tools")
    
    def set_system_prompt(self, prompt: str) -> None:
        """
        Set the system prompt for the agent.
        
        Args:
            prompt: System prompt text
        """
        self.context.set_system_prompt(prompt)
        logger.debug("System prompt updated")
    
    def set_default_system_prompt(self) -> None:
        """Set the default ReAct system prompt."""
        default_prompt = """You are a helpful AI assistant that can use tools to help answer questions and complete tasks.

You should follow the ReAct (Reasoning and Acting) pattern:
1. Think step by step about the problem
2. Use available tools when needed to gather information or take actions
3. Reason about the results and decide on next steps
4. Provide clear, helpful responses to the user

When using tools:
- Carefully read the tool descriptions and parameters
- Use tools only when necessary to complete the task
- Explain what you're doing and why
- Handle tool errors gracefully and inform the user

Available tools:
{tool_descriptions}

Always be helpful, accurate, and transparent about what you can and cannot do."""
        
        # Build tool descriptions
        tool_descriptions = []
        for name, tool in self.tools_dict.items():
            schema = tool.get_schema()
            description = f"- {name}: {tool.description}"
            if "parameters" in schema:
                params = schema["parameters"].get("properties", {})
                if params:
                    param_list = ", ".join(params.keys())
                    description += f" (parameters: {param_list})"
            tool_descriptions.append(description)
        
        tools_text = "\n".join(tool_descriptions) if tool_descriptions else "No tools available."
        formatted_prompt = default_prompt.format(tool_descriptions=tools_text)
        
        self.context.set_system_prompt(formatted_prompt)
        logger.debug("Default system prompt set")
    
    async def chat(
        self,
        message: str,
        **kwargs: Any
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Chat with the agent using streaming responses.
        
        Args:
            message: User message
            **kwargs: Additional parameters for LLM generation
            
        Yields:
            Dictionary with response chunks and metadata
            
        Raises:
            AgentError: If chat fails
        """
        try:
            # Set generation parameters
            generation_params = {
                "model": self.model,
                "temperature": self.temperature,
                "max_context_tokens": self.max_context_tokens,
                "stream": self.stream_responses,
                **kwargs
            }
            
            # Run conversation turn
            async for event in self.runner.run_conversation_turn(
                context=self.context,
                user_message=message,
                **generation_params
            ):
                # Convert events to chat response format
                response_data = self._event_to_response(event)
                if response_data:
                    yield response_data
                    
        except Exception as e:
            error_msg = f"Chat failed: {e}"
            logger.error(error_msg)
            yield {
                "type": "error",
                "content": error_msg,
                "error": str(e)
            }
            raise AgentError(error_msg, cause=e)
    
    async def chat_complete(
        self,
        message: str,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Complete chat interaction and return final response.
        
        Args:
            message: User message
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with complete response
        """
        try:
            complete_response = {
                "content": "",
                "tool_calls": [],
                "events": [],
                "metadata": {}
            }
            
            async for response_chunk in self.chat(message, **kwargs):
                complete_response["events"].append(response_chunk)
                
                if response_chunk.get("type") == "content":
                    complete_response["content"] += response_chunk.get("content", "")
                elif response_chunk.get("type") == "tool_call":
                    complete_response["tool_calls"].append(response_chunk)
                elif response_chunk.get("type") == "metadata":
                    complete_response["metadata"].update(response_chunk.get("data", {}))
            
            return complete_response
            
        except Exception as e:
            error_msg = f"Complete chat failed: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)
    
    def _event_to_response(self, event: AgentEvent) -> Optional[Dict[str, Any]]:
        """Convert agent event to chat response format."""
        if event.type == EventType.RESPONSE_CHUNK:
            return {
                "type": "content",
                "content": event.data.get("content", ""),
                "streaming": True
            }
        
        elif event.type == EventType.RESPONSE_COMPLETE:
            return {
                "type": "content",
                "content": event.data.get("content", ""),
                "streaming": False,
                "final": True
            }
        
        elif event.type == EventType.TOOL_EXECUTION_START:
            tool_call = event.data.get("tool_call")
            return {
                "type": "tool_call",
                "tool_name": tool_call.name if tool_call else "unknown",
                "status": "started",
                "arguments": tool_call.arguments if tool_call else {}
            }
        
        elif event.type == EventType.TOOL_EXECUTION_COMPLETE:
            tool_result = event.data.get("tool_result")
            return {
                "type": "tool_result",
                "tool_name": tool_result.name if tool_result else "unknown",
                "status": "completed",
                "result": tool_result.result if tool_result else {}
            }
        
        elif event.type == EventType.TOOL_EXECUTION_FAILED:
            return {
                "type": "tool_result",
                "tool_name": event.data.get("tool_call", {}).get("name", "unknown"),
                "status": "failed",
                "error": event.data.get("error", "Unknown error")
            }
        
        elif event.type == EventType.CONVERSATION_COMPLETE:
            return {
                "type": "metadata",
                "data": event.data,
                "final": True
            }
        
        elif event.type == EventType.ERROR:
            return {
                "type": "error",
                "content": event.data.get("error", "Unknown error"),
                "error": event.data.get("exception", "")
            }
        
        elif event.type in [
            EventType.CONTEXT_TRUNCATED,
            EventType.LLM_REQUEST_START,
            EventType.TOOL_VALIDATION_FAILED
        ]:
            return {
                "type": "metadata",
                "event_type": event.type.value,
                "data": event.data
            }
        
        # Skip other event types
        return None
    
    def add_tool(self, tool: BaseTool) -> None:
        """
        Add a tool to the agent.
        
        Args:
            tool: Tool instance to add
        """
        self.tools_dict[tool.name] = tool
        self.runner.add_tool(tool.name, tool)
        
        # Update system prompt with new tool
        self.set_default_system_prompt()
        
        logger.debug(f"Added tool: {tool.name}")
    
    def remove_tool(self, tool_name: str) -> None:
        """
        Remove a tool from the agent.
        
        Args:
            tool_name: Name of tool to remove
        """
        if tool_name in self.tools_dict:
            del self.tools_dict[tool_name]
            self.runner.remove_tool(tool_name)
            
            # Update system prompt
            self.set_default_system_prompt()
            
            logger.debug(f"Removed tool: {tool_name}")
    
    def get_tools(self) -> List[str]:
        """Get list of available tool names."""
        return list(self.tools_dict.keys())
    
    def get_tool_info(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all tools."""
        return self.runner.get_tool_info()
    
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Get the current conversation history."""
        return self.context.get_messages_for_llm()
    
    def clear_conversation(self) -> None:
        """Clear the conversation history while keeping system prompt."""
        system_prompt = None
        for message in self.context.messages:
            if message.get("role") == "system":
                system_prompt = message.get("content")
                break
        
        self.context = ConversationContext()
        
        if system_prompt:
            self.context.set_system_prompt(system_prompt)
        
        logger.debug("Conversation history cleared")
    
    def get_context_summary(self) -> Dict[str, Any]:
        """Get summary of current context usage."""
        messages = self.context.get_messages_for_llm()
        return self.context_manager.get_context_summary(messages)
    
    def update_model(self, model: str) -> None:
        """
        Update the LLM model.
        
        Args:
            model: New model name
        """
        self.model = model
        self.context_manager.update_model(model)
        logger.debug(f"Updated model to: {model}")
    
    def update_generation_params(
        self,
        temperature: Optional[float] = None,
        max_context_tokens: Optional[int] = None,
        max_iterations: Optional[int] = None
    ) -> None:
        """
        Update generation parameters.
        
        Args:
            temperature: New temperature value
            max_context_tokens: New context token limit
            max_iterations: New iteration limit
        """
        if temperature is not None:
            self.temperature = temperature
        
        if max_context_tokens is not None:
            self.max_context_tokens = max_context_tokens
        
        if max_iterations is not None:
            self.max_iterations = max_iterations
            self.runner.max_iterations = max_iterations
        
        logger.debug("Generation parameters updated")
    
    def __str__(self) -> str:
        """String representation of ReAct agent."""
        return f"ReActAgent(model={self.model}, tools={len(self.tools_dict)})"