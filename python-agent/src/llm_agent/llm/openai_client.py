"""OpenAI API client integration with streaming support."""

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List, Optional

import openai
from openai import AsyncOpenAI

from llm_agent.llm.model_config import ModelConfig
from llm_agent.llm.response_parser import ResponseParser
from llm_agent.events.agent_events import ToolCall
from llm_agent.utils.exceptions import LLMError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class OpenAIClient:
    """
    OpenAI API integration with streaming response handling.
    
    Provides LLM API integration, streaming response handling, and
    model configuration management for OpenAI models.
    """
    
    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        """
        Initialize OpenAI client.
        
        Args:
            config: Model configuration, defaults to GPT-4 if not provided
        """
        self.config = config or ModelConfig.gpt4_default()
        self.parser = ResponseParser()
        
        # Initialize OpenAI client
        client_kwargs = {}
        if self.config.api_key:
            client_kwargs["api_key"] = self.config.api_key
        if self.config.api_base:
            client_kwargs["base_url"] = self.config.api_base
        if self.config.timeout:
            client_kwargs["timeout"] = self.config.timeout
        if self.config.max_retries:
            client_kwargs["max_retries"] = self.config.max_retries
        
        self.client = AsyncOpenAI(**client_kwargs)
        
        logger.debug(f"Initialized OpenAIClient with {self.config.model_name}")
    
    async def create_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs: Any
    ) -> Dict[str, Any]:
        """
        Create a completion with the LLM.
        
        Args:
            messages: List of conversation messages
            tools: Optional list of available tools
            tool_choice: Optional tool choice strategy
            **kwargs: Additional parameters for the API call
            
        Returns:
            LLM response dictionary
            
        Raises:
            LLMError: If API call fails
        """
        try:
            # Prepare API parameters
            params = self.config.to_openai_params()
            params["messages"] = messages
            params["stream"] = False  # Non-streaming completion
            params.update(kwargs)
            
            # Add tools if provided and model supports them
            if tools and self.config.supports_tools():
                params["tools"] = tools
                if tool_choice:
                    params["tool_choice"] = tool_choice
            
            logger.debug(f"Creating completion with {len(messages)} messages")
            
            # Make API call
            response = await self.client.chat.completions.create(**params)
            
            # Convert to dictionary format
            response_dict = response.model_dump()
            
            logger.debug(f"Received completion response with {len(response_dict.get('choices', []))} choices")
            
            return response_dict
            
        except openai.APIError as e:
            error_msg = f"OpenAI API error: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
        except Exception as e:
            error_msg = f"Failed to create completion: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
    
    async def create_streaming_completion(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs: Any
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Create a streaming completion with the LLM.
        
        Args:
            messages: List of conversation messages
            tools: Optional list of available tools
            tool_choice: Optional tool choice strategy
            **kwargs: Additional parameters for the API call
            
        Yields:
            Streaming response chunks
            
        Raises:
            LLMError: If API call fails
        """
        try:
            # Prepare API parameters
            params = self.config.to_openai_params()
            params["messages"] = messages
            params["stream"] = True  # Enable streaming
            params.update(kwargs)
            
            # Add tools if provided and model supports them
            if tools and self.config.supports_tools():
                params["tools"] = tools
                if tool_choice:
                    params["tool_choice"] = tool_choice
            
            logger.debug(f"Creating streaming completion with {len(messages)} messages")
            
            # Make streaming API call
            stream = await self.client.chat.completions.create(**params)
            
            async for chunk in stream:
                # Convert chunk to dictionary format
                chunk_dict = chunk.model_dump()
                yield chunk_dict
            
            logger.debug("Completed streaming response")
            
        except openai.APIError as e:
            error_msg = f"OpenAI API error: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
        except Exception as e:
            error_msg = f"Failed to create streaming completion: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
    
    async def generate_response(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: Optional[bool] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Generate response with automatic streaming/non-streaming handling.
        
        Args:
            messages: List of conversation messages
            tools: Optional list of available tools
            stream: Override streaming setting, uses config default if None
            
        Yields:
            Response data (single response for non-streaming, chunks for streaming)
            
        Raises:
            LLMError: If generation fails
        """
        try:
            use_streaming = stream if stream is not None else self.config.stream
            
            if use_streaming:
                async for chunk in self.create_streaming_completion(messages, tools):
                    yield chunk
            else:
                response = await self.create_completion(messages, tools)
                yield response
                
        except Exception as e:
            error_msg = f"Failed to generate response: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
    
    async def parse_tool_calls_from_response(self, response: Dict[str, Any]) -> List[ToolCall]:
        """
        Parse tool calls from LLM response.
        
        Args:
            response: LLM response dictionary
            
        Returns:
            List of parsed tool calls
        """
        try:
            # Extract message from response
            choices = response.get("choices", [])
            if not choices:
                return []
            
            message = choices[0].get("message", {})
            return self.parser.parse_tool_calls(message)
            
        except Exception as e:
            error_msg = f"Failed to parse tool calls from response: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
    
    async def accumulate_streaming_response(
        self,
        stream: AsyncGenerator[Dict[str, Any], None]
    ) -> Dict[str, Any]:
        """
        Accumulate streaming response chunks into a single response.
        
        Args:
            stream: Async generator of response chunks
            
        Returns:
            Accumulated response dictionary
            
        Raises:
            LLMError: If accumulation fails
        """
        try:
            accumulated_content = ""
            accumulated_tool_calls = {}
            finish_reason = None
            usage = None
            
            async for chunk in stream:
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                
                choice = choices[0]
                delta = choice.get("delta", {})
                
                # Accumulate content
                if "content" in delta and delta["content"]:
                    accumulated_content += delta["content"]
                
                # Accumulate tool calls
                if "tool_calls" in delta:
                    for tool_call in delta["tool_calls"]:
                        index = tool_call.get("index", 0)
                        if index not in accumulated_tool_calls:
                            accumulated_tool_calls[index] = {
                                "id": tool_call.get("id", ""),
                                "type": tool_call.get("type", "function"),
                                "function": {
                                    "name": "",
                                    "arguments": ""
                                }
                            }
                        
                        if "function" in tool_call:
                            function = tool_call["function"]
                            if "name" in function:
                                accumulated_tool_calls[index]["function"]["name"] = function["name"]
                            if "arguments" in function:
                                accumulated_tool_calls[index]["function"]["arguments"] += function["arguments"]
                
                # Get finish reason
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                
                # Get usage info
                if "usage" in chunk:
                    usage = chunk["usage"]
            
            # Build final response
            response = {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": accumulated_content or None
                    },
                    "finish_reason": finish_reason
                }]
            }
            
            # Add tool calls if any
            if accumulated_tool_calls:
                tool_calls_list = []
                for index in sorted(accumulated_tool_calls.keys()):
                    tool_calls_list.append(accumulated_tool_calls[index])
                response["choices"][0]["message"]["tool_calls"] = tool_calls_list
            
            # Add usage if available
            if usage:
                response["usage"] = usage
            
            return response
            
        except Exception as e:
            error_msg = f"Failed to accumulate streaming response: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
    
    def update_config(self, **kwargs: Any) -> None:
        """
        Update model configuration.
        
        Args:
            **kwargs: Configuration parameters to update
        """
        config_dict = self.config.to_dict()
        config_dict.update(kwargs)
        self.config = ModelConfig.from_dict(config_dict)
        logger.debug(f"Updated configuration: {kwargs}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.config.model_name,
            "supports_tools": self.config.supports_tools(),
            "context_window": self.config.get_context_window(),
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "streaming_enabled": self.config.stream
        }
    
    async def count_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """
        Estimate token count for messages.
        
        Note: This is a rough estimate. For accurate counting,
        consider using tiktoken library.
        
        Args:
            messages: List of messages to count
            
        Returns:
            Estimated token count
        """
        try:
            # Rough estimation: ~4 characters per token for English text
            total_chars = 0
            
            for message in messages:
                content = message.get("content", "")
                if isinstance(content, str):
                    total_chars += len(content)
                
                # Add overhead for message structure
                total_chars += 20  # Rough overhead per message
            
            estimated_tokens = total_chars // 4
            return estimated_tokens
            
        except Exception as e:
            logger.warning(f"Failed to count tokens: {e}")
            return 0
    
    async def close(self) -> None:
        """Close the client and clean up resources."""
        try:
            await self.client.close()
            logger.debug("Closed OpenAI client")
        except Exception as e:
            logger.warning(f"Error closing OpenAI client: {e}")
    
    def __str__(self) -> str:
        """String representation of the client."""
        return f"OpenAIClient(model={self.config.model_name})"