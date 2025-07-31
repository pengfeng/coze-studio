"""Response parsing utilities for LLM outputs."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from llm_agent.events.agent_events import ToolCall
from llm_agent.utils.exceptions import LLMError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class ResponseParser:
    """
    Parses LLM responses and extracts structured information.
    
    Handles parsing of tool calls, function calls, and structured content
    from various LLM response formats.
    """
    
    def __init__(self) -> None:
        """Initialize response parser."""
        logger.debug("Initialized ResponseParser")
    
    def parse_tool_calls(self, response: Dict[str, Any]) -> List[ToolCall]:
        """
        Parse tool calls from LLM response.
        
        Extracts function calls from OpenAI-style response format.
        
        Args:
            response: LLM response dictionary
            
        Returns:
            List of parsed tool calls
            
        Raises:
            LLMError: If parsing fails
        """
        try:
            tool_calls = []
            
            # Check for tool_calls in response (OpenAI format)
            if "tool_calls" in response:
                for tool_call in response["tool_calls"]:
                    if tool_call.get("type") == "function":
                        function = tool_call.get("function", {})
                        
                        # Parse arguments JSON
                        arguments_str = function.get("arguments", "{}")
                        try:
                            arguments = json.loads(arguments_str)
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse tool call arguments: {e}")
                            arguments = {}
                        
                        tool_calls.append(ToolCall(
                            id=tool_call.get("id", ""),
                            name=function.get("name", ""),
                            arguments=arguments
                        ))
            
            # Check for function_call in response (legacy format)
            elif "function_call" in response:
                function_call = response["function_call"]
                
                # Parse arguments JSON
                arguments_str = function_call.get("arguments", "{}")
                try:
                    arguments = json.loads(arguments_str)
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse function call arguments: {e}")
                    arguments = {}
                
                tool_calls.append(ToolCall(
                    id="function_call_0",  # Generate ID for legacy format
                    name=function_call.get("name", ""),
                    arguments=arguments
                ))
            
            logger.debug(f"Parsed {len(tool_calls)} tool calls from response")
            return tool_calls
            
        except Exception as e:
            error_msg = f"Failed to parse tool calls: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
    
    def parse_streaming_chunk(self, chunk: Dict[str, Any]) -> Tuple[Optional[str], Optional[List[ToolCall]]]:
        """
        Parse streaming response chunk.
        
        Extracts content and tool calls from streaming response chunks.
        
        Args:
            chunk: Streaming response chunk
            
        Returns:
            Tuple of (content_delta, tool_calls)
            
        Raises:
            LLMError: If parsing fails
        """
        try:
            content_delta = None
            tool_calls = None
            
            # Extract choices from chunk
            choices = chunk.get("choices", [])
            if not choices:
                return content_delta, tool_calls
            
            choice = choices[0]
            delta = choice.get("delta", {})
            
            # Extract content delta
            if "content" in delta:
                content_delta = delta["content"]
            
            # Extract tool calls delta
            if "tool_calls" in delta:
                tool_calls = []
                for tool_call in delta["tool_calls"]:
                    if tool_call.get("type") == "function":
                        function = tool_call.get("function", {})
                        
                        # For streaming, arguments may be partial
                        arguments_str = function.get("arguments", "")
                        arguments = {}
                        
                        if arguments_str:
                            try:
                                arguments = json.loads(arguments_str)
                            except json.JSONDecodeError:
                                # Partial JSON, store as string for now
                                arguments = {"_partial": arguments_str}
                        
                        tool_calls.append(ToolCall(
                            id=tool_call.get("id", ""),
                            name=function.get("name", ""),
                            arguments=arguments
                        ))
            
            return content_delta, tool_calls
            
        except Exception as e:
            error_msg = f"Failed to parse streaming chunk: {e}"
            logger.error(error_msg)
            raise LLMError(error_msg, cause=e)
    
    def extract_json_from_text(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Extract JSON object from text content.
        
        Attempts to find and parse JSON content within text responses.
        
        Args:
            text: Text content that may contain JSON
            
        Returns:
            Parsed JSON object or None if not found
        """
        try:
            # Try to find JSON block markers
            json_patterns = [
                r'```json\s*(\{.*?\})\s*```',
                r'```\s*(\{.*?\})\s*```',
                r'(\{[^}]*\})',
                r'(\[[^\]]*\])'
            ]
            
            for pattern in json_patterns:
                matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
                for match in matches:
                    try:
                        return json.loads(match.strip())
                    except json.JSONDecodeError:
                        continue
            
            # Try parsing the entire text as JSON
            try:
                return json.loads(text.strip())
            except json.JSONDecodeError:
                pass
            
            return None
            
        except Exception as e:
            logger.debug(f"Failed to extract JSON from text: {e}")
            return None
    
    def parse_reasoning_and_action(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Parse reasoning and action from ReAct-style responses.
        
        Extracts thinking/reasoning and action sections from structured responses.
        
        Args:
            text: Response text in ReAct format
            
        Returns:
            Tuple of (reasoning, action)
        """
        try:
            reasoning = None
            action = None
            
            # Common ReAct patterns
            reasoning_patterns = [
                r'(?:Thought|Thinking|Reasoning):\s*(.*?)(?=\n(?:Action|Tool):|$)',
                r'(?:Think|Reason):\s*(.*?)(?=\n(?:Action|Tool):|$)',
                r'<thinking>(.*?)</thinking>',
                r'<reasoning>(.*?)</reasoning>'
            ]
            
            action_patterns = [
                r'(?:Action|Tool):\s*(.*?)(?=\n|$)',
                r'<action>(.*?)</action>',
                r'<tool>(.*?)</tool>'
            ]
            
            # Extract reasoning
            for pattern in reasoning_patterns:
                match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
                if match:
                    reasoning = match.group(1).strip()
                    break
            
            # Extract action
            for pattern in action_patterns:
                match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
                if match:
                    action = match.group(1).strip()
                    break
            
            return reasoning, action
            
        except Exception as e:
            logger.debug(f"Failed to parse reasoning and action: {e}")
            return None, None
    
    def validate_tool_call_arguments(self, tool_call: ToolCall, schema: Dict[str, Any]) -> bool:
        """
        Validate tool call arguments against schema.
        
        Performs basic validation of tool call parameters.
        
        Args:
            tool_call: Tool call to validate
            schema: Tool schema for validation
            
        Returns:
            True if valid, False otherwise
        """
        try:
            required_params = schema.get("required", [])
            properties = schema.get("properties", {})
            
            # Check required parameters
            for param in required_params:
                if param not in tool_call.arguments:
                    logger.warning(f"Missing required parameter: {param}")
                    return False
            
            # Check parameter types (basic validation)
            for param, value in tool_call.arguments.items():
                if param in properties:
                    expected_type = properties[param].get("type")
                    if expected_type == "string" and not isinstance(value, str):
                        logger.warning(f"Parameter {param} should be string, got {type(value)}")
                        return False
                    elif expected_type == "number" and not isinstance(value, (int, float)):
                        logger.warning(f"Parameter {param} should be number, got {type(value)}")
                        return False
                    elif expected_type == "boolean" and not isinstance(value, bool):
                        logger.warning(f"Parameter {param} should be boolean, got {type(value)}")
                        return False
                    elif expected_type == "array" and not isinstance(value, list):
                        logger.warning(f"Parameter {param} should be array, got {type(value)}")
                        return False
                    elif expected_type == "object" and not isinstance(value, dict):
                        logger.warning(f"Parameter {param} should be object, got {type(value)}")
                        return False
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to validate tool call arguments: {e}")
            return False
    
    def clean_response_content(self, content: str) -> str:
        """
        Clean and normalize response content.
        
        Removes unnecessary whitespace and formatting artifacts.
        
        Args:
            content: Raw response content
            
        Returns:
            Cleaned content
        """
        if not content:
            return ""
        
        # Remove excessive whitespace
        content = re.sub(r'\n\s*\n\s*\n', '\n\n', content)
        content = re.sub(r'[ \t]+', ' ', content)
        
        # Remove trailing whitespace from lines
        content = '\n'.join(line.rstrip() for line in content.split('\n'))
        
        # Remove leading/trailing whitespace
        content = content.strip()
        
        return content
    
    def parse_stop_reason(self, response: Dict[str, Any]) -> Optional[str]:
        """
        Parse stop reason from response.
        
        Extracts the reason why generation stopped.
        
        Args:
            response: LLM response dictionary
            
        Returns:
            Stop reason string or None
        """
        try:
            choices = response.get("choices", [])
            if choices:
                finish_reason = choices[0].get("finish_reason")
                return finish_reason
            return None
            
        except Exception as e:
            logger.debug(f"Failed to parse stop reason: {e}")
            return None