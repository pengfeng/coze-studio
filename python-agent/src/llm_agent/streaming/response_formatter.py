"""Response formatting for streaming agent responses."""

import json
from enum import Enum
from typing import Any, AsyncGenerator, Dict, Optional, Union

from llm_agent.events.agent_events import AgentEvent
from llm_agent.utils.exceptions import FormattingError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class OutputFormat(Enum):
    """Supported output formats for responses."""
    
    MARKDOWN = "markdown"
    HTML = "html"
    PLAIN = "plain"
    JSON = "json"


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
    try:
        formatter = ResponseFormatter(
            format_type=OutputFormat(format_type),
            include_metadata=include_metadata,
            user_preferences=user_preferences or {}
        )
        
        async for chunk in response_stream:
            formatted_chunk = await formatter.format_chunk(chunk)
            if formatted_chunk is not None:
                yield formatted_chunk
                
    except Exception as e:
        error_msg = f"Failed to format streaming response: {e}"
        logger.error(error_msg)
        raise FormattingError(error_msg, cause=e)


class ResponseFormatter:
    """
    Formats streaming agent responses for different output formats.
    
    Provides real-time response formatting with support for multiple
    output formats, metadata inclusion, and user preferences.
    """
    
    def __init__(
        self,
        format_type: OutputFormat = OutputFormat.MARKDOWN,
        include_metadata: bool = False,
        user_preferences: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Initialize response formatter.
        
        Args:
            format_type: Output format for responses
            include_metadata: Whether to include metadata in output
            user_preferences: User formatting preferences
        """
        self.format_type = format_type
        self.include_metadata = include_metadata
        self.user_preferences = user_preferences or {}
        
        # Formatting state
        self._in_code_block = False
        self._code_language = ""
        self._accumulated_content = ""
        
        logger.debug(f"Initialized ResponseFormatter with format {format_type.value}")
    
    async def format_chunk(self, chunk: Dict[str, Any]) -> Optional[Union[str, Dict[str, Any]]]:
        """
        Format a single response chunk.
        
        Args:
            chunk: Raw response chunk to format
            
        Returns:
            Formatted chunk or None if no output needed
            
        Raises:
            FormattingError: If formatting fails
        """
        try:
            # Handle different chunk types
            if "event_type" in chunk:
                return await self._format_event_chunk(chunk)
            elif "choices" in chunk:
                return await self._format_llm_chunk(chunk)
            else:
                return await self._format_generic_chunk(chunk)
                
        except Exception as e:
            error_msg = f"Failed to format chunk: {e}"
            logger.error(error_msg)
            raise FormattingError(error_msg, cause=e)
    
    async def _format_event_chunk(self, chunk: Dict[str, Any]) -> Optional[Union[str, Dict[str, Any]]]:
        """Format agent event chunks."""
        event_type = chunk.get("event_type")
        
        if self.format_type == OutputFormat.JSON:
            return chunk if self.include_metadata else {"content": chunk.get("content", "")}
        
        content = chunk.get("content", "")
        
        if event_type == "stream_delta":
            return await self._format_content(content)
        elif event_type == "function_call":
            return await self._format_function_call(chunk)
        elif event_type == "tool_response":
            return await self._format_tool_response(chunk)
        elif event_type == "model_answer":
            return await self._format_content(content)
        elif event_type == "knowledge":
            return await self._format_knowledge(chunk)
        else:
            return await self._format_content(content) if content else None
    
    async def _format_llm_chunk(self, chunk: Dict[str, Any]) -> Optional[Union[str, Dict[str, Any]]]:
        """Format LLM streaming chunks."""
        if self.format_type == OutputFormat.JSON:
            return chunk
        
        choices = chunk.get("choices", [])
        if not choices:
            return None
        
        choice = choices[0]
        delta = choice.get("delta", {})
        content = delta.get("content", "")
        
        if content:
            return await self._format_content(content)
        
        # Handle tool calls in streaming
        if "tool_calls" in delta:
            return await self._format_streaming_tool_calls(delta["tool_calls"])
        
        return None
    
    async def _format_generic_chunk(self, chunk: Dict[str, Any]) -> Optional[Union[str, Dict[str, Any]]]:
        """Format generic chunks."""
        if self.format_type == OutputFormat.JSON:
            return chunk
        
        content = chunk.get("content", "")
        return await self._format_content(content) if content else None
    
    async def _format_content(self, content: str) -> str:
        """Format text content based on output format."""
        if not content:
            return ""
        
        if self.format_type == OutputFormat.PLAIN:
            return content
        elif self.format_type == OutputFormat.MARKDOWN:
            return await self._format_markdown(content)
        elif self.format_type == OutputFormat.HTML:
            return await self._format_html(content)
        else:
            return content
    
    async def _format_markdown(self, content: str) -> str:
        """Format content as markdown."""
        # Track code blocks for proper formatting
        self._accumulated_content += content
        
        # Simple markdown processing
        # In a full implementation, you might use a markdown library
        
        # Detect code block boundaries
        if "```" in content:
            if not self._in_code_block:
                self._in_code_block = True
                # Extract language if specified
                lines = content.split('\n')
                for line in lines:
                    if line.strip().startswith('```'):
                        self._code_language = line.strip()[3:].strip()
                        break
            else:
                self._in_code_block = False
                self._code_language = ""
        
        return content
    
    async def _format_html(self, content: str) -> str:
        """Format content as HTML."""
        # Basic HTML escaping and formatting
        content = content.replace("&", "&amp;")
        content = content.replace("<", "&lt;")
        content = content.replace(">", "&gt;")
        content = content.replace("\n", "<br>")
        
        # Handle code blocks
        if self._in_code_block:
            content = f'<code class="language-{self._code_language}">{content}</code>'
        
        return content
    
    async def _format_function_call(self, chunk: Dict[str, Any]) -> str:
        """Format function call events."""
        tool_calls = chunk.get("tool_calls", [])
        
        if self.format_type == OutputFormat.MARKDOWN:
            formatted = "🔧 **Tool Calls:**\n"
            for tool_call in tool_calls:
                name = tool_call.get("name", "unknown")
                args = tool_call.get("arguments", {})
                formatted += f"- `{name}({json.dumps(args, indent=2)})`\n"
            return formatted
        elif self.format_type == OutputFormat.HTML:
            formatted = '<div class="tool-calls"><strong>🔧 Tool Calls:</strong><ul>'
            for tool_call in tool_calls:
                name = tool_call.get("name", "unknown")
                args = tool_call.get("arguments", {})
                formatted += f'<li><code>{name}({json.dumps(args)})</code></li>'
            formatted += "</ul></div>"
            return formatted
        else:
            formatted = "Tool Calls:\n"
            for tool_call in tool_calls:
                name = tool_call.get("name", "unknown")
                args = tool_call.get("arguments", {})
                formatted += f"- {name}({json.dumps(args)})\n"
            return formatted
    
    async def _format_tool_response(self, chunk: Dict[str, Any]) -> str:
        """Format tool response events."""
        tool_results = chunk.get("tool_results", [])
        
        if self.format_type == OutputFormat.MARKDOWN:
            formatted = "📊 **Tool Results:**\n"
            for result in tool_results:
                success = result.get("success", False)
                content = result.get("content", "")
                status = "✅" if success else "❌"
                formatted += f"{status} {content}\n"
            return formatted
        elif self.format_type == OutputFormat.HTML:
            formatted = '<div class="tool-results"><strong>📊 Tool Results:</strong><ul>'
            for result in tool_results:
                success = result.get("success", False)
                content = result.get("content", "")
                status = "✅" if success else "❌"
                formatted += f'<li>{status} {content}</li>'
            formatted += "</ul></div>"
            return formatted
        else:
            formatted = "Tool Results:\n"
            for result in tool_results:
                success = result.get("success", False)
                content = result.get("content", "")
                status = "✓" if success else "✗"
                formatted += f"{status} {content}\n"
            return formatted
    
    async def _format_knowledge(self, chunk: Dict[str, Any]) -> str:
        """Format knowledge retrieval events."""
        knowledge = chunk.get("knowledge", [])
        
        if not self.include_metadata or not knowledge:
            return ""
        
        if self.format_type == OutputFormat.MARKDOWN:
            formatted = "📚 **Retrieved Knowledge:**\n"
            for doc in knowledge:
                score = doc.get("relevance_score", 0.0)
                source = doc.get("source", "unknown")
                formatted += f"- {source} (relevance: {score:.2f})\n"
            return formatted
        else:
            return f"Retrieved {len(knowledge)} knowledge documents\n"
    
    async def _format_streaming_tool_calls(self, tool_calls: list) -> str:
        """Format streaming tool call deltas."""
        if not tool_calls:
            return ""
        
        # For streaming, we might get partial tool calls
        # This is a simplified implementation
        formatted = ""
        for tool_call in tool_calls:
            function = tool_call.get("function", {})
            name = function.get("name", "")
            arguments = function.get("arguments", "")
            
            if name:
                formatted += f"Calling {name}..."
            if arguments:
                formatted += f" with args: {arguments}"
        
        return formatted + "\n" if formatted else ""
    
    def set_format_type(self, format_type: OutputFormat) -> None:
        """Update the output format type."""
        self.format_type = format_type
        logger.debug(f"Updated format type to {format_type.value}")
    
    def update_preferences(self, preferences: Dict[str, Any]) -> None:
        """Update user formatting preferences."""
        self.user_preferences.update(preferences)
        logger.debug(f"Updated formatting preferences: {preferences}")
    
    def reset_state(self) -> None:
        """Reset formatting state for new response."""
        self._in_code_block = False
        self._code_language = ""
        self._accumulated_content = ""
        logger.debug("Reset formatter state")