"""Tool result processing and formatting for LLM consumption."""

import json
import re
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

from llm_agent.events.agent_events import ToolResult
from llm_agent.utils.exceptions import ProcessingError, FormatError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class ResultFormat(Enum):
    """Output format options for tool results."""
    
    RAW = "raw"
    MARKDOWN = "markdown"
    JSON = "json"
    SUMMARY = "summary"


@dataclass
class ProcessedToolResult:
    """Processed tool result ready for LLM consumption."""
    
    tool_call_id: str
    tool_name: str
    success: bool
    formatted_content: str
    metadata: Dict[str, Any]
    processing_info: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "success": self.success,
            "formatted_content": self.formatted_content,
            "metadata": self.metadata,
            "processing_info": self.processing_info
        }


class ToolResultProcessor:
    """
    Process and format tool execution results for LLM consumption.
    
    Transforms raw tool outputs into structured format suitable for
    feeding back to the LLM in ReAct loop. Handles content truncation,
    error formatting, and result correlation.
    """
    
    def __init__(
        self,
        max_content_length: int = 2000,
        default_format: ResultFormat = ResultFormat.MARKDOWN,
        include_metadata: bool = True
    ) -> None:
        """
        Initialize tool result processor.
        
        Args:
            max_content_length: Maximum length for tool result content
            default_format: Default output format for tool results
            include_metadata: Whether to include execution metadata
        """
        self.max_content_length = max_content_length
        self.default_format = default_format
        self.include_metadata = include_metadata
        
        # Processing statistics
        self._processing_stats = {
            "total_processed": 0,
            "truncated_results": 0,
            "error_results": 0,
            "format_failures": 0
        }
        
        logger.debug(f"Initialized ToolResultProcessor (max_length={max_content_length})")
    
    def process_results(
        self,
        tool_results: List[Dict[str, Any]],
        format_preference: Optional[ResultFormat] = None,
        correlation_map: Optional[Dict[str, str]] = None
    ) -> List[ProcessedToolResult]:
        """
        Process and format tool execution results for LLM consumption.
        
        Args:
            tool_results: List of raw tool execution results
            format_preference: Desired output format for tool results
            correlation_map: Optional mapping of tool calls to original requests
            
        Returns:
            List of processed tool results ready for LLM context
            
        Raises:
            ProcessingError: If result processing fails
            FormatError: If result formatting is invalid
        """
        try:
            if not tool_results:
                return []
            
            format_type = format_preference or self.default_format
            processed_results = []
            
            logger.debug(f"Processing {len(tool_results)} tool results")
            
            for result_data in tool_results:
                try:
                    processed_result = self._process_single_result(
                        result_data, format_type, correlation_map
                    )
                    processed_results.append(processed_result)
                    
                except Exception as e:
                    logger.error(f"Failed to process result {result_data.get('tool_call_id', 'unknown')}: {e}")
                    
                    # Create error result
                    error_result = self._create_error_result(result_data, str(e))
                    processed_results.append(error_result)
                    self._processing_stats["format_failures"] += 1
            
            # Update statistics
            self._processing_stats["total_processed"] += len(tool_results)
            
            logger.debug(f"Processed {len(processed_results)} tool results")
            return processed_results
            
        except Exception as e:
            error_msg = f"Tool result processing failed: {e}"
            logger.error(error_msg)
            raise ProcessingError(error_msg, cause=e)
    
    def _process_single_result(
        self,
        result_data: Dict[str, Any],
        format_type: ResultFormat,
        correlation_map: Optional[Dict[str, str]]
    ) -> ProcessedToolResult:
        """Process a single tool result."""
        tool_call_id = result_data.get("tool_call_id", "unknown")
        tool_name = result_data.get("tool_name", "unknown")
        success = result_data.get("success", False)
        
        # Extract raw result content
        raw_result = result_data.get("result", {})
        
        # Format the content based on format preference
        if success:
            formatted_content = self._format_successful_result(raw_result, format_type)
        else:
            formatted_content = self._format_error_result(result_data, format_type)
            self._processing_stats["error_results"] += 1
        
        # Truncate if necessary
        original_length = len(formatted_content)
        if len(formatted_content) > self.max_content_length:
            formatted_content = self._truncate_content(formatted_content, format_type)
            self._processing_stats["truncated_results"] += 1
        
        # Prepare metadata
        metadata = self._prepare_metadata(result_data, correlation_map)
        
        # Processing information
        processing_info = {
            "format_type": format_type.value,
            "original_length": original_length,
            "final_length": len(formatted_content),
            "truncated": original_length > self.max_content_length,
            "processed_at": datetime.utcnow().isoformat() + "Z"
        }
        
        return ProcessedToolResult(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            success=success,
            formatted_content=formatted_content,
            metadata=metadata,
            processing_info=processing_info
        )
    
    def _format_successful_result(
        self,
        raw_result: Dict[str, Any],
        format_type: ResultFormat
    ) -> str:
        """Format successful tool result based on format type."""
        try:
            if format_type == ResultFormat.RAW:
                return self._format_raw(raw_result)
            elif format_type == ResultFormat.MARKDOWN:
                return self._format_markdown(raw_result)
            elif format_type == ResultFormat.JSON:
                return self._format_json(raw_result)
            elif format_type == ResultFormat.SUMMARY:
                return self._format_summary(raw_result)
            else:
                # Default to markdown
                return self._format_markdown(raw_result)
                
        except Exception as e:
            logger.warning(f"Formatting failed, using raw format: {e}")
            return self._format_raw(raw_result)
    
    def _format_error_result(
        self,
        result_data: Dict[str, Any],
        format_type: ResultFormat
    ) -> str:
        """Format error result."""
        error_msg = result_data.get("error", "Unknown error occurred")
        tool_name = result_data.get("tool_name", "unknown")
        
        if format_type == ResultFormat.MARKDOWN:
            return f"**Error in {tool_name}**: {error_msg}"
        elif format_type == ResultFormat.JSON:
            return json.dumps({
                "error": True,
                "tool_name": tool_name,
                "message": error_msg
            }, indent=2)
        elif format_type == ResultFormat.SUMMARY:
            return f"Tool {tool_name} failed: {error_msg}"
        else:
            return f"ERROR: {error_msg}"
    
    def _format_raw(self, result: Dict[str, Any]) -> str:
        """Format result as raw text."""
        if "content" in result:
            return str(result["content"])
        elif "result" in result:
            return str(result["result"])
        else:
            return str(result)
    
    def _format_markdown(self, result: Dict[str, Any]) -> str:
        """Format result as markdown."""
        formatted_parts = []
        
        # Main content
        if "content" in result:
            content = result["content"]
            if isinstance(content, str):
                formatted_parts.append(content)
            else:
                formatted_parts.append(f"```json\n{json.dumps(content, indent=2)}\n```")
        
        # Additional result data
        if "result" in result and result["result"] != result.get("content"):
            formatted_parts.append(f"**Result**: {result['result']}")
        
        # Metadata or additional fields
        excluded_keys = {"content", "result", "success", "error"}
        additional_data = {k: v for k, v in result.items() if k not in excluded_keys}
        
        if additional_data:
            formatted_parts.append("**Additional Data**:")
            for key, value in additional_data.items():
                if isinstance(value, (dict, list)):
                    formatted_parts.append(f"- **{key}**: ```json\n{json.dumps(value, indent=2)}\n```")
                else:
                    formatted_parts.append(f"- **{key}**: {value}")
        
        return "\n\n".join(formatted_parts)
    
    def _format_json(self, result: Dict[str, Any]) -> str:
        """Format result as JSON."""
        try:
            return json.dumps(result, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"JSON formatting failed: {e}")
            return json.dumps({"content": str(result)}, indent=2)
    
    def _format_summary(self, result: Dict[str, Any]) -> str:
        """Format result as a concise summary."""
        # Extract key information for summary
        summary_parts = []
        
        if "content" in result:
            content = str(result["content"])
            # Take first sentence or first 100 characters
            first_sentence = content.split('.')[0] + '.' if '.' in content else content
            summary = first_sentence[:100] + '...' if len(first_sentence) > 100 else first_sentence
            summary_parts.append(summary)
        
        if "result" in result and result["result"] != result.get("content"):
            summary_parts.append(f"Result: {str(result['result'])[:50]}...")
        
        # Include important numeric or boolean results
        for key, value in result.items():
            if key in ["count", "total", "score", "status", "success"] and key != "success":
                summary_parts.append(f"{key}: {value}")
        
        return " | ".join(summary_parts) if summary_parts else "No summary available"
    
    def _truncate_content(self, content: str, format_type: ResultFormat) -> str:
        """Truncate content while preserving format structure."""
        if len(content) <= self.max_content_length:
            return content
        
        target_length = self.max_content_length - 20  # Reserve space for truncation indicator
        
        if format_type == ResultFormat.MARKDOWN:
            # Try to truncate at paragraph boundaries
            paragraphs = content.split('\n\n')
            truncated = ""
            
            for paragraph in paragraphs:
                if len(truncated + paragraph) <= target_length:
                    truncated += paragraph + '\n\n'
                else:
                    break
            
            if truncated:
                return truncated.rstrip() + "\n\n... [truncated]"
            else:
                return content[:target_length] + "... [truncated]"
        
        elif format_type == ResultFormat.JSON:
            # Try to truncate while maintaining valid JSON
            try:
                # Parse and re-serialize with limited depth
                data = json.loads(content)
                truncated_data = self._truncate_json_data(data, target_length)
                return json.dumps(truncated_data, indent=2) + "\n... [truncated]"
            except:
                return content[:target_length] + "... [truncated]"
        
        else:
            # Simple truncation for other formats
            return content[:target_length] + "... [truncated]"
    
    def _truncate_json_data(self, data: Any, max_length: int) -> Any:
        """Recursively truncate JSON data to fit within length limit."""
        current_json = json.dumps(data, indent=2)
        if len(current_json) <= max_length:
            return data
        
        if isinstance(data, dict):
            # Remove items until we fit
            truncated = {}
            for key, value in data.items():
                test_dict = truncated.copy()
                test_dict[key] = value
                if len(json.dumps(test_dict, indent=2)) <= max_length:
                    truncated[key] = value
                else:
                    break
            return truncated
        
        elif isinstance(data, list):
            # Truncate list items
            truncated = []
            for item in data:
                test_list = truncated + [item]
                if len(json.dumps(test_list, indent=2)) <= max_length:
                    truncated.append(item)
                else:
                    break
            return truncated
        
        else:
            # Truncate string representation
            str_data = str(data)
            if len(str_data) > max_length:
                return str_data[:max_length - 10] + "..."
            return data
    
    def _prepare_metadata(
        self,
        result_data: Dict[str, Any],
        correlation_map: Optional[Dict[str, str]]
    ) -> Dict[str, Any]:
        """Prepare metadata for processed result."""
        metadata = {}
        
        if self.include_metadata:
            # Include execution metadata
            metadata.update({
                "execution_time_ms": result_data.get("execution_time_ms", 0),
                "retry_count": result_data.get("metadata", {}).get("retry_count", 0),
                "arguments": result_data.get("metadata", {}).get("arguments", {})
            })
            
            # Add correlation information
            if correlation_map:
                tool_call_id = result_data.get("tool_call_id")
                if tool_call_id in correlation_map:
                    metadata["original_request"] = correlation_map[tool_call_id]
            
            # Include error information for failed results
            if not result_data.get("success", False):
                metadata["error_details"] = {
                    "error_message": result_data.get("error", "Unknown error"),
                    "error_type": result_data.get("metadata", {}).get("error_type", "unknown")
                }
        
        return metadata
    
    def _create_error_result(
        self,
        result_data: Dict[str, Any],
        processing_error: str
    ) -> ProcessedToolResult:
        """Create a processed result for processing errors."""
        return ProcessedToolResult(
            tool_call_id=result_data.get("tool_call_id", "unknown"),
            tool_name=result_data.get("tool_name", "unknown"),
            success=False,
            formatted_content=f"Processing error: {processing_error}",
            metadata={"processing_error": True},
            processing_info={
                "format_type": "error",
                "original_length": 0,
                "final_length": len(processing_error),
                "truncated": False,
                "processed_at": datetime.utcnow().isoformat() + "Z"
            }
        )
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics."""
        stats = self._processing_stats.copy()
        
        total = stats["total_processed"]
        if total > 0:
            stats["truncation_rate"] = stats["truncated_results"] / total
            stats["error_rate"] = stats["error_results"] / total
            stats["format_failure_rate"] = stats["format_failures"] / total
        else:
            stats.update({
                "truncation_rate": 0.0,
                "error_rate": 0.0,
                "format_failure_rate": 0.0
            })
        
        return stats
    
    def reset_stats(self) -> None:
        """Reset processing statistics."""
        self._processing_stats = {
            "total_processed": 0,
            "truncated_results": 0,
            "error_results": 0,
            "format_failures": 0
        }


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
    processor = ToolResultProcessor(
        max_content_length=max_content_length,
        default_format=format_preference,
        include_metadata=include_metadata
    )
    
    processed_results = processor.process_results(
        tool_results, format_preference, correlation_map
    )
    
    return [result.to_dict() for result in processed_results]


class ResultCorrelator:
    """Correlates tool results with original requests and context."""
    
    def __init__(self) -> None:
        """Initialize result correlator."""
        self.correlation_map: Dict[str, Dict[str, Any]] = {}
    
    def register_request(
        self,
        tool_call_id: str,
        original_request: str,
        context: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Register an original request for later correlation.
        
        Args:
            tool_call_id: ID of the tool call
            original_request: Original user request that led to this tool call
            context: Additional context information
        """
        self.correlation_map[tool_call_id] = {
            "original_request": original_request,
            "context": context or {},
            "registered_at": datetime.utcnow().isoformat() + "Z"
        }
    
    def get_correlation_map(self) -> Dict[str, str]:
        """Get correlation map for tool result processing."""
        return {
            tool_call_id: data["original_request"]
            for tool_call_id, data in self.correlation_map.items()
        }
    
    def get_context(self, tool_call_id: str) -> Optional[Dict[str, Any]]:
        """Get context for a specific tool call."""
        return self.correlation_map.get(tool_call_id, {}).get("context")
    
    def clear_correlation(self, tool_call_id: str) -> None:
        """Clear correlation data for a tool call."""
        self.correlation_map.pop(tool_call_id, None)
    
    def clear_all_correlations(self) -> None:
        """Clear all correlation data."""
        self.correlation_map.clear()