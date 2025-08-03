"""Custom exception classes for the LLM agent system."""

from typing import Any, Dict, Optional


class AgentError(Exception):
    """Base exception for all agent-related errors."""
    
    def __init__(
        self, 
        message: str, 
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.cause = cause
    
    def __str__(self) -> str:
        """String representation of the error."""
        if self.details:
            return f"{self.message} (details: {self.details})"
        return self.message


class LLMError(AgentError):
    """Exception raised for LLM-related errors."""
    pass


class ToolError(AgentError):
    """Exception raised for tool execution errors."""
    pass


class ValidationError(AgentError):
    """Exception raised for validation errors."""
    pass


class ToolValidationError(ValidationError):
    """Exception raised for tool validation errors."""
    
    def __init__(
        self,
        tool_name: str,
        error_type: str,
        message: str,
        suggested_fix: Optional[str] = None
    ) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.error_type = error_type
        self.suggested_fix = suggested_fix


class StreamingError(AgentError):
    """Exception raised for streaming-related errors."""
    pass


class ContextError(AgentError):
    """Exception raised for context management errors."""
    pass


class TokenCountError(ContextError):
    """Exception raised for token counting errors."""
    pass


class SchemaError(ValidationError):
    """Exception raised for schema validation errors."""
    pass


class SecurityError(ValidationError):
    """Exception raised for security policy violations."""
    pass


class FormattingError(StreamingError):
    """Exception raised for response formatting errors."""
    pass


class InterruptError(AgentError):
    """Exception raised for interrupt handling errors."""
    pass


class InterruptTimeoutError(InterruptError):
    """Exception raised when interrupt handling times out."""
    pass


class CheckpointError(AgentError):
    """Exception raised for checkpoint operations."""
    pass


class StorageError(CheckpointError):
    """Exception raised for storage backend errors."""
    pass


class MetricsError(AgentError):
    """Exception raised for metrics tracking errors."""
    pass


class PricingError(MetricsError):
    """Exception raised for pricing calculation errors."""
    pass


class ProcessingError(AgentError):
    """Exception raised for processing errors."""
    pass


class FormatError(ProcessingError):
    """Exception raised for format errors."""
    pass


class TemplateError(AgentError):
    """Exception raised for template rendering errors."""
    pass


class ToolExecutionError(ToolError):
    """Exception raised for tool execution failures."""
    pass


class TimeoutError(AgentError):
    """Exception raised for timeout errors."""
    pass


class ConnectionError(AgentError):
    """Exception raised for connection errors."""
    pass


class KnowledgeError(AgentError):
    """Exception raised for knowledge system errors."""
    pass


class DocumentError(AgentError):
    """Exception raised for document processing errors."""
    pass


class VectorStoreError(AgentError):
    """Exception raised for vector store errors."""
    pass