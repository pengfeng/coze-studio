"""
LLM Agent - Python ReAct Implementation

A Python implementation of the ReAct (Reasoning + Acting) agent pattern
with streaming support, context management, tool calling capabilities,
and production-grade features including checkpoint management, interrupt
handling, usage metrics tracking, and advanced security validation.
"""

__version__ = "0.2.0"
__author__ = "Coze Studio"

# Core classes
from llm_agent.core import ReActAgent, AgentRunner, ConversationContext, AgentState
from llm_agent.tools import BaseTool, validate_tool_calls, ValidationResult, AdvancedToolValidator
from llm_agent.events import AgentEvent, EventType, ToolCall, ToolResult, Document
from llm_agent.utils.exceptions import AgentError, ToolError, LLMError

# Phase 2: Knowledge and parallel execution
from llm_agent.knowledge import KnowledgeRetriever, DocumentProcessor
from llm_agent.tools.tool_executor import ParallelToolExecutor

# Phase 3: Production features
from llm_agent.checkpoint import CheckpointManager, CheckpointMetadata
from llm_agent.interrupts import InterruptHandler, InterruptProcessor, InterruptReason
from llm_agent.metrics import MetricsTracker, UsageMetrics, CostCalculator, UsageExporter
from llm_agent.graph import AgentBuilder, ExecutionGraph, AgentGraphNode
from llm_agent.persona import PersonaRenderer
from llm_agent.tools.tool_selector import ToolSelector
from llm_agent.security import PolicyEnforcer, PermissionManager, AuditLogger

__all__ = [
    # Core classes
    "ReActAgent",
    "AgentRunner", 
    "ConversationContext",
    "AgentState",
    
    # Tools
    "BaseTool",
    "validate_tool_calls",
    "ValidationResult",
    "AdvancedToolValidator",
    "ParallelToolExecutor",
    "ToolSelector",
    
    # Events
    "AgentEvent",
    "EventType", 
    "ToolCall",
    "ToolResult",
    "Document",
    
    # Knowledge (Phase 2)
    "KnowledgeRetriever",
    "DocumentProcessor",
    
    # Checkpoint management (Phase 3)
    "CheckpointManager",
    "CheckpointMetadata",
    
    # Interrupt handling (Phase 3)
    "InterruptHandler",
    "InterruptProcessor", 
    "InterruptReason",
    
    # Usage metrics (Phase 3)
    "MetricsTracker",
    "UsageMetrics",
    "CostCalculator",
    "UsageExporter",
    
    # Agent execution graph (Phase 3)
    "AgentBuilder",
    "ExecutionGraph",
    "AgentGraphNode",
    
    # Persona rendering (Phase 3)
    "PersonaRenderer",
    
    # Security (Phase 3)
    "PolicyEnforcer",
    "PermissionManager", 
    "AuditLogger",
    
    # Exceptions
    "AgentError",
    "ToolError", 
    "LLMError"
]