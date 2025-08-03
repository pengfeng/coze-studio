"""Usage tracking and metrics collection for agent execution."""

import time
from typing import Any, Dict, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict, field

from llm_agent.metrics.cost_calculator import CostCalculator
from llm_agent.utils.exceptions import MetricsError, PricingError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class UsageMetrics:
    """Usage metrics for agent execution."""
    
    # Basic metrics
    tokens_used: int
    cost_usd: float
    execution_time_ms: int
    tool_calls_count: int
    model_calls_count: int
    timestamp: datetime
    
    # Detailed breakdown
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    
    # Model-specific metrics
    model_name: Optional[str] = None
    model_calls: List[Dict[str, Any]] = field(default_factory=list)
    
    # Tool-specific metrics
    tool_executions: List[Dict[str, Any]] = field(default_factory=list)
    
    # Performance metrics
    first_token_latency_ms: Optional[int] = None
    tokens_per_second: Optional[float] = None
    
    # Context metrics
    context_length: int = 0
    context_truncated: bool = False
    
    # Session metrics
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    agent_type: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = asdict(self)
        result["timestamp"] = self.timestamp.isoformat()
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UsageMetrics":
        """Create from dictionary."""
        data = data.copy()
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)
    
    def add_model_call(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        cost: float
    ) -> None:
        """Add a model call to metrics."""
        self.model_calls.append({
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
            "cost": cost,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        self.model_calls_count += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.tokens_used += input_tokens + output_tokens
        self.cost_usd += cost
    
    def add_tool_execution(
        self,
        tool_name: str,
        execution_time_ms: int,
        success: bool,
        result_size_bytes: int = 0
    ) -> None:
        """Add a tool execution to metrics."""
        self.tool_executions.append({
            "tool_name": tool_name,
            "execution_time_ms": execution_time_ms,
            "success": success,
            "result_size_bytes": result_size_bytes,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        self.tool_calls_count += 1
    
    def calculate_derived_metrics(self) -> None:
        """Calculate derived metrics from collected data."""
        if self.output_tokens > 0 and self.execution_time_ms > 0:
            self.tokens_per_second = (self.output_tokens / self.execution_time_ms) * 1000
        
        if self.model_calls:
            # Calculate first token latency (from first model call)
            first_call = self.model_calls[0]
            self.first_token_latency_ms = first_call.get("latency_ms")


class MetricsTracker:
    """Tracks and calculates token usage, costs, and performance metrics."""
    
    def __init__(self, pricing_config: Optional[Dict[str, float]] = None):
        """
        Initialize metrics tracker.
        
        Args:
            pricing_config: Model pricing configuration
        """
        self.cost_calculator = CostCalculator(pricing_config)
        self._session_metrics: Dict[str, UsageMetrics] = {}
        self._start_times: Dict[str, float] = {}
        
    def start_tracking(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        agent_type: Optional[str] = None
    ) -> None:
        """Start tracking metrics for a session."""
        self._start_times[session_id] = time.time() * 1000  # milliseconds
        
        self._session_metrics[session_id] = UsageMetrics(
            tokens_used=0,
            cost_usd=0.0,
            execution_time_ms=0,
            tool_calls_count=0,
            model_calls_count=0,
            timestamp=datetime.utcnow(),
            session_id=session_id,
            user_id=user_id,
            agent_type=agent_type
        )
        
        logger.debug(f"Started tracking metrics for session {session_id}")
    
    def track_model_call(
        self,
        session_id: str,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: Optional[int] = None,
        cached_tokens: int = 0
    ) -> None:
        """Track a model API call."""
        if session_id not in self._session_metrics:
            self.start_tracking(session_id)
        
        metrics = self._session_metrics[session_id]
        
        # Calculate cost
        cost = self.cost_calculator.calculate_model_cost(
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens
        )
        
        # Add to metrics
        metrics.add_model_call(
            model=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms or 0,
            cost=cost
        )
        
        metrics.model_name = model_name
        metrics.cached_tokens += cached_tokens
        
        logger.debug(f"Tracked model call: {model_name}, {input_tokens}+{output_tokens} tokens, ${cost:.4f}")
    
    def track_tool_execution(
        self,
        session_id: str,
        tool_name: str,
        execution_time_ms: int,
        success: bool,
        result_size_bytes: int = 0
    ) -> None:
        """Track a tool execution."""
        if session_id not in self._session_metrics:
            self.start_tracking(session_id)
        
        metrics = self._session_metrics[session_id]
        metrics.add_tool_execution(
            tool_name=tool_name,
            execution_time_ms=execution_time_ms,
            success=success,
            result_size_bytes=result_size_bytes
        )
        
        logger.debug(f"Tracked tool execution: {tool_name}, {execution_time_ms}ms, success={success}")
    
    def track_context_usage(
        self,
        session_id: str,
        context_length: int,
        truncated: bool = False
    ) -> None:
        """Track context window usage."""
        if session_id not in self._session_metrics:
            self.start_tracking(session_id)
        
        metrics = self._session_metrics[session_id]
        metrics.context_length = context_length
        metrics.context_truncated = truncated
        
        logger.debug(f"Tracked context usage: {context_length} tokens, truncated={truncated}")
    
    def finish_tracking(self, session_id: str) -> UsageMetrics:
        """Finish tracking and get final metrics."""
        if session_id not in self._session_metrics:
            raise MetricsError(f"No metrics found for session {session_id}")
        
        metrics = self._session_metrics[session_id]
        
        # Calculate execution time
        if session_id in self._start_times:
            end_time = time.time() * 1000
            metrics.execution_time_ms = int(end_time - self._start_times[session_id])
            del self._start_times[session_id]
        
        # Calculate derived metrics
        metrics.calculate_derived_metrics()
        
        logger.info(f"Finished tracking session {session_id}: "
                   f"{metrics.tokens_used} tokens, ${metrics.cost_usd:.4f}, "
                   f"{metrics.execution_time_ms}ms")
        
        # Return copy and cleanup
        final_metrics = UsageMetrics.from_dict(metrics.to_dict())
        del self._session_metrics[session_id]
        
        return final_metrics
    
    def get_current_metrics(self, session_id: str) -> Optional[UsageMetrics]:
        """Get current metrics for a session."""
        if session_id not in self._session_metrics:
            return None
        
        # Update execution time
        metrics = self._session_metrics[session_id]
        if session_id in self._start_times:
            current_time = time.time() * 1000
            metrics.execution_time_ms = int(current_time - self._start_times[session_id])
        
        return metrics
    
    def get_session_summary(self, session_id: str) -> Dict[str, Any]:
        """Get summary of session metrics."""
        metrics = self.get_current_metrics(session_id)
        if not metrics:
            return {"error": f"No metrics found for session {session_id}"}
        
        # Calculate averages
        avg_tokens_per_call = metrics.tokens_used / max(metrics.model_calls_count, 1)
        avg_cost_per_call = metrics.cost_usd / max(metrics.model_calls_count, 1)
        avg_tool_time = 0
        
        if metrics.tool_executions:
            total_tool_time = sum(t["execution_time_ms"] for t in metrics.tool_executions)
            avg_tool_time = total_tool_time / len(metrics.tool_executions)
        
        return {
            "session_id": session_id,
            "total_tokens": metrics.tokens_used,
            "total_cost_usd": metrics.cost_usd,
            "execution_time_ms": metrics.execution_time_ms,
            "model_calls": metrics.model_calls_count,
            "tool_calls": metrics.tool_calls_count,
            "avg_tokens_per_call": avg_tokens_per_call,
            "avg_cost_per_call": avg_cost_per_call,
            "avg_tool_execution_ms": avg_tool_time,
            "context_length": metrics.context_length,
            "context_truncated": metrics.context_truncated,
            "first_token_latency_ms": metrics.first_token_latency_ms,
            "tokens_per_second": metrics.tokens_per_second
        }


def track_usage_metrics(
    agent_execution: Dict[str, Any],
    pricing_config: Dict[str, float],
    session_id: Optional[str] = None,
    user_id: Optional[str] = None
) -> UsageMetrics:
    """
    Track and calculate token usage, costs, and performance metrics for agent execution.
    
    Monitors resource consumption across LLM calls, tool executions, and
    knowledge retrievals. Calculates costs based on current pricing models
    and tracks performance metrics for optimization.
    
    Args:
        agent_execution: Complete agent execution data with all events
        pricing_config: Dictionary containing model pricing per token/request
        session_id: Optional session identifier for metric aggregation
        user_id: Optional user identifier for usage tracking
        
    Returns:
        UsageMetrics object containing comprehensive usage statistics
        
    Raises:
        MetricsError: If metric calculation fails
        PricingError: If pricing configuration is invalid
    """
    try:
        tracker = MetricsTracker(pricing_config)
        
        # Extract session info
        exec_session_id = session_id or agent_execution.get("session_id", "unknown")
        exec_user_id = user_id or agent_execution.get("user_id")
        
        # Start tracking
        tracker.start_tracking(
            session_id=exec_session_id,
            user_id=exec_user_id,
            agent_type=agent_execution.get("agent_type", "react")
        )
        
        # Process events
        events = agent_execution.get("events", [])
        
        for event in events:
            event_type = event.get("type")
            event_data = event.get("data", {})
            
            if event_type == "llm_request":
                tracker.track_model_call(
                    session_id=exec_session_id,
                    model_name=event_data.get("model", "unknown"),
                    input_tokens=event_data.get("input_tokens", 0),
                    output_tokens=event_data.get("output_tokens", 0),
                    latency_ms=event_data.get("latency_ms"),
                    cached_tokens=event_data.get("cached_tokens", 0)
                )
            
            elif event_type == "tool_execution":
                tracker.track_tool_execution(
                    session_id=exec_session_id,
                    tool_name=event_data.get("tool_name", "unknown"),
                    execution_time_ms=event_data.get("execution_time_ms", 0),
                    success=event_data.get("success", True),
                    result_size_bytes=event_data.get("result_size_bytes", 0)
                )
            
            elif event_type == "context_update":
                tracker.track_context_usage(
                    session_id=exec_session_id,
                    context_length=event_data.get("context_length", 0),
                    truncated=event_data.get("truncated", False)
                )
        
        # Extract direct metrics if available
        if "metrics" in agent_execution:
            direct_metrics = agent_execution["metrics"]
            
            # Track additional model calls
            if "model_calls" in direct_metrics:
                for call in direct_metrics["model_calls"]:
                    tracker.track_model_call(
                        session_id=exec_session_id,
                        model_name=call.get("model", "unknown"),
                        input_tokens=call.get("input_tokens", 0),
                        output_tokens=call.get("output_tokens", 0),
                        latency_ms=call.get("latency_ms"),
                        cached_tokens=call.get("cached_tokens", 0)
                    )
            
            # Track tool executions
            if "tool_executions" in direct_metrics:
                for execution in direct_metrics["tool_executions"]:
                    tracker.track_tool_execution(
                        session_id=exec_session_id,
                        tool_name=execution.get("tool_name", "unknown"),
                        execution_time_ms=execution.get("execution_time_ms", 0),
                        success=execution.get("success", True),
                        result_size_bytes=execution.get("result_size_bytes", 0)
                    )
        
        # Finish tracking
        final_metrics = tracker.finish_tracking(exec_session_id)
        
        logger.info(f"Tracked usage metrics: {final_metrics.tokens_used} tokens, "
                   f"${final_metrics.cost_usd:.4f}, {final_metrics.execution_time_ms}ms")
        
        return final_metrics
        
    except Exception as e:
        raise MetricsError(f"Failed to track usage metrics: {e}", cause=e)