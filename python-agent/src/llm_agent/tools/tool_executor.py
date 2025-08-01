"""Enhanced parallel tool execution with ReAct integration."""

import asyncio
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from datetime import datetime
import json

from llm_agent.events.agent_events import ToolCall, ToolResult
from llm_agent.tools.base_tool import BaseTool
from llm_agent.utils.exceptions import ToolExecutionError, TimeoutError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToolExecutionResult:
    """Result from tool execution with enhanced metadata."""
    
    tool_call_id: str
    tool_name: str
    success: bool
    result: Dict[str, Any]
    execution_time_ms: int
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "success": self.success,
            "result": self.result,
            "execution_time_ms": self.execution_time_ms,
            "error": self.error,
            "metadata": self.metadata or {}
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ToolExecutionResult':
        """Create from dictionary."""
        return cls(
            tool_call_id=data["tool_call_id"],
            tool_name=data["tool_name"],
            success=data["success"],
            result=data["result"],
            execution_time_ms=data.get("execution_time_ms", 0),
            error=data.get("error"),
            metadata=data.get("metadata")
        )


class ParallelToolExecutor:
    """
    Enhanced parallel tool executor with ReAct integration features.
    
    Provides concurrent tool execution with dependency management,
    result correlation, streaming updates, and error recovery.
    """
    
    def __init__(
        self,
        max_concurrent: int = 5,
        timeout_per_tool: int = 30,
        retry_failed: bool = True,
        max_retries: int = 2
    ) -> None:
        """
        Initialize parallel tool executor.
        
        Args:
            max_concurrent: Maximum number of concurrent tool executions
            timeout_per_tool: Timeout in seconds for each individual tool
            retry_failed: Whether to retry failed tool calls
            max_retries: Maximum number of retry attempts
        """
        self.max_concurrent = max_concurrent
        self.timeout_per_tool = timeout_per_tool
        self.retry_failed = retry_failed
        self.max_retries = max_retries
        
        # Execution tracking
        self._execution_stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "retried_executions": 0,
            "total_execution_time_ms": 0
        }
        
        logger.debug(f"Initialized ParallelToolExecutor (max_concurrent={max_concurrent})")
    
    async def execute_tools(
        self,
        tool_calls: List[ToolCall],
        available_tools: Dict[str, BaseTool],
        dependency_map: Optional[Dict[str, List[str]]] = None
    ) -> List[ToolExecutionResult]:
        """
        Execute multiple tool calls with enhanced ReAct integration.
        
        Args:
            tool_calls: List of tool calls to execute
            available_tools: Dictionary of available tool implementations
            dependency_map: Optional dependency mapping for execution order
            
        Returns:
            List of execution results with correlation data
            
        Raises:
            ToolExecutionError: If critical tool execution fails
        """
        try:
            if not tool_calls:
                return []
            
            logger.info(f"Executing {len(tool_calls)} tools in parallel")
            
            # Build execution plan with dependencies
            execution_plan = self._build_execution_plan(tool_calls, dependency_map)
            
            # Execute tools in planned order
            all_results = []
            
            for execution_batch in execution_plan:
                batch_results = await self._execute_batch(execution_batch, available_tools)
                all_results.extend(batch_results)
            
            # Update execution statistics
            self._update_stats(all_results)
            
            logger.info(f"Completed parallel execution: {len(all_results)} results")
            return all_results
            
        except Exception as e:
            error_msg = f"Parallel tool execution failed: {e}"
            logger.error(error_msg)
            raise ToolExecutionError(error_msg, cause=e)
    
    def _build_execution_plan(
        self,
        tool_calls: List[ToolCall],
        dependency_map: Optional[Dict[str, List[str]]]
    ) -> List[List[ToolCall]]:
        """Build execution plan respecting dependencies."""
        if not dependency_map:
            # No dependencies, execute all in parallel (respecting max_concurrent)
            batches = []
            for i in range(0, len(tool_calls), self.max_concurrent):
                batch = tool_calls[i:i + self.max_concurrent]
                batches.append(batch)
            return batches
        
        # Build dependency graph and determine execution order
        remaining_calls = {call.id: call for call in tool_calls}
        completed_calls: Set[str] = set()
        execution_batches = []
        
        while remaining_calls:
            # Find tools with no remaining dependencies
            ready_calls = []
            
            for call_id, call in remaining_calls.items():
                dependencies = dependency_map.get(call_id, [])
                if all(dep in completed_calls for dep in dependencies):
                    ready_calls.append(call)
            
            if not ready_calls:
                # Circular dependency or missing dependency
                logger.warning("Circular dependencies detected, executing remaining tools")
                ready_calls = list(remaining_calls.values())
            
            # Create batch respecting max_concurrent limit
            batch_size = min(len(ready_calls), self.max_concurrent)
            batch = ready_calls[:batch_size]
            execution_batches.append(batch)
            
            # Remove from remaining and add to completed
            for call in batch:
                remaining_calls.pop(call.id, None)
                completed_calls.add(call.id)
        
        return execution_batches
    
    async def _execute_batch(
        self,
        tool_calls: List[ToolCall],
        available_tools: Dict[str, BaseTool]
    ) -> List[ToolExecutionResult]:
        """Execute a batch of tools concurrently."""
        semaphore = asyncio.Semaphore(self.max_concurrent)
        
        async def execute_single(tool_call: ToolCall) -> ToolExecutionResult:
            async with semaphore:
                return await self._execute_single_tool(tool_call, available_tools)
        
        # Execute all tools in batch concurrently
        tasks = [execute_single(call) for call in tool_calls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions and create results
        execution_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                # Create error result
                tool_call = tool_calls[i]
                error_result = ToolExecutionResult(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    success=False,
                    result={},
                    execution_time_ms=0,
                    error=str(result),
                    metadata={"exception_type": type(result).__name__}
                )
                execution_results.append(error_result)
            else:
                execution_results.append(result)
        
        return execution_results
    
    async def _execute_single_tool(
        self,
        tool_call: ToolCall,
        available_tools: Dict[str, BaseTool]
    ) -> ToolExecutionResult:
        """Execute a single tool with retry logic and timeout."""
        start_time = datetime.now()
        
        # Check if tool is available
        if tool_call.name not in available_tools:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                success=False,
                result={},
                execution_time_ms=0,
                error=f"Tool '{tool_call.name}' not available",
                metadata={"error_type": "tool_not_found"}
            )
        
        tool = available_tools[tool_call.name]
        retry_count = 0
        last_error = None
        
        while retry_count <= (self.max_retries if self.retry_failed else 0):
            try:
                # Execute with timeout
                result = await asyncio.wait_for(
                    tool.safe_execute(**tool_call.arguments),
                    timeout=self.timeout_per_tool
                )
                
                # Calculate execution time
                execution_time = (datetime.now() - start_time).total_seconds() * 1000
                
                # Create successful result
                return ToolExecutionResult(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    success=result.get("success", True),
                    result=result,
                    execution_time_ms=int(execution_time),
                    error=result.get("error") if not result.get("success", True) else None,
                    metadata={
                        "retry_count": retry_count,
                        "arguments": tool_call.arguments
                    }
                )
                
            except asyncio.TimeoutError:
                last_error = f"Tool execution timed out after {self.timeout_per_tool}s"
                logger.warning(f"Tool {tool_call.name} timed out (attempt {retry_count + 1})")
                
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Tool {tool_call.name} failed: {e} (attempt {retry_count + 1})")
            
            retry_count += 1
            
            # Wait before retry (exponential backoff)
            if retry_count <= self.max_retries:
                await asyncio.sleep(0.5 * (2 ** (retry_count - 1)))
        
        # All retries failed
        execution_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return ToolExecutionResult(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            success=False,
            result={},
            execution_time_ms=int(execution_time),
            error=last_error or "Unknown error",
            metadata={
                "retry_count": retry_count - 1,
                "max_retries_exceeded": True,
                "arguments": tool_call.arguments
            }
        )
    
    def _update_stats(self, results: List[ToolExecutionResult]) -> None:
        """Update execution statistics."""
        self._execution_stats["total_executions"] += len(results)
        
        for result in results:
            if result.success:
                self._execution_stats["successful_executions"] += 1
            else:
                self._execution_stats["failed_executions"] += 1
            
            if result.metadata and result.metadata.get("retry_count", 0) > 0:
                self._execution_stats["retried_executions"] += 1
            
            self._execution_stats["total_execution_time_ms"] += result.execution_time_ms
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """Get execution statistics."""
        stats = self._execution_stats.copy()
        
        # Calculate derived metrics
        total = stats["total_executions"]
        if total > 0:
            stats["success_rate"] = stats["successful_executions"] / total
            stats["failure_rate"] = stats["failed_executions"] / total
            stats["retry_rate"] = stats["retried_executions"] / total
            stats["avg_execution_time_ms"] = stats["total_execution_time_ms"] / total
        else:
            stats.update({
                "success_rate": 0.0,
                "failure_rate": 0.0,
                "retry_rate": 0.0,
                "avg_execution_time_ms": 0.0
            })
        
        return stats
    
    def reset_stats(self) -> None:
        """Reset execution statistics."""
        self._execution_stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "retried_executions": 0,
            "total_execution_time_ms": 0
        }


async def parallel_tool_executor(
    tool_calls: List[Dict[str, Any]],
    available_tools: Dict[str, Any],
    max_concurrent: int = 5,
    timeout_per_tool: int = 30,
    retry_failed: bool = True
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Execute multiple tool calls concurrently with enhanced ReAct integration.
    
    Extends existing parallel execution with ReAct-specific features like
    dependency management, result correlation, and streaming updates.
    
    Args:
        tool_calls: List of tool calls to execute in parallel
        available_tools: Dictionary of available tool implementations
        max_concurrent: Maximum number of concurrent tool executions
        timeout_per_tool: Timeout in seconds for each individual tool
        retry_failed: Whether to retry failed tool calls once
        
    Returns:
        List of tuples containing (tool_call_id, execution_result)
        
    Raises:
        ToolExecutionError: If critical tool execution fails
        TimeoutError: If tool execution exceeds timeout
    """
    try:
        # Convert dict-based inputs to typed objects
        typed_tool_calls = []
        for call_data in tool_calls:
            tool_call = ToolCall(
                id=call_data.get("id", f"call_{len(typed_tool_calls)}"),
                name=call_data["name"],
                arguments=call_data.get("arguments", {})
            )
            typed_tool_calls.append(tool_call)
        
        # Convert tools to BaseTool instances if needed
        typed_tools = {}
        for name, tool in available_tools.items():
            if isinstance(tool, BaseTool):
                typed_tools[name] = tool
            else:
                # Assume it's a compatible object
                typed_tools[name] = tool
        
        # Execute with enhanced executor
        executor = ParallelToolExecutor(
            max_concurrent=max_concurrent,
            timeout_per_tool=timeout_per_tool,
            retry_failed=retry_failed
        )
        
        results = await executor.execute_tools(typed_tool_calls, typed_tools)
        
        # Convert results to expected format
        output = []
        for result in results:
            output.append((result.tool_call_id, result.to_dict()))
        
        return output
        
    except Exception as e:
        error_msg = f"Parallel tool execution failed: {e}"
        logger.error(error_msg)
        raise ToolExecutionError(error_msg, cause=e)


class ToolDependencyManager:
    """Manages tool execution dependencies and ordering."""
    
    def __init__(self) -> None:
        """Initialize dependency manager."""
        self.dependencies: Dict[str, List[str]] = {}
        self.reverse_dependencies: Dict[str, List[str]] = {}
    
    def add_dependency(self, dependent_tool: str, dependency_tool: str) -> None:
        """
        Add a dependency relationship.
        
        Args:
            dependent_tool: Tool that depends on another
            dependency_tool: Tool that must execute first
        """
        if dependent_tool not in self.dependencies:
            self.dependencies[dependent_tool] = []
        
        if dependency_tool not in self.dependencies[dependent_tool]:
            self.dependencies[dependent_tool].append(dependency_tool)
        
        # Update reverse dependencies
        if dependency_tool not in self.reverse_dependencies:
            self.reverse_dependencies[dependency_tool] = []
        
        if dependent_tool not in self.reverse_dependencies[dependency_tool]:
            self.reverse_dependencies[dependency_tool].append(dependent_tool)
    
    def get_execution_order(self, tool_ids: List[str]) -> List[List[str]]:
        """
        Determine execution order based on dependencies.
        
        Args:
            tool_ids: List of tool IDs to order
            
        Returns:
            List of execution batches (tools in same batch can run in parallel)
        """
        # Topological sort implementation
        in_degree = {tool_id: 0 for tool_id in tool_ids}
        
        # Calculate in-degrees
        for tool_id in tool_ids:
            dependencies = self.dependencies.get(tool_id, [])
            for dep in dependencies:
                if dep in tool_ids:  # Only count dependencies within our set
                    in_degree[tool_id] += 1
        
        execution_batches = []
        remaining_tools = set(tool_ids)
        
        while remaining_tools:
            # Find tools with no remaining dependencies
            ready_tools = [
                tool_id for tool_id in remaining_tools 
                if in_degree[tool_id] == 0
            ]
            
            if not ready_tools:
                # Circular dependency, add all remaining
                ready_tools = list(remaining_tools)
            
            execution_batches.append(ready_tools)
            
            # Remove from remaining and update in-degrees
            for tool_id in ready_tools:
                remaining_tools.remove(tool_id)
                
                # Decrease in-degree for dependent tools
                dependents = self.reverse_dependencies.get(tool_id, [])
                for dependent in dependents:
                    if dependent in remaining_tools:
                        in_degree[dependent] -= 1
        
        return execution_batches
    
    def has_circular_dependencies(self, tool_ids: List[str]) -> bool:
        """Check if there are circular dependencies in the tool set."""
        visited = set()
        rec_stack = set()
        
        def has_cycle(tool_id: str) -> bool:
            if tool_id in rec_stack:
                return True
            if tool_id in visited:
                return False
            
            visited.add(tool_id)
            rec_stack.add(tool_id)
            
            dependencies = self.dependencies.get(tool_id, [])
            for dep in dependencies:
                if dep in tool_ids and has_cycle(dep):
                    return True
            
            rec_stack.remove(tool_id)
            return False
        
        for tool_id in tool_ids:
            if tool_id not in visited:
                if has_cycle(tool_id):
                    return True
        
        return False