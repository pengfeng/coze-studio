"""Tests for parallel tool execution system."""

import pytest
import asyncio
from unittest.mock import AsyncMock, Mock
from datetime import datetime

from llm_agent.tools.tool_executor import (
    ParallelToolExecutor, parallel_tool_executor, ToolDependencyManager,
    ToolExecutionResult
)
from llm_agent.events.agent_events import ToolCall
from llm_agent.tools.base_tool import BaseTool
from llm_agent.utils.exceptions import ToolExecutionError


class MockTool(BaseTool):
    """Mock tool for testing."""
    
    def __init__(self, name: str, delay: float = 0.1, should_fail: bool = False):
        super().__init__(name, f"Mock tool: {name}")
        self.delay = delay
        self.should_fail = should_fail
        self.call_count = 0
        self.call_history = []
    
    async def execute(self, **kwargs):
        """Mock execution with configurable delay and failure."""
        self.call_count += 1
        self.call_history.append(kwargs)
        
        await asyncio.sleep(self.delay)
        
        if self.should_fail:
            raise Exception(f"Mock failure in {self.name}")
        
        return {
            "success": True,
            "result": f"Mock result from {self.name}",
            "content": f"Executed {self.name} with {kwargs}"
        }
    
    def get_schema(self):
        """Mock schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "parameters": {"type": "object"}
            }
        }


class TestToolExecutionResult:
    """Test ToolExecutionResult dataclass."""
    
    def test_initialization(self):
        """Test result initialization."""
        result = ToolExecutionResult(
            tool_call_id="call_1",
            tool_name="test_tool",
            success=True,
            result={"value": 42},
            execution_time_ms=100,
            error=None,
            metadata={"retry_count": 0}
        )
        
        assert result.tool_call_id == "call_1"
        assert result.tool_name == "test_tool"
        assert result.success == True
        assert result.result == {"value": 42}
        assert result.execution_time_ms == 100
        assert result.error is None
        assert result.metadata == {"retry_count": 0}
    
    def test_to_dict(self):
        """Test result serialization."""
        result = ToolExecutionResult(
            tool_call_id="call_1",
            tool_name="test_tool",
            success=False,
            result={},
            execution_time_ms=50,
            error="Test error",
            metadata={"attempts": 2}
        )
        
        data = result.to_dict()
        
        expected = {
            "tool_call_id": "call_1",
            "tool_name": "test_tool",
            "success": False,
            "result": {},
            "execution_time_ms": 50,
            "error": "Test error",
            "metadata": {"attempts": 2}
        }
        assert data == expected
    
    def test_from_dict(self):
        """Test result deserialization."""
        data = {
            "tool_call_id": "call_1",
            "tool_name": "test_tool",
            "success": True,
            "result": {"data": "test"},
            "execution_time_ms": 75
        }
        
        result = ToolExecutionResult.from_dict(data)
        
        assert result.tool_call_id == "call_1"
        assert result.tool_name == "test_tool"
        assert result.success == True
        assert result.result == {"data": "test"}
        assert result.execution_time_ms == 75


class TestParallelToolExecutor:
    """Test ParallelToolExecutor functionality."""
    
    def test_initialization(self):
        """Test executor initialization."""
        executor = ParallelToolExecutor(
            max_concurrent=3,
            timeout_per_tool=10,
            retry_failed=True,
            max_retries=2
        )
        
        assert executor.max_concurrent == 3
        assert executor.timeout_per_tool == 10
        assert executor.retry_failed == True
        assert executor.max_retries == 2
    
    @pytest.mark.asyncio
    async def test_execute_tools_empty_list(self):
        """Test execution with empty tool list."""
        executor = ParallelToolExecutor()
        
        results = await executor.execute_tools([], {})
        
        assert results == []
    
    @pytest.mark.asyncio
    async def test_execute_single_tool(self):
        """Test execution of single tool."""
        executor = ParallelToolExecutor()
        
        mock_tool = MockTool("test_tool")
        tools = {"test_tool": mock_tool}
        
        tool_calls = [
            ToolCall("call_1", "test_tool", {"param": "value"})
        ]
        
        results = await executor.execute_tools(tool_calls, tools)
        
        assert len(results) == 1
        result = results[0]
        assert result.tool_call_id == "call_1"
        assert result.tool_name == "test_tool"
        assert result.success == True
        assert mock_tool.call_count == 1
    
    @pytest.mark.asyncio
    async def test_execute_multiple_tools_parallel(self):
        """Test parallel execution of multiple tools."""
        executor = ParallelToolExecutor(max_concurrent=3)
        
        # Create tools with different delays
        tools = {
            "tool_a": MockTool("tool_a", delay=0.1),
            "tool_b": MockTool("tool_b", delay=0.2),
            "tool_c": MockTool("tool_c", delay=0.15)
        }
        
        tool_calls = [
            ToolCall("call_1", "tool_a", {}),
            ToolCall("call_2", "tool_b", {}),
            ToolCall("call_3", "tool_c", {})
        ]
        
        start_time = datetime.now()
        results = await executor.execute_tools(tool_calls, tools)
        end_time = datetime.now()
        
        # Should complete in roughly the time of the slowest tool (0.2s + overhead)
        # rather than sum of all tools (0.45s)
        execution_time = (end_time - start_time).total_seconds()
        assert execution_time < 0.4  # Much less than sequential time
        
        assert len(results) == 3
        assert all(result.success for result in results)
        
        # All tools should have been called
        for tool in tools.values():
            assert tool.call_count == 1
    
    @pytest.mark.asyncio
    async def test_execute_with_tool_failure(self):
        """Test execution with failing tool."""
        executor = ParallelToolExecutor(retry_failed=False)
        
        tools = {
            "good_tool": MockTool("good_tool"),
            "bad_tool": MockTool("bad_tool", should_fail=True)
        }
        
        tool_calls = [
            ToolCall("call_1", "good_tool", {}),
            ToolCall("call_2", "bad_tool", {})
        ]
        
        results = await executor.execute_tools(tool_calls, tools)
        
        assert len(results) == 2
        
        # Find results by tool name
        good_result = next(r for r in results if r.tool_name == "good_tool")
        bad_result = next(r for r in results if r.tool_name == "bad_tool")
        
        assert good_result.success == True
        assert bad_result.success == False
        assert "Mock failure" in bad_result.error
    
    @pytest.mark.asyncio
    async def test_execute_with_retry(self):
        """Test execution with retry on failure."""
        executor = ParallelToolExecutor(retry_failed=True, max_retries=2)
        
        # Tool that fails then succeeds
        failing_tool = MockTool("failing_tool", should_fail=True)
        tools = {"failing_tool": failing_tool}
        
        tool_calls = [
            ToolCall("call_1", "failing_tool", {})
        ]
        
        results = await executor.execute_tools(tool_calls, tools)
        
        assert len(results) == 1
        result = results[0]
        
        # Should fail after retries
        assert result.success == False
        assert result.metadata["max_retries_exceeded"] == True
        assert result.metadata["retry_count"] == 2
        
        # Tool should have been called multiple times
        assert failing_tool.call_count == 3  # Initial + 2 retries
    
    @pytest.mark.asyncio
    async def test_execute_with_unknown_tool(self):
        """Test execution with unknown tool."""
        executor = ParallelToolExecutor()
        
        tool_calls = [
            ToolCall("call_1", "unknown_tool", {})
        ]
        
        results = await executor.execute_tools(tool_calls, {})
        
        assert len(results) == 1
        result = results[0]
        assert result.success == False
        assert "not available" in result.error
        assert result.metadata["error_type"] == "tool_not_found"
    
    @pytest.mark.asyncio
    async def test_execute_with_dependencies(self):
        """Test execution with dependency management."""
        executor = ParallelToolExecutor()
        
        tools = {
            "tool_a": MockTool("tool_a", delay=0.1),
            "tool_b": MockTool("tool_b", delay=0.1),
            "tool_c": MockTool("tool_c", delay=0.1)
        }
        
        tool_calls = [
            ToolCall("call_1", "tool_a", {}),
            ToolCall("call_2", "tool_b", {}),
            ToolCall("call_3", "tool_c", {})
        ]
        
        # tool_c depends on tool_a and tool_b
        dependency_map = {
            "call_3": ["call_1", "call_2"]
        }
        
        results = await executor.execute_tools(tool_calls, tools, dependency_map)
        
        assert len(results) == 3
        assert all(result.success for result in results)
        
        # All tools should complete successfully
        for tool in tools.values():
            assert tool.call_count == 1
    
    def test_get_execution_stats(self):
        """Test execution statistics."""
        executor = ParallelToolExecutor()
        
        # Initially empty stats
        stats = executor.get_execution_stats()
        assert stats["total_executions"] == 0
        assert stats["success_rate"] == 0.0
    
    def test_reset_stats(self):
        """Test statistics reset."""
        executor = ParallelToolExecutor()
        
        # Manually update stats
        executor._execution_stats["total_executions"] = 10
        executor._execution_stats["successful_executions"] = 8
        
        executor.reset_stats()
        
        stats = executor.get_execution_stats()
        assert stats["total_executions"] == 0
        assert stats["successful_executions"] == 0


class TestToolDependencyManager:
    """Test ToolDependencyManager functionality."""
    
    def test_initialization(self):
        """Test dependency manager initialization."""
        manager = ToolDependencyManager()
        
        assert manager.dependencies == {}
        assert manager.reverse_dependencies == {}
    
    def test_add_dependency(self):
        """Test adding dependencies."""
        manager = ToolDependencyManager()
        
        manager.add_dependency("tool_b", "tool_a")
        
        assert manager.dependencies["tool_b"] == ["tool_a"]
        assert manager.reverse_dependencies["tool_a"] == ["tool_b"]
    
    def test_add_multiple_dependencies(self):
        """Test adding multiple dependencies."""
        manager = ToolDependencyManager()
        
        manager.add_dependency("tool_c", "tool_a")
        manager.add_dependency("tool_c", "tool_b")
        
        assert set(manager.dependencies["tool_c"]) == {"tool_a", "tool_b"}
        assert manager.reverse_dependencies["tool_a"] == ["tool_c"]
        assert manager.reverse_dependencies["tool_b"] == ["tool_c"]
    
    def test_get_execution_order_no_dependencies(self):
        """Test execution order with no dependencies."""
        manager = ToolDependencyManager()
        
        tool_ids = ["tool_a", "tool_b", "tool_c"]
        execution_order = manager.get_execution_order(tool_ids)
        
        # Should have single batch with all tools
        assert len(execution_order) == 1
        assert set(execution_order[0]) == set(tool_ids)
    
    def test_get_execution_order_with_dependencies(self):
        """Test execution order with dependencies."""
        manager = ToolDependencyManager()
        
        # tool_b depends on tool_a
        manager.add_dependency("tool_b", "tool_a")
        
        tool_ids = ["tool_a", "tool_b"]
        execution_order = manager.get_execution_order(tool_ids)
        
        # Should have two batches: [tool_a], then [tool_b]
        assert len(execution_order) == 2
        assert execution_order[0] == ["tool_a"]
        assert execution_order[1] == ["tool_b"]
    
    def test_get_execution_order_complex_dependencies(self):
        """Test execution order with complex dependencies."""
        manager = ToolDependencyManager()
        
        # Dependencies: D depends on B,C; B depends on A; C depends on A
        manager.add_dependency("tool_b", "tool_a")
        manager.add_dependency("tool_c", "tool_a")
        manager.add_dependency("tool_d", "tool_b")
        manager.add_dependency("tool_d", "tool_c")
        
        tool_ids = ["tool_a", "tool_b", "tool_c", "tool_d"]
        execution_order = manager.get_execution_order(tool_ids)
        
        # Expected order: [tool_a], [tool_b, tool_c], [tool_d]
        assert len(execution_order) == 3
        assert execution_order[0] == ["tool_a"]
        assert set(execution_order[1]) == {"tool_b", "tool_c"}
        assert execution_order[2] == ["tool_d"]
    
    def test_has_circular_dependencies_no_cycle(self):
        """Test circular dependency detection with no cycle."""
        manager = ToolDependencyManager()
        
        manager.add_dependency("tool_b", "tool_a")
        manager.add_dependency("tool_c", "tool_b")
        
        tool_ids = ["tool_a", "tool_b", "tool_c"]
        has_cycle = manager.has_circular_dependencies(tool_ids)
        
        assert has_cycle == False
    
    def test_has_circular_dependencies_with_cycle(self):
        """Test circular dependency detection with cycle."""
        manager = ToolDependencyManager()
        
        # Create circular dependency: A -> B -> C -> A
        manager.add_dependency("tool_b", "tool_a")
        manager.add_dependency("tool_c", "tool_b")
        manager.add_dependency("tool_a", "tool_c")
        
        tool_ids = ["tool_a", "tool_b", "tool_c"]
        has_cycle = manager.has_circular_dependencies(tool_ids)
        
        assert has_cycle == True


@pytest.mark.asyncio
async def test_parallel_tool_executor_function():
    """Test the standalone parallel_tool_executor function."""
    # Create mock tools
    mock_tools = {
        "test_tool": MockTool("test_tool")
    }
    
    tool_calls = [
        {"id": "call_1", "name": "test_tool", "arguments": {"param": "value"}}
    ]
    
    results = await parallel_tool_executor(
        tool_calls, mock_tools, max_concurrent=2
    )
    
    assert len(results) == 1
    call_id, result_data = results[0]
    assert call_id == "call_1"
    assert result_data["success"] == True


class TestParallelExecutionPerformance:
    """Performance and timing tests for parallel execution."""
    
    @pytest.mark.asyncio
    async def test_parallel_faster_than_sequential(self):
        """Test that parallel execution is faster than sequential."""
        # Create tools with significant delays
        tools = {
            "slow_tool_1": MockTool("slow_tool_1", delay=0.2),
            "slow_tool_2": MockTool("slow_tool_2", delay=0.2),
            "slow_tool_3": MockTool("slow_tool_3", delay=0.2)
        }
        
        tool_calls = [
            ToolCall("call_1", "slow_tool_1", {}),
            ToolCall("call_2", "slow_tool_2", {}),
            ToolCall("call_3", "slow_tool_3", {})
        ]
        
        # Parallel execution
        executor = ParallelToolExecutor(max_concurrent=3)
        
        start_time = datetime.now()
        results = await executor.execute_tools(tool_calls, tools)
        parallel_time = (datetime.now() - start_time).total_seconds()
        
        # Should complete in roughly 0.2s (max tool time) + overhead
        # rather than 0.6s (sum of all tools)
        assert parallel_time < 0.4
        assert len(results) == 3
        assert all(result.success for result in results)
    
    @pytest.mark.asyncio
    async def test_concurrency_limiting(self):
        """Test that concurrency is properly limited."""
        # Create many tools
        tools = {}
        tool_calls = []
        
        for i in range(10):
            tool_name = f"tool_{i}"
            tools[tool_name] = MockTool(tool_name, delay=0.1)
            tool_calls.append(ToolCall(f"call_{i}", tool_name, {}))
        
        # Limit concurrency to 3
        executor = ParallelToolExecutor(max_concurrent=3)
        
        start_time = datetime.now()
        results = await executor.execute_tools(tool_calls, tools)
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # With 10 tools, 0.1s each, max_concurrent=3:
        # Should take roughly ceil(10/3) * 0.1 = 0.4s
        assert 0.3 < execution_time < 0.6
        assert len(results) == 10
        assert all(result.success for result in results)