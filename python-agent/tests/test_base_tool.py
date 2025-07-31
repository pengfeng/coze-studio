"""Tests for base tool interface."""

import pytest
from unittest.mock import AsyncMock
from llm_agent.tools.base_tool import BaseTool
from llm_agent.utils.exceptions import ToolError


class ConcreteTool(BaseTool):
    """Concrete implementation of BaseTool for testing."""
    
    def __init__(self, should_fail: bool = False):
        super().__init__("test_tool", "A test tool")
        self.should_fail = should_fail
        self.execution_count = 0
    
    async def execute(self, **kwargs):
        """Execute the tool."""
        self.execution_count += 1
        
        if self.should_fail:
            raise ToolError("Test tool failure")
        
        return {
            "success": True,
            "result": f"Executed with {kwargs}",
            "content": f"Tool executed {self.execution_count} times"
        }
    
    def get_schema(self):
        """Get tool schema."""
        return {
            "type": "function",
            "function": {
                "name": "test_tool",
                "description": "A test tool",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": "Test input"
                        },
                        "count": {
                            "type": "integer", 
                            "description": "Count parameter"
                        }
                    },
                    "required": ["input"]
                }
            }
        }


class TestBaseTool:
    """Test base tool functionality."""
    
    def test_initialization(self):
        """Test tool initialization."""
        tool = ConcreteTool()
        
        assert tool.name == "test_tool"
        assert tool.description == "A test tool"
    
    @pytest.mark.asyncio
    async def test_execute_success(self):
        """Test successful tool execution."""
        tool = ConcreteTool()
        
        result = await tool.execute(input="test", count=1)
        
        assert result["success"] == True
        assert "Executed with" in result["result"]
        assert tool.execution_count == 1
    
    @pytest.mark.asyncio
    async def test_execute_failure(self):
        """Test tool execution failure."""
        tool = ConcreteTool(should_fail=True)
        
        with pytest.raises(ToolError):
            await tool.execute(input="test")
    
    def test_get_schema(self):
        """Test getting tool schema."""
        tool = ConcreteTool()
        
        schema = tool.get_schema()
        
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "test_tool"
        assert "parameters" in schema["function"]
    
    def test_validate_parameters_valid(self):
        """Test parameter validation with valid parameters."""
        tool = ConcreteTool()
        
        params = {"input": "test", "count": 5}
        is_valid = tool.validate_parameters(params)
        
        assert is_valid == True
    
    def test_validate_parameters_missing_required(self):
        """Test parameter validation with missing required parameter."""
        tool = ConcreteTool()
        
        params = {"count": 5}  # Missing required 'input'
        is_valid = tool.validate_parameters(params)
        
        assert is_valid == False
    
    def test_validate_parameters_all_present(self):
        """Test parameter validation with all parameters present."""
        tool = ConcreteTool()
        
        params = {"input": "test", "count": 5}
        is_valid = tool.validate_parameters(params)
        
        assert is_valid == True
    
    def test_get_info(self):
        """Test getting tool information."""
        tool = ConcreteTool()
        
        info = tool.get_info()
        
        assert info["name"] == "test_tool"
        assert info["description"] == "A test tool"
        assert "schema" in info
    
    @pytest.mark.asyncio
    async def test_safe_execute_success(self):
        """Test safe execution with success."""
        tool = ConcreteTool()
        
        result = await tool.safe_execute(input="test", count=1)
        
        assert result["success"] == True
        assert "result" in result
        assert "content" in result
    
    @pytest.mark.asyncio
    async def test_safe_execute_invalid_params(self):
        """Test safe execution with invalid parameters."""
        tool = ConcreteTool()
        
        result = await tool.safe_execute(count=1)  # Missing required 'input'
        
        assert result["success"] == False
        assert result["error"] == "Invalid parameters"
        assert result["content"] == ""
    
    @pytest.mark.asyncio
    async def test_safe_execute_tool_failure(self):
        """Test safe execution with tool failure."""
        tool = ConcreteTool(should_fail=True)
        
        result = await tool.safe_execute(input="test")
        
        assert result["success"] == False
        assert "error" in result
        assert result["content"] == ""
    
    @pytest.mark.asyncio
    async def test_safe_execute_non_dict_result(self):
        """Test safe execution with non-dict result."""
        # Create a tool that returns a string instead of dict
        class StringTool(BaseTool):
            async def execute(self, **kwargs):
                return "string result"
            
            def get_schema(self):
                return {"type": "function", "function": {"name": "string_tool", "parameters": {"type": "object"}}}
        
        tool = StringTool("string_tool", "Returns string")
        result = await tool.safe_execute()
        
        assert result["success"] == True
        assert result["content"] == "string result"
    
    def test_string_representation(self):
        """Test string representation of tool."""
        tool = ConcreteTool()
        
        string_repr = str(tool)
        
        assert "ConcreteTool" in string_repr
        assert "test_tool" in string_repr
    
    def test_validate_parameters_exception_handling(self):
        """Test parameter validation with schema exceptions."""
        # Create tool with invalid schema method
        class BadSchemaTool(BaseTool):
            async def execute(self, **kwargs):
                return {}
            
            def get_schema(self):
                raise Exception("Schema error")
        
        tool = BadSchemaTool("bad_tool", "Bad schema tool")
        result = tool.validate_parameters({"test": "value"})
        
        assert result == False
    
    @pytest.mark.asyncio
    async def test_safe_execute_ensures_required_fields(self):
        """Test that safe_execute ensures result has required fields."""
        # Create tool that returns minimal result
        class MinimalTool(BaseTool):
            async def execute(self, **kwargs):
                return {"custom_field": "value"}
            
            def get_schema(self):
                return {"type": "function", "function": {"name": "minimal", "parameters": {"type": "object"}}}
        
        tool = MinimalTool("minimal", "Minimal tool")
        result = await tool.safe_execute()
        
        assert "success" in result
        assert "content" in result
        assert result["success"] == True
        assert result["custom_field"] == "value"