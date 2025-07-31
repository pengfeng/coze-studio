"""Tests for tool call validation."""

import pytest
from llm_agent.tools.tool_validation import validate_tool_calls, ToolCallValidator, ValidationResult
from llm_agent.events.agent_events import ToolCall


class TestToolCallValidator:
    """Test tool call validation functionality."""
    
    def test_initialization(self):
        """Test validator initialization."""
        validator = ToolCallValidator()
        assert validator.strict_mode == True
        assert validator.auto_correct == False
        assert validator.security_policies == {}
    
    def test_initialization_with_params(self):
        """Test validator initialization with parameters."""
        security_policies = {"allowed_tools": ["calculator"]}
        validator = ToolCallValidator(
            strict_mode=False,
            auto_correct=True,
            security_policies=security_policies
        )
        
        assert validator.strict_mode == False
        assert validator.auto_correct == True
        assert validator.security_policies == security_policies
    
    def test_validate_valid_tool_calls(self, sample_tool_calls, sample_tool_schemas):
        """Test validation of valid tool calls."""
        validator = ToolCallValidator()
        
        result = validator.validate_calls(sample_tool_calls, sample_tool_schemas)
        
        assert result.is_valid == True
        assert len(result.errors) == 0
        assert len(result.warnings) == 0
    
    def test_validate_unknown_tool(self, sample_tool_schemas):
        """Test validation with unknown tool."""
        validator = ToolCallValidator()
        
        tool_calls = [
            {"id": "call_1", "name": "unknown_tool", "arguments": {"input": "test"}}
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        
        assert result.is_valid == False
        assert len(result.errors) == 1
        assert "Unknown tool: unknown_tool" in result.errors[0]
    
    def test_validate_missing_required_parameter(self, sample_tool_schemas):
        """Test validation with missing required parameter."""
        validator = ToolCallValidator(strict_mode=True)
        
        tool_calls = [
            {"id": "call_1", "name": "calculator", "arguments": {"operation": "add", "a": 2}}
            # Missing required parameter 'b'
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        
        assert result.is_valid == False
        assert len(result.errors) == 1
        assert "Missing required parameter: b" in result.errors[0]
    
    def test_validate_missing_parameter_non_strict(self, sample_tool_schemas):
        """Test validation with missing parameter in non-strict mode."""
        validator = ToolCallValidator(strict_mode=False)
        
        tool_calls = [
            {"id": "call_1", "name": "calculator", "arguments": {"operation": "add", "a": 2}}
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        
        assert result.is_valid == True  # Non-strict allows missing params
        assert len(result.warnings) == 1
        assert "Missing required parameter: b" in result.warnings[0]
    
    def test_validate_wrong_parameter_type(self, sample_tool_schemas):
        """Test validation with wrong parameter type."""
        validator = ToolCallValidator()
        
        tool_calls = [
            {"id": "call_1", "name": "calculator", "arguments": {"operation": "add", "a": "not_a_number", "b": 2}}
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        
        assert result.is_valid == False
        assert len(result.errors) == 1
        assert "should be number" in result.errors[0]
    
    def test_auto_correct_missing_parameter(self, sample_tool_schemas):
        """Test auto-correction of missing parameters."""
        validator = ToolCallValidator(strict_mode=False, auto_correct=True)
        
        tool_calls = [
            {"id": "call_1", "name": "calculator", "arguments": {"operation": "add", "a": 2}}
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        
        assert result.is_valid == True
        assert result.corrected_calls is not None
        assert len(result.corrected_calls) == 1
        assert "b" in result.corrected_calls[0]["arguments"]
    
    def test_auto_correct_parameter_type(self, sample_tool_schemas):
        """Test auto-correction of parameter types."""
        validator = ToolCallValidator(strict_mode=False, auto_correct=True)
        
        tool_calls = [
            {"id": "call_1", "name": "calculator", "arguments": {"operation": "add", "a": "2", "b": "3"}}
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        
        assert result.is_valid == True
        assert result.corrected_calls is not None
        assert result.corrected_calls[0]["arguments"]["a"] == 2.0
        assert result.corrected_calls[0]["arguments"]["b"] == 3.0
    
    def test_validate_boolean_conversion(self):
        """Test boolean parameter conversion."""
        validator = ToolCallValidator(strict_mode=False, auto_correct=True)
        
        schema = {
            "bool_tool": {
                "type": "function",
                "function": {
                    "name": "bool_tool",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "flag": {"type": "boolean"}
                        },
                        "required": ["flag"]
                    }
                }
            }
        }
        
        tool_calls = [
            {"id": "call_1", "name": "bool_tool", "arguments": {"flag": "true"}}
        ]
        
        result = validator.validate_calls(tool_calls, schema)
        
        assert result.is_valid == True
        assert result.corrected_calls[0]["arguments"]["flag"] == True
    
    def test_validate_array_parameter(self):
        """Test array parameter validation."""
        validator = ToolCallValidator()
        
        schema = {
            "array_tool": {
                "type": "function",
                "function": {
                    "name": "array_tool",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "items": {"type": "array"}
                        },
                        "required": ["items"]
                    }
                }
            }
        }
        
        # Valid array
        tool_calls = [
            {"id": "call_1", "name": "array_tool", "arguments": {"items": [1, 2, 3]}}
        ]
        
        result = validator.validate_calls(tool_calls, schema)
        assert result.is_valid == True
        
        # Invalid array (string instead)
        tool_calls = [
            {"id": "call_1", "name": "array_tool", "arguments": {"items": "not_an_array"}}
        ]
        
        result = validator.validate_calls(tool_calls, schema)
        assert result.is_valid == False
    
    def test_security_validation_allowed_tools(self, sample_tool_schemas):
        """Test security validation with allowed tools."""
        security_policies = {"allowed_tools": ["calculator"]}
        validator = ToolCallValidator(security_policies=security_policies)
        
        # Allowed tool
        tool_calls = [
            {"id": "call_1", "name": "calculator", "arguments": {"operation": "add", "a": 1, "b": 2}}
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        assert result.is_valid == True
        
        # Disallowed tool
        tool_calls = [
            {"id": "call_1", "name": "weather", "arguments": {"location": "NYC"}}
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        assert result.is_valid == False
        assert "not allowed by security policy" in result.errors[0]
    
    def test_security_validation_dangerous_content(self, sample_tool_schemas):
        """Test security validation for dangerous content."""
        validator = ToolCallValidator()
        
        tool_calls = [
            {"id": "call_1", "name": "weather", "arguments": {"location": "rm -rf /"}}
        ]
        
        result = validator.validate_calls(tool_calls, sample_tool_schemas)
        
        assert result.is_valid == False
        assert "Potentially dangerous content" in result.errors[0]
    
    def test_validate_tool_calls_function(self, sample_tool_calls, sample_tool_schemas):
        """Test the standalone validate_tool_calls function."""
        result = validate_tool_calls(sample_tool_calls, sample_tool_schemas)
        
        assert isinstance(result, ValidationResult)
        assert result.is_valid == True
    
    def test_validate_tool_calls_with_options(self, sample_tool_calls, sample_tool_schemas):
        """Test validate_tool_calls with options."""
        result = validate_tool_calls(
            sample_tool_calls, 
            sample_tool_schemas,
            strict_mode=False,
            auto_correct=True
        )
        
        assert isinstance(result, ValidationResult)
        assert result.is_valid == True
    
    def test_invalid_tool_call_format(self, sample_tool_schemas):
        """Test validation with invalid tool call format."""
        validator = ToolCallValidator()
        
        # Missing required fields
        invalid_calls = [
            {"id": "call_1"}  # Missing name and arguments
        ]
        
        result = validator.validate_calls(invalid_calls, sample_tool_schemas)
        
        assert result.is_valid == False
        assert len(result.errors) >= 1
    
    def test_validation_result_dataclass(self):
        """Test ValidationResult dataclass."""
        result = ValidationResult(
            is_valid=True,
            errors=["error1"],
            warnings=["warning1"],
            corrected_calls=[{"corrected": "call"}]
        )
        
        assert result.is_valid == True
        assert result.errors == ["error1"]
        assert result.warnings == ["warning1"]
        assert result.corrected_calls == [{"corrected": "call"}]