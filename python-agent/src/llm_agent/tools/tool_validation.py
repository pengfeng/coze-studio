"""Tool call validation against schemas and security policies."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from llm_agent.events.agent_events import ToolCall
from llm_agent.utils.exceptions import ValidationError, SchemaError, SecurityError, ToolValidationError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of tool call validation."""
    
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    corrected_calls: Optional[List[Dict[str, Any]]] = None


def validate_tool_calls(
    tool_calls: List[Dict[str, Any]],
    available_tools: Dict[str, Dict[str, Any]],
    strict_mode: bool = True,
    auto_correct: bool = False
) -> ValidationResult:
    """
    Validate LLM-generated tool calls against tool schemas before execution.
    
    Performs comprehensive validation including parameter types, required fields,
    tool availability, and security constraints. Can auto-correct minor issues.
    
    Args:
        tool_calls: List of tool calls from LLM with function names and arguments
        available_tools: Dictionary mapping tool names to their schemas
        strict_mode: Whether to enforce strict schema validation
        auto_correct: Whether to attempt automatic correction of minor errors
        
    Returns:
        ValidationResult containing validation status and any corrections
        
    Raises:
        SchemaError: If tool schema is malformed
        SecurityError: If tool call violates security constraints
    """
    validator = ToolCallValidator(strict_mode=strict_mode, auto_correct=auto_correct)
    return validator.validate_calls(tool_calls, available_tools)


class ToolCallValidator:
    """
    Validates tool calls against schemas and security policies.
    
    Performs parameter validation, security checks, permission verification,
    and schema compliance checking for LLM-generated tool calls.
    """
    
    def __init__(
        self,
        strict_mode: bool = True,
        auto_correct: bool = False,
        security_policies: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Initialize tool call validator.
        
        Args:
            strict_mode: Whether to enforce strict validation
            auto_correct: Whether to attempt auto-correction
            security_policies: Optional security policy constraints
        """
        self.strict_mode = strict_mode
        self.auto_correct = auto_correct
        self.security_policies = security_policies or {}
        
        logger.debug(f"Initialized ToolCallValidator (strict={strict_mode})")
    
    def validate_calls(
        self,
        tool_calls: List[Dict[str, Any]],
        available_tools: Dict[str, Dict[str, Any]]
    ) -> ValidationResult:
        """
        Validate a list of tool calls.
        
        Args:
            tool_calls: List of tool calls to validate
            available_tools: Available tools with schemas
            
        Returns:
            ValidationResult with validation status and details
        """
        try:
            errors = []
            warnings = []
            corrected_calls = [] if self.auto_correct else None
            
            for i, call_dict in enumerate(tool_calls):
                # Convert dict to ToolCall if needed
                if isinstance(call_dict, dict):
                    try:
                        tool_call = ToolCall(
                            id=call_dict.get("id", f"call_{i}"),
                            name=call_dict.get("name", ""),
                            arguments=call_dict.get("arguments", {})
                        )
                    except Exception as e:
                        errors.append(f"Invalid tool call format at index {i}: {e}")
                        continue
                else:
                    tool_call = call_dict
                
                # Validate individual call
                call_result = self._validate_single_call(tool_call, available_tools)
                
                errors.extend([f"Call {i}: {error}" for error in call_result.errors])
                warnings.extend([f"Call {i}: {warning}" for warning in call_result.warnings])
                
                # Add corrected call if auto-correction is enabled
                if self.auto_correct and call_result.corrected_calls:
                    corrected_calls.extend(call_result.corrected_calls)
            
            is_valid = len(errors) == 0
            
            logger.debug(f"Validated {len(tool_calls)} calls: {len(errors)} errors, {len(warnings)} warnings")
            
            return ValidationResult(
                is_valid=is_valid,
                errors=errors,
                warnings=warnings,
                corrected_calls=corrected_calls
            )
            
        except Exception as e:
            error_msg = f"Failed to validate tool calls: {e}"
            logger.error(error_msg)
            raise ValidationError(error_msg, cause=e)
    
    def _validate_single_call(
        self,
        tool_call: ToolCall,
        available_tools: Dict[str, Dict[str, Any]]
    ) -> ValidationResult:
        """Validate a single tool call."""
        errors = []
        warnings = []
        corrected_call = None
        
        # Check if tool exists
        if tool_call.name not in available_tools:
            errors.append(f"Unknown tool: {tool_call.name}")
            return ValidationResult(False, errors, warnings)
        
        tool_schema = available_tools[tool_call.name]
        
        # Validate against schema
        schema_result = self._validate_against_schema(tool_call, tool_schema)
        errors.extend(schema_result.errors)
        warnings.extend(schema_result.warnings)
        
        if self.auto_correct and schema_result.corrected_calls:
            corrected_call = schema_result.corrected_calls[0]
        
        # Security validation
        security_result = self._validate_security(tool_call, tool_schema)
        errors.extend(security_result.errors)
        warnings.extend(security_result.warnings)
        
        is_valid = len(errors) == 0
        corrected_calls = [corrected_call] if corrected_call else None
        
        return ValidationResult(is_valid, errors, warnings, corrected_calls)
    
    def _validate_against_schema(
        self,
        tool_call: ToolCall,
        tool_schema: Dict[str, Any]
    ) -> ValidationResult:
        """Validate tool call against schema."""
        errors = []
        warnings = []
        corrected_arguments = None
        
        # Get schema parameters
        parameters = tool_schema.get("parameters", {})
        required_params = parameters.get("required", [])
        properties = parameters.get("properties", {})
        
        # Check required parameters
        for param in required_params:
            if param not in tool_call.arguments:
                if self.strict_mode:
                    errors.append(f"Missing required parameter: {param}")
                else:
                    warnings.append(f"Missing required parameter: {param}")
                    
                    # Auto-correct by adding default value
                    if self.auto_correct:
                        if corrected_arguments is None:
                            corrected_arguments = tool_call.arguments.copy()
                        
                        default_value = self._get_default_value(properties.get(param, {}))
                        corrected_arguments[param] = default_value
        
        # Check parameter types
        for param, value in tool_call.arguments.items():
            if param in properties:
                prop_schema = properties[param]
                type_result = self._validate_parameter_type(param, value, prop_schema)
                
                if type_result["valid"]:
                    if type_result.get("warning"):
                        warnings.append(type_result["warning"])
                else:
                    if self.strict_mode:
                        errors.append(type_result["error"])
                    else:
                        warnings.append(type_result["error"])
                        
                        # Auto-correct type if possible
                        if self.auto_correct and type_result.get("corrected_value") is not None:
                            if corrected_arguments is None:
                                corrected_arguments = tool_call.arguments.copy()
                            corrected_arguments[param] = type_result["corrected_value"]
            else:
                if self.strict_mode:
                    errors.append(f"Unknown parameter: {param}")
                else:
                    warnings.append(f"Unknown parameter: {param}")
        
        corrected_calls = None
        if corrected_arguments is not None:
            corrected_calls = [{
                "id": tool_call.id,
                "name": tool_call.name,
                "arguments": corrected_arguments
            }]
        
        return ValidationResult(len(errors) == 0, errors, warnings, corrected_calls)
    
    def _validate_parameter_type(
        self,
        param_name: str,
        value: Any,
        prop_schema: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate parameter type against schema."""
        expected_type = prop_schema.get("type", "string")
        
        # Type checking
        if expected_type == "string":
            if not isinstance(value, str):
                return {
                    "valid": False,
                    "error": f"Parameter {param_name} should be string, got {type(value).__name__}",
                    "corrected_value": str(value) if value is not None else ""
                }
        elif expected_type == "number":
            if not isinstance(value, (int, float)):
                try:
                    corrected_value = float(value)
                    return {
                        "valid": True,
                        "warning": f"Parameter {param_name} converted to number",
                        "corrected_value": corrected_value
                    }
                except (ValueError, TypeError):
                    return {
                        "valid": False,
                        "error": f"Parameter {param_name} should be number, got {type(value).__name__}",
                        "corrected_value": 0
                    }
        elif expected_type == "integer":
            if not isinstance(value, int):
                try:
                    corrected_value = int(float(value))
                    return {
                        "valid": True,
                        "warning": f"Parameter {param_name} converted to integer",
                        "corrected_value": corrected_value
                    }
                except (ValueError, TypeError):
                    return {
                        "valid": False,
                        "error": f"Parameter {param_name} should be integer, got {type(value).__name__}",
                        "corrected_value": 0
                    }
        elif expected_type == "boolean":
            if not isinstance(value, bool):
                # Try to convert common boolean representations
                if isinstance(value, str):
                    if value.lower() in ["true", "yes", "1"]:
                        return {
                            "valid": True,
                            "warning": f"Parameter {param_name} converted to boolean",
                            "corrected_value": True
                        }
                    elif value.lower() in ["false", "no", "0"]:
                        return {
                            "valid": True,
                            "warning": f"Parameter {param_name} converted to boolean",
                            "corrected_value": False
                        }
                
                return {
                    "valid": False,
                    "error": f"Parameter {param_name} should be boolean, got {type(value).__name__}",
                    "corrected_value": bool(value)
                }
        elif expected_type == "array":
            if not isinstance(value, list):
                return {
                    "valid": False,
                    "error": f"Parameter {param_name} should be array, got {type(value).__name__}",
                    "corrected_value": [value] if value is not None else []
                }
        elif expected_type == "object":
            if not isinstance(value, dict):
                return {
                    "valid": False,
                    "error": f"Parameter {param_name} should be object, got {type(value).__name__}",
                    "corrected_value": {}
                }
        
        return {"valid": True}
    
    def _validate_security(
        self,
        tool_call: ToolCall,
        tool_schema: Dict[str, Any]
    ) -> ValidationResult:
        """Validate tool call against security policies."""
        errors = []
        warnings = []
        
        # Check if tool is allowed by security policy
        if "allowed_tools" in self.security_policies:
            allowed_tools = self.security_policies["allowed_tools"]
            if tool_call.name not in allowed_tools:
                errors.append(f"Tool {tool_call.name} not allowed by security policy")
        
        # Check for dangerous parameters
        dangerous_patterns = [
            "rm -rf", "del /", "format c:", "DROP TABLE",
            "../", "..\\", "/etc/passwd", "cmd.exe"
        ]
        
        for param, value in tool_call.arguments.items():
            if isinstance(value, str):
                for pattern in dangerous_patterns:
                    if pattern.lower() in value.lower():
                        errors.append(f"Potentially dangerous content in parameter {param}: {pattern}")
        
        return ValidationResult(len(errors) == 0, errors, warnings)
    
    def _get_default_value(self, prop_schema: Dict[str, Any]) -> Any:
        """Get default value for a property based on its schema."""
        if "default" in prop_schema:
            return prop_schema["default"]
        
        prop_type = prop_schema.get("type", "string")
        defaults = {
            "string": "",
            "number": 0,
            "integer": 0,
            "boolean": False,
            "array": [],
            "object": {}
        }
        
        return defaults.get(prop_type, None)