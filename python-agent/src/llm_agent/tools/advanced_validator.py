"""Advanced tool validation with security and compliance checks."""

from typing import Dict, Any, List, Optional, Set, Tuple
from dataclasses import dataclass

from llm_agent.tools.tool_validation import ToolValidationError, ValidationResult
from llm_agent.security.policy_enforcer import PolicyEnforcer, PolicyViolation
from llm_agent.security.permission_manager import PermissionManager, ResourceType, PermissionLevel
from llm_agent.security.audit_logger import AuditLogger, AuditEventType, AuditSeverity
from llm_agent.utils.exceptions import SecurityError, SchemaError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SecurityValidationResult:
    """Result of security validation."""
    
    is_valid: bool
    policy_violations: List[PolicyViolation]
    permission_granted: bool
    security_score: float  # 0.0 to 1.0
    recommendations: List[str]
    audit_event_id: Optional[str] = None


class AdvancedToolValidator:
    """Advanced tool validator with security and compliance features."""
    
    def __init__(
        self,
        policy_enforcer: Optional[PolicyEnforcer] = None,
        permission_manager: Optional[PermissionManager] = None,
        audit_logger: Optional[AuditLogger] = None
    ):
        """
        Initialize advanced validator.
        
        Args:
            policy_enforcer: Security policy enforcer
            permission_manager: Permission manager
            audit_logger: Audit logger
        """
        self.policy_enforcer = policy_enforcer or PolicyEnforcer()
        self.permission_manager = permission_manager or PermissionManager()
        self.audit_logger = audit_logger or AuditLogger()
        
        # Risk scoring weights
        self.risk_weights = {
            "policy_violations": 0.4,
            "permission_level": 0.3,
            "parameter_complexity": 0.1,
            "tool_category": 0.2
        }
    
    def validate_tool_calls(
        self,
        tool_calls: List[Dict[str, Any]],
        available_tools: Dict[str, Dict[str, Any]],
        user_id: str,
        session_id: str,
        context: Optional[Dict[str, Any]] = None,
        strict_mode: bool = True,
        auto_correct: bool = False
    ) -> Tuple[List[Dict[str, Any]], List[SecurityValidationResult]]:
        """
        Validate tool calls with comprehensive security checks.
        
        Args:
            tool_calls: List of tool calls from LLM
            available_tools: Dictionary mapping tool names to their schemas
            user_id: User making the tool calls
            session_id: Current session ID
            context: Additional context for validation
            strict_mode: Whether to enforce strict validation
            auto_correct: Whether to attempt automatic correction
            
        Returns:
            Tuple of (valid tool calls, security validation results)
        """
        valid_tool_calls = []
        security_results = []
        context = context or {}
        
        for tool_call in tool_calls:
            try:
                # Basic schema validation first
                schema_result = self._validate_tool_schema(tool_call, available_tools, strict_mode)
                
                if not schema_result.is_valid and not auto_correct:
                    # Log validation failure
                    audit_event_id = self.audit_logger.log_tool_execution(
                        user_id=user_id,
                        session_id=session_id,
                        tool_name=tool_call.get("name", "unknown"),
                        tool_parameters=tool_call.get("arguments", {}),
                        outcome="schema_validation_failed",
                        error_message="; ".join(schema_result.errors)
                    )
                    
                    security_results.append(SecurityValidationResult(
                        is_valid=False,
                        policy_violations=[],
                        permission_granted=False,
                        security_score=0.0,
                        recommendations=["Fix schema validation errors"],
                        audit_event_id=audit_event_id
                    ))
                    continue
                
                # Security validation
                security_result = self._validate_tool_security(
                    tool_call=tool_call,
                    user_id=user_id,
                    session_id=session_id,
                    context=context
                )
                
                if security_result.is_valid or not strict_mode:
                    # Apply auto-corrections if enabled
                    if auto_correct and schema_result.corrected_calls:
                        tool_call = schema_result.corrected_calls[0]
                    
                    valid_tool_calls.append(tool_call)
                
                security_results.append(security_result)
                
            except Exception as e:
                logger.error(f"Error validating tool call: {e}")
                
                # Log error
                audit_event_id = self.audit_logger.log_tool_execution(
                    user_id=user_id,
                    session_id=session_id,
                    tool_name=tool_call.get("name", "unknown"),
                    tool_parameters=tool_call.get("arguments", {}),
                    outcome="validation_error",
                    error_message=str(e)
                )
                
                security_results.append(SecurityValidationResult(
                    is_valid=False,
                    policy_violations=[],
                    permission_granted=False,
                    security_score=0.0,
                    recommendations=["Fix validation errors"],
                    audit_event_id=audit_event_id
                ))
        
        return valid_tool_calls, security_results
    
    def _validate_tool_schema(
        self,
        tool_call: Dict[str, Any],
        available_tools: Dict[str, Dict[str, Any]],
        strict_mode: bool
    ) -> ValidationResult:
        """Validate tool call against schema."""
        from llm_agent.tools.tool_validation import validate_tool_calls
        
        # Use the existing validation function
        return validate_tool_calls(
            tool_calls=[tool_call],
            available_tools=available_tools,
            strict_mode=strict_mode,
            auto_correct=False
        )
    
    def _validate_tool_security(
        self,
        tool_call: Dict[str, Any],
        user_id: str,
        session_id: str,
        context: Dict[str, Any]
    ) -> SecurityValidationResult:
        """Perform comprehensive security validation."""
        tool_name = tool_call.get("name", "")
        tool_parameters = tool_call.get("arguments", {})
        
        # 1. Policy enforcement
        policy_violations = self.policy_enforcer.enforce_policies(
            tool_name=tool_name,
            tool_parameters=tool_parameters,
            context=context
        )
        
        # 2. Permission checking
        permission_granted = self._check_tool_permissions(
            tool_name=tool_name,
            tool_parameters=tool_parameters,
            user_id=user_id,
            context=context
        )
        
        # 3. Risk scoring
        security_score = self._calculate_security_score(
            tool_name=tool_name,
            tool_parameters=tool_parameters,
            policy_violations=policy_violations,
            permission_granted=permission_granted
        )
        
        # 4. Generate recommendations
        recommendations = self._generate_security_recommendations(
            policy_violations=policy_violations,
            permission_granted=permission_granted,
            security_score=security_score
        )
        
        # 5. Audit logging
        outcome = "success" if not policy_violations and permission_granted else "security_denied"
        audit_event_id = self.audit_logger.log_tool_execution(
            user_id=user_id,
            session_id=session_id,
            tool_name=tool_name,
            tool_parameters=tool_parameters,
            outcome=outcome
        )
        
        # Log policy violations
        for violation in policy_violations:
            self.audit_logger.log_policy_violation(
                user_id=user_id,
                session_id=session_id,
                policy_id=violation.policy_id,
                policy_name=violation.policy_name,
                violation_details=violation.context,
                action_taken="denied" if violation.severity.value in ["high", "critical"] else "logged"
            )
        
        # Log authorization result
        self.audit_logger.log_authorization(
            user_id=user_id,
            session_id=session_id,
            resource=f"tool:{tool_name}",
            action="execute",
            outcome="granted" if permission_granted else "denied",
            permission_checked="tool_execution",
            details={"security_score": security_score}
        )
        
        # Determine if valid (no critical violations and has permission)
        critical_violations = [v for v in policy_violations if v.severity.value == "critical"]
        is_valid = len(critical_violations) == 0 and permission_granted
        
        return SecurityValidationResult(
            is_valid=is_valid,
            policy_violations=policy_violations,
            permission_granted=permission_granted,
            security_score=security_score,
            recommendations=recommendations,
            audit_event_id=audit_event_id
        )
    
    def _check_tool_permissions(
        self,
        tool_name: str,
        tool_parameters: Dict[str, Any],
        user_id: str,
        context: Dict[str, Any]
    ) -> bool:
        """Check if user has permission to execute the tool."""
        # Map tool to resource type
        resource_type = self._get_tool_resource_type(tool_name, tool_parameters)
        resource_path = self._get_tool_resource_path(tool_name, tool_parameters)
        
        # Determine required permission level
        required_level = self._get_required_permission_level(tool_name, tool_parameters)
        
        # Check permission
        return self.permission_manager.check_permission(
            user_id=user_id,
            resource_type=resource_type,
            resource_path=resource_path,
            required_level=required_level,
            context=context
        )
    
    def _get_tool_resource_type(self, tool_name: str, tool_parameters: Dict[str, Any]) -> ResourceType:
        """Map tool to resource type."""
        # Define tool to resource type mapping
        tool_resource_mapping = {
            "file_read": ResourceType.FILE_SYSTEM,
            "file_write": ResourceType.FILE_SYSTEM,
            "http_request": ResourceType.NETWORK,
            "web_scrape": ResourceType.NETWORK,
            "sql_execute": ResourceType.DATABASE,
            "db_query": ResourceType.DATABASE,
            "shell_execute": ResourceType.SYSTEM,
            "run_command": ResourceType.SYSTEM,
            "api_call": ResourceType.API
        }
        
        return tool_resource_mapping.get(tool_name, ResourceType.TOOL)
    
    def _get_tool_resource_path(self, tool_name: str, tool_parameters: Dict[str, Any]) -> str:
        """Get resource path for permission checking."""
        # Extract resource path from parameters
        if tool_name in ["file_read", "file_write"]:
            return tool_parameters.get("file_path", tool_name)
        elif tool_name in ["http_request", "web_scrape"]:
            return tool_parameters.get("url", tool_name)
        elif tool_name in ["sql_execute", "db_query"]:
            return tool_parameters.get("database", tool_name)
        else:
            return tool_name
    
    def _get_required_permission_level(self, tool_name: str, tool_parameters: Dict[str, Any]) -> PermissionLevel:
        """Determine required permission level for tool."""
        # Define permission level requirements
        write_tools = ["file_write", "sql_execute", "shell_execute", "run_command"]
        execute_tools = ["shell_execute", "run_command", "api_call"]
        
        if tool_name in execute_tools:
            return PermissionLevel.EXECUTE
        elif tool_name in write_tools:
            return PermissionLevel.WRITE
        else:
            return PermissionLevel.READ
    
    def _calculate_security_score(
        self,
        tool_name: str,
        tool_parameters: Dict[str, Any],
        policy_violations: List[PolicyViolation],
        permission_granted: bool
    ) -> float:
        """Calculate security risk score (0.0 = high risk, 1.0 = low risk)."""
        score = 1.0
        
        # Deduct for policy violations
        if policy_violations:
            violation_penalty = 0.0
            for violation in policy_violations:
                if violation.severity.value == "critical":
                    violation_penalty += 0.4
                elif violation.severity.value == "high":
                    violation_penalty += 0.3
                elif violation.severity.value == "medium":
                    violation_penalty += 0.2
                else:
                    violation_penalty += 0.1
            
            score -= min(violation_penalty, 0.8) * self.risk_weights["policy_violations"]
        
        # Deduct for permission issues
        if not permission_granted:
            score -= 0.5 * self.risk_weights["permission_level"]
        
        # Deduct for parameter complexity
        param_complexity = self._assess_parameter_complexity(tool_parameters)
        score -= param_complexity * self.risk_weights["parameter_complexity"]
        
        # Deduct for tool category risk
        tool_risk = self._assess_tool_risk(tool_name)
        score -= tool_risk * self.risk_weights["tool_category"]
        
        return max(0.0, min(1.0, score))
    
    def _assess_parameter_complexity(self, tool_parameters: Dict[str, Any]) -> float:
        """Assess complexity/risk of tool parameters (0.0 = simple, 1.0 = complex)."""
        complexity = 0.0
        
        # Large number of parameters
        param_count = len(tool_parameters)
        if param_count > 10:
            complexity += 0.3
        elif param_count > 5:
            complexity += 0.1
        
        # Large parameter values
        for value in tool_parameters.values():
            if isinstance(value, str) and len(value) > 1000:
                complexity += 0.2
                break
        
        # Special characters or patterns
        for value in tool_parameters.values():
            if isinstance(value, str):
                # Check for script injection patterns
                risky_patterns = ["<script", "javascript:", "eval(", "exec(", "system("]
                if any(pattern in value.lower() for pattern in risky_patterns):
                    complexity += 0.5
                    break
        
        return min(1.0, complexity)
    
    def _assess_tool_risk(self, tool_name: str) -> float:
        """Assess inherent risk of tool (0.0 = low risk, 1.0 = high risk)."""
        # Define risk categories
        high_risk_tools = ["shell_execute", "run_command", "sql_execute", "file_write"]
        medium_risk_tools = ["http_request", "web_scrape", "file_read", "db_query"]
        low_risk_tools = ["math_calculate", "text_format", "date_format"]
        
        if tool_name in high_risk_tools:
            return 0.8
        elif tool_name in medium_risk_tools:
            return 0.4
        elif tool_name in low_risk_tools:
            return 0.1
        else:
            return 0.3  # Default medium-low risk
    
    def _generate_security_recommendations(
        self,
        policy_violations: List[PolicyViolation],
        permission_granted: bool,
        security_score: float
    ) -> List[str]:
        """Generate security recommendations."""
        recommendations = []
        
        # Policy violation recommendations
        for violation in policy_violations:
            if violation.recommendation:
                recommendations.append(violation.recommendation)
        
        # Permission recommendations
        if not permission_granted:
            recommendations.append("Request appropriate permissions from administrator")
        
        # Score-based recommendations
        if security_score < 0.3:
            recommendations.append("High security risk detected - review tool usage")
        elif security_score < 0.6:
            recommendations.append("Medium security risk - consider safer alternatives")
        
        # Generic recommendations
        if not recommendations:
            recommendations.append("Tool call appears secure - proceed with caution")
        
        return recommendations
    
    def get_validation_summary(
        self,
        security_results: List[SecurityValidationResult]
    ) -> Dict[str, Any]:
        """Get summary of validation results."""
        total_calls = len(security_results)
        valid_calls = len([r for r in security_results if r.is_valid])
        
        # Calculate statistics
        avg_security_score = sum(r.security_score for r in security_results) / total_calls if total_calls > 0 else 0
        
        violation_counts = {}
        for result in security_results:
            for violation in result.policy_violations:
                policy_id = violation.policy_id
                violation_counts[policy_id] = violation_counts.get(policy_id, 0) + 1
        
        permission_denied_count = len([r for r in security_results if not r.permission_granted])
        
        return {
            "total_tool_calls": total_calls,
            "valid_tool_calls": valid_calls,
            "validation_success_rate": valid_calls / total_calls if total_calls > 0 else 0,
            "average_security_score": avg_security_score,
            "policy_violations": violation_counts,
            "permission_denied_count": permission_denied_count,
            "security_risk_level": self._categorize_risk_level(avg_security_score)
        }
    
    def _categorize_risk_level(self, security_score: float) -> str:
        """Categorize security risk level based on score."""
        if security_score >= 0.8:
            return "low"
        elif security_score >= 0.6:
            return "medium"
        elif security_score >= 0.3:
            return "high"
        else:
            return "critical"


def tool_call_validator(
    tool_calls: List[Dict[str, Any]],
    tool_schemas: Dict[str, Dict[str, Any]],
    security_policies: Optional[Dict[str, Any]] = None,
    user_permissions: Optional[Set[str]] = None
) -> Tuple[List[Dict[str, Any]], List[ToolValidationError]]:
    """
    Validate tool calls before execution with comprehensive checks.
    
    Performs parameter validation, security checks, permission verification,
    and schema compliance. Filters out invalid calls and provides detailed
    error information for debugging.
    
    Args:
        tool_calls: List of tool calls from LLM to validate
        tool_schemas: Dictionary mapping tool names to their JSON schemas
        security_policies: Optional security constraints for tool execution
        user_permissions: Optional set of permissions for the current user
        
    Returns:
        Tuple of (valid tool calls list, validation errors list)
        
    Raises:
        SchemaError: If tool schema is malformed
        SecurityError: If tool call violates security policy
    """
    try:
        # Create validator with default components
        validator = AdvancedToolValidator()
        
        # Mock user context for the function interface
        user_id = "system_user"
        session_id = "system_session"
        
        # Perform validation
        valid_calls, security_results = validator.validate_tool_calls(
            tool_calls=tool_calls,
            available_tools=tool_schemas,
            user_id=user_id,
            session_id=session_id,
            strict_mode=True
        )
        
        # Convert security results to validation errors
        validation_errors = []
        for i, result in enumerate(security_results):
            if not result.is_valid:
                tool_call = tool_calls[i] if i < len(tool_calls) else {}
                tool_name = tool_call.get("name", "unknown")
                
                # Create error messages from violations and recommendations
                error_messages = []
                for violation in result.policy_violations:
                    error_messages.append(f"Policy violation: {violation.message}")
                
                if not result.permission_granted:
                    error_messages.append("Insufficient permissions")
                
                error_messages.extend(result.recommendations)
                
                validation_errors.append(ToolValidationError(
                    tool_name=tool_name,
                    error_type="security_validation",
                    message="; ".join(error_messages) if error_messages else "Validation failed",
                    suggested_fix="Review security requirements and permissions"
                ))
        
        logger.info(f"Validated {len(tool_calls)} tool calls: {len(valid_calls)} valid, {len(validation_errors)} errors")
        return valid_calls, validation_errors
        
    except Exception as e:
        logger.error(f"Tool validation failed: {e}")
        raise SecurityError(f"Tool validation error: {e}", cause=e)