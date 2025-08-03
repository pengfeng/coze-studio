"""Security policy enforcement for tool execution."""

import re
from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass
from enum import Enum

from llm_agent.utils.exceptions import SecurityError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class PolicyAction(Enum):
    """Security policy actions."""
    
    ALLOW = "allow"
    DENY = "deny"
    AUDIT = "audit"
    PROMPT = "prompt"


class PolicySeverity(Enum):
    """Security policy violation severity."""
    
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class SecurityPolicy:
    """Represents a security policy rule."""
    
    policy_id: str
    name: str
    description: str
    action: PolicyAction
    severity: PolicySeverity
    conditions: Dict[str, Any]
    enabled: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "policy_id": self.policy_id,
            "name": self.name,
            "description": self.description,
            "action": self.action.value,
            "severity": self.severity.value,
            "conditions": self.conditions,
            "enabled": self.enabled
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SecurityPolicy":
        """Create from dictionary."""
        return cls(
            policy_id=data["policy_id"],
            name=data["name"],
            description=data["description"],
            action=PolicyAction(data["action"]),
            severity=PolicySeverity(data["severity"]),
            conditions=data["conditions"],
            enabled=data.get("enabled", True)
        )


@dataclass
class PolicyViolation:
    """Represents a security policy violation."""
    
    policy_id: str
    policy_name: str
    severity: PolicySeverity
    message: str
    context: Dict[str, Any]
    recommendation: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "policy_id": self.policy_id,
            "policy_name": self.policy_name,
            "severity": self.severity.value,
            "message": self.message,
            "context": self.context,
            "recommendation": self.recommendation
        }


class PolicyEnforcer:
    """Enforces security policies for tool execution."""
    
    def __init__(self, policies: Optional[List[SecurityPolicy]] = None):
        """
        Initialize policy enforcer.
        
        Args:
            policies: List of security policies to enforce
        """
        self.policies = policies or self._load_default_policies()
        self._compiled_patterns = {}
        self._compile_patterns()
        
    def _load_default_policies(self) -> List[SecurityPolicy]:
        """Load default security policies."""
        return [
            # File system access restrictions
            SecurityPolicy(
                policy_id="fs_read_restriction",
                name="File System Read Restriction",
                description="Restrict reading of sensitive files",
                action=PolicyAction.DENY,
                severity=PolicySeverity.HIGH,
                conditions={
                    "tool_names": ["file_read", "read_file", "cat", "head", "tail"],
                    "parameter_patterns": {
                        "file_path": [
                            r"/etc/passwd",
                            r"/etc/shadow",
                            r".*\.pem$",
                            r".*\.key$",
                            r"/home/.*/.ssh/.*",
                            r"/root/.*"
                        ]
                    }
                }
            ),
            
            # Network access restrictions
            SecurityPolicy(
                policy_id="network_internal_restriction",
                name="Internal Network Access Restriction",
                description="Prevent access to internal network ranges",
                action=PolicyAction.DENY,
                severity=PolicySeverity.MEDIUM,
                conditions={
                    "tool_names": ["http_request", "web_scrape", "api_call"],
                    "parameter_patterns": {
                        "url": [
                            r".*://192\.168\..*",
                            r".*://10\..*",
                            r".*://172\.(1[6-9]|2[0-9]|3[01])\..*",
                            r".*://127\.0\.0\.1.*",
                            r".*://localhost.*"
                        ]
                    }
                }
            ),
            
            # Command execution restrictions
            SecurityPolicy(
                policy_id="dangerous_commands",
                name="Dangerous Command Execution",
                description="Block potentially dangerous system commands",
                action=PolicyAction.DENY,
                severity=PolicySeverity.CRITICAL,
                conditions={
                    "tool_names": ["shell_execute", "run_command", "exec"],
                    "parameter_patterns": {
                        "command": [
                            r".*rm\s+-rf.*",
                            r".*sudo.*",
                            r".*passwd.*",
                            r".*chmod\s+777.*",
                            r".*>/dev/.*",
                            r".*\|\s*sh.*",
                            r".*wget.*\|\s*sh.*",
                            r".*curl.*\|\s*sh.*"
                        ]
                    }
                }
            ),
            
            # Data exfiltration prevention
            SecurityPolicy(
                policy_id="data_exfiltration",
                name="Data Exfiltration Prevention",
                description="Prevent sending large amounts of data externally",
                action=PolicyAction.AUDIT,
                severity=PolicySeverity.MEDIUM,
                conditions={
                    "tool_names": ["send_email", "upload_file", "post_data"],
                    "data_size_mb": 10,
                    "external_domains": True
                }
            ),
            
            # Database access restrictions
            SecurityPolicy(
                policy_id="db_write_restriction",
                name="Database Write Restriction",
                description="Restrict database modification operations",
                action=PolicyAction.PROMPT,
                severity=PolicySeverity.HIGH,
                conditions={
                    "tool_names": ["sql_execute", "db_query"],
                    "sql_operations": ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE"]
                }
            ),
            
            # API key exposure prevention
            SecurityPolicy(
                policy_id="api_key_exposure",
                name="API Key Exposure Prevention",
                description="Prevent exposure of API keys and secrets",
                action=PolicyAction.DENY,
                severity=PolicySeverity.CRITICAL,
                conditions={
                    "parameter_patterns": {
                        "*": [
                            r".*sk-[a-zA-Z0-9]{48}.*",  # OpenAI API keys
                            r".*AIza[0-9A-Za-z\\-_]{35}.*",  # Google API keys
                            r".*AKIA[0-9A-Z]{16}.*",  # AWS access keys
                            r".*ya29\.[0-9A-Za-z\\-_]+.*",  # Google OAuth
                            r".*xox[baprs]-([0-9a-zA-Z]{10,48}).*",  # Slack tokens
                        ]
                    }
                }
            )
        ]
    
    def _compile_patterns(self) -> None:
        """Compile regex patterns for better performance."""
        for policy in self.policies:
            if not policy.enabled:
                continue
                
            policy_patterns = {}
            conditions = policy.conditions
            
            if "parameter_patterns" in conditions:
                for param_name, patterns in conditions["parameter_patterns"].items():
                    compiled_patterns = []
                    for pattern in patterns:
                        try:
                            compiled_patterns.append(re.compile(pattern, re.IGNORECASE))
                        except re.error as e:
                            logger.warning(f"Invalid regex pattern in policy {policy.policy_id}: {pattern}")
                    policy_patterns[param_name] = compiled_patterns
            
            self._compiled_patterns[policy.policy_id] = policy_patterns
    
    def enforce_policies(
        self,
        tool_name: str,
        tool_parameters: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> List[PolicyViolation]:
        """
        Enforce security policies on a tool call.
        
        Args:
            tool_name: Name of the tool being called
            tool_parameters: Parameters being passed to the tool
            context: Additional context for policy evaluation
            
        Returns:
            List of policy violations found
        """
        violations = []
        context = context or {}
        
        for policy in self.policies:
            if not policy.enabled:
                continue
                
            try:
                violation = self._check_policy(policy, tool_name, tool_parameters, context)
                if violation:
                    violations.append(violation)
                    
                    # Log security events
                    logger.warning(f"Security policy violation: {violation.policy_name} - {violation.message}")
                    
            except Exception as e:
                logger.error(f"Error checking policy {policy.policy_id}: {e}")
        
        return violations
    
    def _check_policy(
        self,
        policy: SecurityPolicy,
        tool_name: str,
        tool_parameters: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Optional[PolicyViolation]:
        """Check a single policy against the tool call."""
        conditions = policy.conditions
        
        # Check tool name match
        if "tool_names" in conditions:
            if tool_name not in conditions["tool_names"]:
                return None
        
        # Check parameter patterns
        if "parameter_patterns" in conditions:
            pattern_violations = self._check_parameter_patterns(
                policy, tool_parameters, conditions["parameter_patterns"]
            )
            if pattern_violations:
                return PolicyViolation(
                    policy_id=policy.policy_id,
                    policy_name=policy.name,
                    severity=policy.severity,
                    message=f"Parameter pattern violation: {pattern_violations}",
                    context={"tool_name": tool_name, "parameters": tool_parameters},
                    recommendation=self._get_policy_recommendation(policy)
                )
        
        # Check SQL operations
        if "sql_operations" in conditions:
            sql_violations = self._check_sql_operations(
                tool_parameters, conditions["sql_operations"]
            )
            if sql_violations:
                return PolicyViolation(
                    policy_id=policy.policy_id,
                    policy_name=policy.name,
                    severity=policy.severity,
                    message=f"Dangerous SQL operation detected: {sql_violations}",
                    context={"tool_name": tool_name, "parameters": tool_parameters},
                    recommendation="Use read-only queries or request explicit approval"
                )
        
        # Check data size limits
        if "data_size_mb" in conditions:
            data_size_violation = self._check_data_size(
                tool_parameters, conditions["data_size_mb"]
            )
            if data_size_violation:
                return PolicyViolation(
                    policy_id=policy.policy_id,
                    policy_name=policy.name,
                    severity=policy.severity,
                    message=f"Data size exceeds limit: {data_size_violation}",
                    context={"tool_name": tool_name, "parameters": tool_parameters},
                    recommendation="Reduce data size or use streaming transfer"
                )
        
        return None
    
    def _check_parameter_patterns(
        self,
        policy: SecurityPolicy,
        parameters: Dict[str, Any],
        pattern_conditions: Dict[str, List[str]]
    ) -> Optional[str]:
        """Check parameter values against regex patterns."""
        compiled_patterns = self._compiled_patterns.get(policy.policy_id, {})
        
        for param_name, patterns in compiled_patterns.items():
            if param_name == "*":
                # Check all parameters
                check_params = parameters
            else:
                # Check specific parameter
                if param_name not in parameters:
                    continue
                check_params = {param_name: parameters[param_name]}
            
            for check_param, value in check_params.items():
                if value is None:
                    continue
                    
                value_str = str(value)
                for pattern in patterns:
                    if pattern.search(value_str):
                        return f"Parameter '{check_param}' matches restricted pattern"
        
        return None
    
    def _check_sql_operations(
        self,
        parameters: Dict[str, Any],
        dangerous_operations: List[str]
    ) -> Optional[str]:
        """Check for dangerous SQL operations."""
        sql_params = ["query", "sql", "command", "statement"]
        
        for param in sql_params:
            if param in parameters:
                sql_value = str(parameters[param]).upper()
                for operation in dangerous_operations:
                    if operation.upper() in sql_value:
                        return operation
        
        return None
    
    def _check_data_size(
        self,
        parameters: Dict[str, Any],
        max_size_mb: float
    ) -> Optional[str]:
        """Check data size limits."""
        data_params = ["data", "content", "body", "payload", "file_content"]
        
        for param in data_params:
            if param in parameters:
                value = parameters[param]
                if isinstance(value, (str, bytes)):
                    size_mb = len(value) / (1024 * 1024)
                    if size_mb > max_size_mb:
                        return f"{size_mb:.2f}MB > {max_size_mb}MB"
        
        return None
    
    def _get_policy_recommendation(self, policy: SecurityPolicy) -> str:
        """Get recommendation for policy violation."""
        recommendations = {
            "fs_read_restriction": "Use safe file paths or request explicit permission",
            "network_internal_restriction": "Use public endpoints or configure network access",
            "dangerous_commands": "Use safer alternatives or request administrator approval",
            "data_exfiltration": "Reduce data size or use secure transfer methods",
            "db_write_restriction": "Use read-only operations or request database admin approval",
            "api_key_exposure": "Use environment variables or secure credential storage"
        }
        
        return recommendations.get(policy.policy_id, "Review and modify the request to comply with security policies")
    
    def add_policy(self, policy: SecurityPolicy) -> None:
        """Add a new security policy."""
        self.policies.append(policy)
        self._compile_patterns()
        logger.info(f"Added security policy: {policy.name}")
    
    def remove_policy(self, policy_id: str) -> bool:
        """Remove a security policy."""
        for i, policy in enumerate(self.policies):
            if policy.policy_id == policy_id:
                del self.policies[i]
                if policy_id in self._compiled_patterns:
                    del self._compiled_patterns[policy_id]
                logger.info(f"Removed security policy: {policy_id}")
                return True
        return False
    
    def update_policy(self, policy_id: str, updates: Dict[str, Any]) -> bool:
        """Update an existing security policy."""
        for policy in self.policies:
            if policy.policy_id == policy_id:
                # Update policy attributes
                for key, value in updates.items():
                    if hasattr(policy, key):
                        if key == "action":
                            value = PolicyAction(value)
                        elif key == "severity":
                            value = PolicySeverity(value)
                        setattr(policy, key, value)
                
                # Recompile patterns
                self._compile_patterns()
                logger.info(f"Updated security policy: {policy_id}")
                return True
        return False
    
    def get_policy_summary(self) -> Dict[str, Any]:
        """Get summary of all policies."""
        enabled_policies = [p for p in self.policies if p.enabled]
        disabled_policies = [p for p in self.policies if not p.enabled]
        
        severity_counts = {}
        action_counts = {}
        
        for policy in enabled_policies:
            severity_counts[policy.severity.value] = severity_counts.get(policy.severity.value, 0) + 1
            action_counts[policy.action.value] = action_counts.get(policy.action.value, 0) + 1
        
        return {
            "total_policies": len(self.policies),
            "enabled_policies": len(enabled_policies),
            "disabled_policies": len(disabled_policies),
            "severity_distribution": severity_counts,
            "action_distribution": action_counts,
            "policy_details": [p.to_dict() for p in self.policies]
        }
    
    def test_policy(
        self,
        policy_id: str,
        test_cases: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Test a policy against sample tool calls."""
        policy = None
        for p in self.policies:
            if p.policy_id == policy_id:
                policy = p
                break
        
        if not policy:
            raise SecurityError(f"Policy {policy_id} not found")
        
        results = []
        for test_case in test_cases:
            tool_name = test_case.get("tool_name", "")
            parameters = test_case.get("parameters", {})
            context = test_case.get("context", {})
            
            violation = self._check_policy(policy, tool_name, parameters, context)
            
            results.append({
                "test_case": test_case,
                "violation_detected": violation is not None,
                "violation_details": violation.to_dict() if violation else None
            })
        
        return results