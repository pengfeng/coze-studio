"""Security audit logging for compliance and monitoring."""

import json
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum

from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class AuditEventType(Enum):
    """Types of security audit events."""
    
    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    TOOL_EXECUTION = "tool_execution"
    PERMISSION_GRANT = "permission_grant"
    PERMISSION_REVOKE = "permission_revoke"
    POLICY_VIOLATION = "policy_violation"
    DATA_ACCESS = "data_access"
    CONFIGURATION_CHANGE = "configuration_change"
    SYSTEM_EVENT = "system_event"


class AuditSeverity(Enum):
    """Severity levels for audit events."""
    
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class AuditEvent:
    """Represents a security audit event."""
    
    event_id: str
    event_type: AuditEventType
    severity: AuditSeverity
    timestamp: datetime
    user_id: Optional[str]
    session_id: Optional[str]
    resource: str
    action: str
    outcome: str  # "success", "failure", "denied"
    details: Dict[str, Any]
    source_ip: Optional[str] = None
    user_agent: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "severity": self.severity.value,
            "timestamp": self.timestamp.isoformat(),
            "user_id": self.user_id,
            "session_id": self.session_id,
            "resource": self.resource,
            "action": self.action,
            "outcome": self.outcome,
            "details": self.details,
            "source_ip": self.source_ip,
            "user_agent": self.user_agent
        }
    
    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


class AuditLogger:
    """Security audit logger for compliance and monitoring."""
    
    def __init__(self, log_file: Optional[str] = None):
        """
        Initialize audit logger.
        
        Args:
            log_file: Optional file path for audit logs
        """
        self.log_file = log_file
        self._event_buffer: List[AuditEvent] = []
        self._buffer_size = 1000
        self._flush_interval_seconds = 60
        self._last_flush = datetime.utcnow()
        
        # Event counters for metrics
        self._event_counts = {event_type: 0 for event_type in AuditEventType}
        self._severity_counts = {severity: 0 for severity in AuditSeverity}
        
    def log_event(
        self,
        event_type: AuditEventType,
        severity: AuditSeverity,
        user_id: Optional[str],
        session_id: Optional[str],
        resource: str,
        action: str,
        outcome: str,
        details: Dict[str, Any],
        source_ip: Optional[str] = None,
        user_agent: Optional[str] = None
    ) -> str:
        """
        Log a security audit event.
        
        Args:
            event_type: Type of audit event
            severity: Severity level
            user_id: User identifier
            session_id: Session identifier
            resource: Resource being accessed
            action: Action being performed
            outcome: Outcome of the action
            details: Additional event details
            source_ip: Source IP address
            user_agent: User agent string
            
        Returns:
            Event ID
        """
        import uuid
        
        event_id = str(uuid.uuid4())
        
        event = AuditEvent(
            event_id=event_id,
            event_type=event_type,
            severity=severity,
            timestamp=datetime.utcnow(),
            user_id=user_id,
            session_id=session_id,
            resource=resource,
            action=action,
            outcome=outcome,
            details=details,
            source_ip=source_ip,
            user_agent=user_agent
        )
        
        # Add to buffer
        self._event_buffer.append(event)
        
        # Update counters
        self._event_counts[event_type] += 1
        self._severity_counts[severity] += 1
        
        # Log immediately for critical events
        if severity == AuditSeverity.CRITICAL:
            self._log_event_immediately(event)
        
        # Log to standard logger
        log_message = f"AUDIT: {event_type.value} - {action} on {resource} by {user_id} ({outcome})"
        if severity == AuditSeverity.CRITICAL:
            logger.critical(log_message)
        elif severity == AuditSeverity.ERROR:
            logger.error(log_message)
        elif severity == AuditSeverity.WARNING:
            logger.warning(log_message)
        else:
            logger.info(log_message)
        
        # Flush buffer if needed
        if (len(self._event_buffer) >= self._buffer_size or 
            (datetime.utcnow() - self._last_flush).total_seconds() >= self._flush_interval_seconds):
            self.flush_events()
        
        return event_id
    
    def _log_event_immediately(self, event: AuditEvent) -> None:
        """Log a critical event immediately."""
        if self.log_file:
            try:
                with open(self.log_file, 'a', encoding='utf-8') as f:
                    f.write(event.to_json() + '\n')
            except Exception as e:
                logger.error(f"Failed to write audit event to file: {e}")
    
    def flush_events(self) -> None:
        """Flush buffered events to persistent storage."""
        if not self._event_buffer:
            return
        
        if self.log_file:
            try:
                with open(self.log_file, 'a', encoding='utf-8') as f:
                    for event in self._event_buffer:
                        f.write(event.to_json() + '\n')
            except Exception as e:
                logger.error(f"Failed to flush audit events: {e}")
        
        # Clear buffer
        self._event_buffer.clear()
        self._last_flush = datetime.utcnow()
        
        logger.debug("Flushed audit events to storage")
    
    def log_authentication(
        self,
        user_id: str,
        outcome: str,
        auth_method: str,
        source_ip: Optional[str] = None,
        user_agent: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log an authentication event."""
        severity = AuditSeverity.INFO if outcome == "success" else AuditSeverity.WARNING
        
        return self.log_event(
            event_type=AuditEventType.AUTHENTICATION,
            severity=severity,
            user_id=user_id,
            session_id=None,
            resource="authentication_system",
            action=f"authenticate_via_{auth_method}",
            outcome=outcome,
            details=details or {"auth_method": auth_method},
            source_ip=source_ip,
            user_agent=user_agent
        )
    
    def log_authorization(
        self,
        user_id: str,
        session_id: str,
        resource: str,
        action: str,
        outcome: str,
        permission_checked: str,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log an authorization event."""
        severity = AuditSeverity.WARNING if outcome == "denied" else AuditSeverity.INFO
        
        return self.log_event(
            event_type=AuditEventType.AUTHORIZATION,
            severity=severity,
            user_id=user_id,
            session_id=session_id,
            resource=resource,
            action=action,
            outcome=outcome,
            details={
                "permission_checked": permission_checked,
                **(details or {})
            }
        )
    
    def log_tool_execution(
        self,
        user_id: str,
        session_id: str,
        tool_name: str,
        tool_parameters: Dict[str, Any],
        outcome: str,
        execution_time_ms: Optional[int] = None,
        error_message: Optional[str] = None
    ) -> str:
        """Log a tool execution event."""
        severity = AuditSeverity.ERROR if outcome == "failure" else AuditSeverity.INFO
        
        # Sanitize parameters (remove sensitive data)
        sanitized_params = self._sanitize_parameters(tool_parameters)
        
        details = {
            "tool_parameters": sanitized_params,
            "execution_time_ms": execution_time_ms
        }
        
        if error_message:
            details["error_message"] = error_message
        
        return self.log_event(
            event_type=AuditEventType.TOOL_EXECUTION,
            severity=severity,
            user_id=user_id,
            session_id=session_id,
            resource=f"tool:{tool_name}",
            action="execute",
            outcome=outcome,
            details=details
        )
    
    def log_permission_change(
        self,
        admin_user_id: str,
        target_user_id: str,
        action: str,  # "grant" or "revoke"
        resource_type: str,
        resource_path: str,
        permission_level: str,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log a permission change event."""
        event_type = AuditEventType.PERMISSION_GRANT if action == "grant" else AuditEventType.PERMISSION_REVOKE
        
        return self.log_event(
            event_type=event_type,
            severity=AuditSeverity.INFO,
            user_id=admin_user_id,
            session_id=None,
            resource=f"{resource_type}:{resource_path}",
            action=f"{action}_permission",
            outcome="success",
            details={
                "target_user_id": target_user_id,
                "permission_level": permission_level,
                **(details or {})
            }
        )
    
    def log_policy_violation(
        self,
        user_id: str,
        session_id: str,
        policy_id: str,
        policy_name: str,
        violation_details: Dict[str, Any],
        action_taken: str
    ) -> str:
        """Log a policy violation event."""
        return self.log_event(
            event_type=AuditEventType.POLICY_VIOLATION,
            severity=AuditSeverity.WARNING,
            user_id=user_id,
            session_id=session_id,
            resource=f"policy:{policy_id}",
            action="violation",
            outcome=action_taken,
            details={
                "policy_name": policy_name,
                "violation_details": violation_details
            }
        )
    
    def log_data_access(
        self,
        user_id: str,
        session_id: str,
        data_source: str,
        access_type: str,  # "read", "write", "delete"
        data_classification: str,  # "public", "internal", "confidential", "secret"
        record_count: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log a data access event."""
        # Higher severity for sensitive data
        severity = AuditSeverity.INFO
        if data_classification in ["confidential", "secret"]:
            severity = AuditSeverity.WARNING
        if access_type in ["write", "delete"] and data_classification in ["confidential", "secret"]:
            severity = AuditSeverity.ERROR
        
        return self.log_event(
            event_type=AuditEventType.DATA_ACCESS,
            severity=severity,
            user_id=user_id,
            session_id=session_id,
            resource=data_source,
            action=access_type,
            outcome="success",
            details={
                "data_classification": data_classification,
                "record_count": record_count,
                **(details or {})
            }
        )
    
    def _sanitize_parameters(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Remove sensitive information from parameters."""
        sanitized = {}
        
        sensitive_keys = {
            "password", "passwd", "pwd", "secret", "token", "key", "api_key",
            "access_token", "refresh_token", "auth_token", "authorization",
            "credential", "credentials", "private_key", "cert", "certificate"
        }
        
        for key, value in parameters.items():
            key_lower = key.lower()
            
            # Check if key contains sensitive information
            if any(sensitive_key in key_lower for sensitive_key in sensitive_keys):
                sanitized[key] = "[REDACTED]"
            elif isinstance(value, str) and len(value) > 100:
                # Truncate very long strings
                sanitized[key] = value[:100] + "...[TRUNCATED]"
            else:
                sanitized[key] = value
        
        return sanitized
    
    def search_events(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        event_type: Optional[AuditEventType] = None,
        user_id: Optional[str] = None,
        resource: Optional[str] = None,
        outcome: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Search audit events with filters.
        
        Note: This is a simplified implementation that searches the buffer.
        In production, this would query a database or log aggregation system.
        """
        results = []
        
        for event in self._event_buffer:
            # Apply filters
            if start_time and event.timestamp < start_time:
                continue
            if end_time and event.timestamp > end_time:
                continue
            if event_type and event.event_type != event_type:
                continue
            if user_id and event.user_id != user_id:
                continue
            if resource and resource not in event.resource:
                continue
            if outcome and event.outcome != outcome:
                continue
            
            results.append(event.to_dict())
            
            if len(results) >= limit:
                break
        
        return results
    
    def get_audit_statistics(
        self,
        days_back: int = 7
    ) -> Dict[str, Any]:
        """Get audit statistics for the specified period."""
        cutoff_time = datetime.utcnow() - timedelta(days=days_back)
        
        # Filter events in time range
        filtered_events = [
            event for event in self._event_buffer
            if event.timestamp >= cutoff_time
        ]
        
        # Calculate statistics
        event_type_counts = {}
        severity_counts = {}
        outcome_counts = {}
        user_activity = {}
        
        for event in filtered_events:
            # Event type counts
            event_type = event.event_type.value
            event_type_counts[event_type] = event_type_counts.get(event_type, 0) + 1
            
            # Severity counts
            severity = event.severity.value
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            
            # Outcome counts
            outcome_counts[event.outcome] = outcome_counts.get(event.outcome, 0) + 1
            
            # User activity
            if event.user_id:
                user_activity[event.user_id] = user_activity.get(event.user_id, 0) + 1
        
        return {
            "period_days": days_back,
            "total_events": len(filtered_events),
            "event_type_distribution": event_type_counts,
            "severity_distribution": severity_counts,
            "outcome_distribution": outcome_counts,
            "most_active_users": sorted(
                user_activity.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10],
            "security_incidents": severity_counts.get("critical", 0) + severity_counts.get("error", 0)
        }
    
    def generate_compliance_report(
        self,
        start_date: datetime,
        end_date: datetime,
        compliance_framework: str = "general"
    ) -> Dict[str, Any]:
        """Generate a compliance report for the specified period."""
        # Filter events in date range
        filtered_events = [
            event for event in self._event_buffer
            if start_date <= event.timestamp <= end_date
        ]
        
        # Analyze compliance metrics
        total_events = len(filtered_events)
        auth_events = len([e for e in filtered_events if e.event_type == AuditEventType.AUTHENTICATION])
        access_events = len([e for e in filtered_events if e.event_type == AuditEventType.DATA_ACCESS])
        violations = len([e for e in filtered_events if e.event_type == AuditEventType.POLICY_VIOLATION])
        
        # Calculate compliance score (simplified)
        compliance_score = max(0, 100 - (violations * 10))  # Deduct 10 points per violation
        
        return {
            "compliance_framework": compliance_framework,
            "report_period": {
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat()
            },
            "summary": {
                "total_audit_events": total_events,
                "authentication_events": auth_events,
                "data_access_events": access_events,
                "policy_violations": violations,
                "compliance_score": compliance_score
            },
            "recommendations": self._get_compliance_recommendations(filtered_events),
            "violation_details": [
                event.to_dict() for event in filtered_events
                if event.event_type == AuditEventType.POLICY_VIOLATION
            ]
        }
    
    def _get_compliance_recommendations(self, events: List[AuditEvent]) -> List[str]:
        """Get compliance recommendations based on audit events."""
        recommendations = []
        
        violations = [e for e in events if e.event_type == AuditEventType.POLICY_VIOLATION]
        if violations:
            recommendations.append(f"Address {len(violations)} policy violations")
        
        failed_auths = [e for e in events if e.event_type == AuditEventType.AUTHENTICATION and e.outcome == "failure"]
        if len(failed_auths) > 10:
            recommendations.append("High number of authentication failures - review security controls")
        
        sensitive_access = [
            e for e in events 
            if e.event_type == AuditEventType.DATA_ACCESS 
            and e.details.get("data_classification") in ["confidential", "secret"]
        ]
        if sensitive_access:
            recommendations.append("Monitor and review sensitive data access patterns")
        
        if not recommendations:
            recommendations.append("No immediate compliance issues identified")
        
        return recommendations