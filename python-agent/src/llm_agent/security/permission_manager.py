"""Permission management for user and agent authorization."""

from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta

from llm_agent.utils.exceptions import SecurityError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class PermissionLevel(Enum):
    """Permission levels for different operations."""
    
    NONE = "none"
    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    ADMIN = "admin"


class ResourceType(Enum):
    """Types of resources that can be accessed."""
    
    FILE_SYSTEM = "file_system"
    NETWORK = "network"
    DATABASE = "database"
    SYSTEM = "system"
    API = "api"
    TOOL = "tool"
    USER_DATA = "user_data"


@dataclass
class Permission:
    """Represents a permission grant."""
    
    resource_type: ResourceType
    resource_path: str
    permission_level: PermissionLevel
    granted_by: str
    granted_at: datetime
    expires_at: Optional[datetime] = None
    conditions: Dict[str, Any] = field(default_factory=dict)
    
    def is_expired(self) -> bool:
        """Check if permission has expired."""
        if self.expires_at is None:
            return False
        return datetime.utcnow() > self.expires_at
    
    def matches_resource(self, resource_type: ResourceType, resource_path: str) -> bool:
        """Check if permission matches a resource."""
        if self.resource_type != resource_type:
            return False
        
        # Support wildcard matching
        if self.resource_path == "*":
            return True
        
        # Support prefix matching
        if self.resource_path.endswith("*"):
            prefix = self.resource_path[:-1]
            return resource_path.startswith(prefix)
        
        # Exact match
        return self.resource_path == resource_path
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "resource_type": self.resource_type.value,
            "resource_path": self.resource_path,
            "permission_level": self.permission_level.value,
            "granted_by": self.granted_by,
            "granted_at": self.granted_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "conditions": self.conditions
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Permission":
        """Create from dictionary."""
        return cls(
            resource_type=ResourceType(data["resource_type"]),
            resource_path=data["resource_path"],
            permission_level=PermissionLevel(data["permission_level"]),
            granted_by=data["granted_by"],
            granted_at=datetime.fromisoformat(data["granted_at"]),
            expires_at=datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None,
            conditions=data.get("conditions", {})
        )


@dataclass
class UserRole:
    """Represents a user role with associated permissions."""
    
    role_name: str
    description: str
    permissions: List[Permission] = field(default_factory=list)
    inherits_from: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "role_name": self.role_name,
            "description": self.description,
            "permissions": [p.to_dict() for p in self.permissions],
            "inherits_from": self.inherits_from
        }


class PermissionManager:
    """Manages user permissions and authorization."""
    
    def __init__(self):
        """Initialize permission manager."""
        self.user_permissions: Dict[str, List[Permission]] = {}
        self.user_roles: Dict[str, List[str]] = {}
        self.roles: Dict[str, UserRole] = {}
        self._load_default_roles()
        
    def _load_default_roles(self) -> None:
        """Load default user roles."""
        # Guest role - minimal permissions
        guest_role = UserRole(
            role_name="guest",
            description="Guest user with minimal permissions",
            permissions=[
                Permission(
                    resource_type=ResourceType.API,
                    resource_path="public/*",
                    permission_level=PermissionLevel.READ,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                )
            ]
        )
        
        # Standard user role
        user_role = UserRole(
            role_name="user",
            description="Standard user with basic permissions",
            permissions=[
                Permission(
                    resource_type=ResourceType.FILE_SYSTEM,
                    resource_path="/tmp/*",
                    permission_level=PermissionLevel.WRITE,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                ),
                Permission(
                    resource_type=ResourceType.NETWORK,
                    resource_path="https://*",
                    permission_level=PermissionLevel.READ,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                ),
                Permission(
                    resource_type=ResourceType.API,
                    resource_path="*",
                    permission_level=PermissionLevel.READ,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                )
            ],
            inherits_from=["guest"]
        )
        
        # Power user role
        power_user_role = UserRole(
            role_name="power_user",
            description="Power user with extended permissions",
            permissions=[
                Permission(
                    resource_type=ResourceType.FILE_SYSTEM,
                    resource_path="/home/*",
                    permission_level=PermissionLevel.WRITE,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                ),
                Permission(
                    resource_type=ResourceType.DATABASE,
                    resource_path="user_db/*",
                    permission_level=PermissionLevel.WRITE,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                ),
                Permission(
                    resource_type=ResourceType.TOOL,
                    resource_path="*",
                    permission_level=PermissionLevel.EXECUTE,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                )
            ],
            inherits_from=["user"]
        )
        
        # Administrator role
        admin_role = UserRole(
            role_name="admin",
            description="Administrator with full permissions",
            permissions=[
                Permission(
                    resource_type=ResourceType.FILE_SYSTEM,
                    resource_path="*",
                    permission_level=PermissionLevel.ADMIN,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                ),
                Permission(
                    resource_type=ResourceType.NETWORK,
                    resource_path="*",
                    permission_level=PermissionLevel.ADMIN,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                ),
                Permission(
                    resource_type=ResourceType.DATABASE,
                    resource_path="*",
                    permission_level=PermissionLevel.ADMIN,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                ),
                Permission(
                    resource_type=ResourceType.SYSTEM,
                    resource_path="*",
                    permission_level=PermissionLevel.ADMIN,
                    granted_by="system",
                    granted_at=datetime.utcnow()
                )
            ],
            inherits_from=["power_user"]
        )
        
        self.roles = {
            "guest": guest_role,
            "user": user_role,
            "power_user": power_user_role,
            "admin": admin_role
        }
    
    def assign_role(self, user_id: str, role_name: str) -> None:
        """Assign a role to a user."""
        if role_name not in self.roles:
            raise SecurityError(f"Role {role_name} does not exist")
        
        if user_id not in self.user_roles:
            self.user_roles[user_id] = []
        
        if role_name not in self.user_roles[user_id]:
            self.user_roles[user_id].append(role_name)
            logger.info(f"Assigned role {role_name} to user {user_id}")
    
    def remove_role(self, user_id: str, role_name: str) -> None:
        """Remove a role from a user."""
        if user_id in self.user_roles and role_name in self.user_roles[user_id]:
            self.user_roles[user_id].remove(role_name)
            logger.info(f"Removed role {role_name} from user {user_id}")
    
    def grant_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_path: str,
        permission_level: PermissionLevel,
        granted_by: str,
        duration_hours: Optional[int] = None,
        conditions: Optional[Dict[str, Any]] = None
    ) -> None:
        """Grant a specific permission to a user."""
        expires_at = None
        if duration_hours:
            expires_at = datetime.utcnow() + timedelta(hours=duration_hours)
        
        permission = Permission(
            resource_type=resource_type,
            resource_path=resource_path,
            permission_level=permission_level,
            granted_by=granted_by,
            granted_at=datetime.utcnow(),
            expires_at=expires_at,
            conditions=conditions or {}
        )
        
        if user_id not in self.user_permissions:
            self.user_permissions[user_id] = []
        
        self.user_permissions[user_id].append(permission)
        logger.info(f"Granted {permission_level.value} permission on {resource_type.value}:{resource_path} to user {user_id}")
    
    def revoke_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_path: str
    ) -> bool:
        """Revoke a specific permission from a user."""
        if user_id not in self.user_permissions:
            return False
        
        for i, permission in enumerate(self.user_permissions[user_id]):
            if permission.matches_resource(resource_type, resource_path):
                del self.user_permissions[user_id][i]
                logger.info(f"Revoked permission on {resource_type.value}:{resource_path} from user {user_id}")
                return True
        
        return False
    
    def check_permission(
        self,
        user_id: str,
        resource_type: ResourceType,
        resource_path: str,
        required_level: PermissionLevel,
        context: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Check if a user has the required permission.
        
        Args:
            user_id: User identifier
            resource_type: Type of resource being accessed
            resource_path: Path or identifier of the resource
            required_level: Minimum permission level required
            context: Additional context for permission evaluation
            
        Returns:
            True if user has the required permission
        """
        try:
            # Get all permissions for the user
            all_permissions = self._get_all_user_permissions(user_id)
            
            # Check each permission
            for permission in all_permissions:
                if permission.is_expired():
                    continue
                
                if not permission.matches_resource(resource_type, resource_path):
                    continue
                
                # Check permission level hierarchy
                if self._permission_level_sufficient(permission.permission_level, required_level):
                    # Check conditions if any
                    if self._check_permission_conditions(permission, context or {}):
                        return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error checking permission for user {user_id}: {e}")
            return False
    
    def _get_all_user_permissions(self, user_id: str) -> List[Permission]:
        """Get all permissions for a user including role-based permissions."""
        permissions = []
        
        # Add direct permissions
        if user_id in self.user_permissions:
            permissions.extend(self.user_permissions[user_id])
        
        # Add role-based permissions
        user_roles = self.user_roles.get(user_id, [])
        for role_name in user_roles:
            role_permissions = self._get_role_permissions(role_name)
            permissions.extend(role_permissions)
        
        return permissions
    
    def _get_role_permissions(self, role_name: str) -> List[Permission]:
        """Get all permissions for a role including inherited permissions."""
        if role_name not in self.roles:
            return []
        
        role = self.roles[role_name]
        permissions = role.permissions.copy()
        
        # Add inherited permissions
        for inherited_role in role.inherits_from:
            inherited_permissions = self._get_role_permissions(inherited_role)
            permissions.extend(inherited_permissions)
        
        return permissions
    
    def _permission_level_sufficient(
        self,
        granted_level: PermissionLevel,
        required_level: PermissionLevel
    ) -> bool:
        """Check if granted permission level is sufficient for required level."""
        level_hierarchy = {
            PermissionLevel.NONE: 0,
            PermissionLevel.READ: 1,
            PermissionLevel.WRITE: 2,
            PermissionLevel.EXECUTE: 3,
            PermissionLevel.ADMIN: 4
        }
        
        return level_hierarchy[granted_level] >= level_hierarchy[required_level]
    
    def _check_permission_conditions(
        self,
        permission: Permission,
        context: Dict[str, Any]
    ) -> bool:
        """Check if permission conditions are met."""
        conditions = permission.conditions
        
        if not conditions:
            return True
        
        # Check time-based conditions
        if "time_range" in conditions:
            time_range = conditions["time_range"]
            current_hour = datetime.utcnow().hour
            if not (time_range.get("start", 0) <= current_hour <= time_range.get("end", 23)):
                return False
        
        # Check IP-based conditions
        if "allowed_ips" in conditions:
            user_ip = context.get("user_ip")
            if user_ip and user_ip not in conditions["allowed_ips"]:
                return False
        
        # Check session-based conditions
        if "max_session_duration" in conditions:
            session_start = context.get("session_start")
            if session_start:
                duration = datetime.utcnow() - session_start
                max_duration = timedelta(hours=conditions["max_session_duration"])
                if duration > max_duration:
                    return False
        
        # Check usage limits
        if "daily_usage_limit" in conditions:
            daily_usage = context.get("daily_usage_count", 0)
            if daily_usage >= conditions["daily_usage_limit"]:
                return False
        
        return True
    
    def get_user_permissions(self, user_id: str) -> Dict[str, Any]:
        """Get comprehensive permission information for a user."""
        all_permissions = self._get_all_user_permissions(user_id)
        active_permissions = [p for p in all_permissions if not p.is_expired()]
        
        # Group by resource type
        permissions_by_type = {}
        for permission in active_permissions:
            resource_type = permission.resource_type.value
            if resource_type not in permissions_by_type:
                permissions_by_type[resource_type] = []
            permissions_by_type[resource_type].append(permission.to_dict())
        
        return {
            "user_id": user_id,
            "roles": self.user_roles.get(user_id, []),
            "total_permissions": len(active_permissions),
            "permissions_by_type": permissions_by_type,
            "expired_permissions": len([p for p in all_permissions if p.is_expired()])
        }
    
    def cleanup_expired_permissions(self) -> int:
        """Remove expired permissions and return count of removed permissions."""
        removed_count = 0
        
        for user_id in self.user_permissions:
            original_count = len(self.user_permissions[user_id])
            self.user_permissions[user_id] = [
                p for p in self.user_permissions[user_id] if not p.is_expired()
            ]
            removed_count += original_count - len(self.user_permissions[user_id])
        
        if removed_count > 0:
            logger.info(f"Cleaned up {removed_count} expired permissions")
        
        return removed_count
    
    def create_role(self, role: UserRole) -> None:
        """Create a new user role."""
        self.roles[role.role_name] = role
        logger.info(f"Created role: {role.role_name}")
    
    def delete_role(self, role_name: str) -> bool:
        """Delete a user role."""
        if role_name in self.roles:
            # Remove role from all users
            for user_id in self.user_roles:
                if role_name in self.user_roles[user_id]:
                    self.user_roles[user_id].remove(role_name)
            
            del self.roles[role_name]
            logger.info(f"Deleted role: {role_name}")
            return True
        
        return False
    
    def get_role_hierarchy(self) -> Dict[str, Any]:
        """Get the role inheritance hierarchy."""
        hierarchy = {}
        
        for role_name, role in self.roles.items():
            hierarchy[role_name] = {
                "description": role.description,
                "inherits_from": role.inherits_from,
                "permission_count": len(role.permissions),
                "users_with_role": [
                    user_id for user_id, roles in self.user_roles.items()
                    if role_name in roles
                ]
            }
        
        return hierarchy
    
    def audit_user_access(
        self,
        user_id: str,
        days_back: int = 30
    ) -> Dict[str, Any]:
        """Generate audit report for user access patterns."""
        # This would typically integrate with audit logging
        # For now, return current permission state
        
        return {
            "user_id": user_id,
            "audit_period_days": days_back,
            "current_permissions": self.get_user_permissions(user_id),
            "roles_history": self.user_roles.get(user_id, []),
            "recent_permission_grants": [
                p.to_dict() for p in self.user_permissions.get(user_id, [])
                if (datetime.utcnow() - p.granted_at).days <= days_back
            ]
        }