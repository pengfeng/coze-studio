"""Checkpoint management for resumable agent execution."""

import json
import asyncio
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, Optional, Union, List
from dataclasses import dataclass, asdict

from llm_agent.core.agent_state import AgentState
from llm_agent.utils.exceptions import CheckpointError, StorageError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CheckpointMetadata:
    """Metadata for a checkpoint."""
    
    checkpoint_id: str
    session_id: str
    user_id: Optional[str]
    created_at: datetime
    updated_at: datetime
    size_bytes: int
    version: str = "1.0"
    description: Optional[str] = None
    tags: Optional[Dict[str, str]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = asdict(self)
        result["created_at"] = self.created_at.isoformat()
        result["updated_at"] = self.updated_at.isoformat()
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CheckpointMetadata":
        """Create from dictionary."""
        data = data.copy()
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["updated_at"] = datetime.fromisoformat(data["updated_at"])
        return cls(**data)


class CheckpointStorage(ABC):
    """Abstract base class for checkpoint storage backends."""
    
    @abstractmethod
    async def save(
        self, 
        checkpoint_id: str, 
        data: Dict[str, Any], 
        metadata: CheckpointMetadata
    ) -> None:
        """Save checkpoint data."""
        pass
    
    @abstractmethod
    async def load(self, checkpoint_id: str) -> Dict[str, Any]:
        """Load checkpoint data."""
        pass
    
    @abstractmethod
    async def delete(self, checkpoint_id: str) -> None:
        """Delete checkpoint."""
        pass
    
    @abstractmethod
    async def exists(self, checkpoint_id: str) -> bool:
        """Check if checkpoint exists."""
        pass
    
    @abstractmethod
    async def list_checkpoints(
        self, 
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100
    ) -> List[CheckpointMetadata]:
        """List available checkpoints."""
        pass
    
    @abstractmethod
    async def get_metadata(self, checkpoint_id: str) -> CheckpointMetadata:
        """Get checkpoint metadata."""
        pass


class CheckpointManager:
    """
    Manages resumable execution state persistence for complex workflows.
    
    Provides checkpoint save/restore functionality for long-running agent
    executions. Supports multiple storage backends and incremental updates.
    """
    
    def __init__(self, storage_backend: CheckpointStorage):
        """
        Initialize checkpoint manager.
        
        Args:
            storage_backend: Storage backend for checkpoint persistence
        """
        self.storage = storage_backend
        self._lock = asyncio.Lock()
        
    async def save_checkpoint(
        self,
        checkpoint_id: str,
        agent_state: AgentState,
        description: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None
    ) -> CheckpointMetadata:
        """
        Save agent state as a checkpoint.
        
        Args:
            checkpoint_id: Unique identifier for the checkpoint
            agent_state: Current agent state to save
            description: Optional description of the checkpoint
            tags: Optional tags for categorization
            
        Returns:
            CheckpointMetadata with save information
            
        Raises:
            CheckpointError: If checkpoint save fails
        """
        async with self._lock:
            try:
                # Serialize agent state
                state_data = agent_state.to_dict()
                
                # Calculate size
                serialized = json.dumps(state_data)
                size_bytes = len(serialized.encode('utf-8'))
                
                # Create metadata
                now = datetime.utcnow()
                metadata = CheckpointMetadata(
                    checkpoint_id=checkpoint_id,
                    session_id=agent_state.session_id,
                    user_id=agent_state.user_id,
                    created_at=now,
                    updated_at=now,
                    size_bytes=size_bytes,
                    description=description,
                    tags=tags or {}
                )
                
                # Save to storage
                await self.storage.save(checkpoint_id, state_data, metadata)
                
                logger.info(f"Saved checkpoint {checkpoint_id} ({size_bytes} bytes)")
                return metadata
                
            except Exception as e:
                raise CheckpointError(f"Failed to save checkpoint {checkpoint_id}: {e}", cause=e)
    
    async def load_checkpoint(self, checkpoint_id: str) -> AgentState:
        """
        Load agent state from a checkpoint.
        
        Args:
            checkpoint_id: Checkpoint identifier to load
            
        Returns:
            Restored AgentState instance
            
        Raises:
            CheckpointError: If checkpoint load fails
        """
        try:
            # Check if checkpoint exists
            if not await self.storage.exists(checkpoint_id):
                raise CheckpointError(f"Checkpoint {checkpoint_id} not found")
            
            # Load checkpoint data
            state_data = await self.storage.load(checkpoint_id)
            
            # Restore agent state
            agent_state = AgentState.from_dict(state_data)
            
            logger.info(f"Loaded checkpoint {checkpoint_id}")
            return agent_state
            
        except CheckpointError:
            raise
        except Exception as e:
            raise CheckpointError(f"Failed to load checkpoint {checkpoint_id}: {e}", cause=e)
    
    async def delete_checkpoint(self, checkpoint_id: str) -> None:
        """
        Delete a checkpoint.
        
        Args:
            checkpoint_id: Checkpoint identifier to delete
            
        Raises:
            CheckpointError: If checkpoint deletion fails
        """
        async with self._lock:
            try:
                await self.storage.delete(checkpoint_id)
                logger.info(f"Deleted checkpoint {checkpoint_id}")
                
            except Exception as e:
                raise CheckpointError(f"Failed to delete checkpoint {checkpoint_id}: {e}", cause=e)
    
    async def checkpoint_exists(self, checkpoint_id: str) -> bool:
        """
        Check if a checkpoint exists.
        
        Args:
            checkpoint_id: Checkpoint identifier to check
            
        Returns:
            True if checkpoint exists, False otherwise
        """
        try:
            return await self.storage.exists(checkpoint_id)
        except Exception as e:
            logger.warning(f"Error checking checkpoint existence: {e}")
            return False
    
    async def list_checkpoints(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100
    ) -> List[CheckpointMetadata]:
        """
        List available checkpoints.
        
        Args:
            session_id: Optional filter by session ID
            user_id: Optional filter by user ID
            limit: Maximum number of checkpoints to return
            
        Returns:
            List of checkpoint metadata
        """
        try:
            return await self.storage.list_checkpoints(
                session_id=session_id,
                user_id=user_id,
                limit=limit
            )
        except Exception as e:
            logger.error(f"Error listing checkpoints: {e}")
            return []
    
    async def get_checkpoint_metadata(self, checkpoint_id: str) -> CheckpointMetadata:
        """
        Get metadata for a checkpoint.
        
        Args:
            checkpoint_id: Checkpoint identifier
            
        Returns:
            Checkpoint metadata
            
        Raises:
            CheckpointError: If checkpoint not found or error occurs
        """
        try:
            return await self.storage.get_metadata(checkpoint_id)
        except Exception as e:
            raise CheckpointError(f"Failed to get metadata for checkpoint {checkpoint_id}: {e}", cause=e)
    
    async def cleanup_old_checkpoints(
        self,
        session_id: Optional[str] = None,
        keep_count: int = 10,
        max_age_days: int = 30
    ) -> int:
        """
        Clean up old checkpoints to manage storage.
        
        Args:
            session_id: Optional filter by session ID
            keep_count: Number of recent checkpoints to keep
            max_age_days: Maximum age in days for checkpoints
            
        Returns:
            Number of checkpoints deleted
        """
        try:
            checkpoints = await self.list_checkpoints(session_id=session_id, limit=1000)
            
            # Sort by creation time (newest first)
            checkpoints.sort(key=lambda c: c.created_at, reverse=True)
            
            deleted_count = 0
            now = datetime.utcnow()
            
            for i, checkpoint in enumerate(checkpoints):
                # Keep recent checkpoints
                if i < keep_count:
                    continue
                
                # Delete old checkpoints
                age_days = (now - checkpoint.created_at).days
                if age_days > max_age_days:
                    await self.delete_checkpoint(checkpoint.checkpoint_id)
                    deleted_count += 1
            
            logger.info(f"Cleaned up {deleted_count} old checkpoints")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error during checkpoint cleanup: {e}")
            return 0


async def handle_checkpointing(
    agent_state: AgentState,
    checkpoint_id: str,
    operation: str = "save",
    storage_backend: Optional[str] = None
) -> Dict[str, Any]:
    """
    Manage resumable execution state persistence for complex workflows.
    
    Provides checkpoint save/restore functionality for long-running agent
    executions. Supports multiple storage backends and incremental updates.
    
    Args:
        agent_state: Current agent execution state to checkpoint
        checkpoint_id: Unique identifier for the checkpoint
        operation: Either "save", "load", or "delete" checkpoint operation
        storage_backend: Storage backend type ("redis", "file", "database")
        
    Returns:
        Dictionary containing checkpoint metadata and operation status
        
    Raises:
        CheckpointError: If checkpoint operation fails
        StorageError: If storage backend is unavailable
    """
    try:
        # Import backends dynamically to avoid circular imports
        from llm_agent.checkpoint.file_backend import FileBackend
        
        # Default to file backend for now
        # In production, this would be configurable
        storage = FileBackend()
        manager = CheckpointManager(storage)
        
        if operation == "save":
            metadata = await manager.save_checkpoint(checkpoint_id, agent_state)
            return {
                "operation": "save",
                "checkpoint_id": checkpoint_id,
                "status": "success",
                "metadata": metadata.to_dict()
            }
            
        elif operation == "load":
            restored_state = await manager.load_checkpoint(checkpoint_id)
            return {
                "operation": "load",
                "checkpoint_id": checkpoint_id,
                "status": "success",
                "agent_state": restored_state.to_dict()
            }
            
        elif operation == "delete":
            await manager.delete_checkpoint(checkpoint_id)
            return {
                "operation": "delete",
                "checkpoint_id": checkpoint_id,
                "status": "success"
            }
            
        else:
            raise CheckpointError(f"Invalid operation: {operation}")
            
    except Exception as e:
        logger.error(f"Checkpoint operation failed: {e}")
        return {
            "operation": operation,
            "checkpoint_id": checkpoint_id,
            "status": "error",
            "error": str(e)
        }