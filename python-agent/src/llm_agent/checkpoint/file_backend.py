"""File system backend for checkpoint storage."""

import os
import json
import glob
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime

from llm_agent.checkpoint.checkpoint_manager import CheckpointStorage, CheckpointMetadata
from llm_agent.utils.exceptions import StorageError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class FileBackend(CheckpointStorage):
    """File system storage backend for checkpoints."""
    
    def __init__(self, base_dir: str = "./checkpoints"):
        """
        Initialize file backend.
        
        Args:
            base_dir: Base directory for checkpoint storage
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Separate directories for data and metadata
        self.data_dir = self.base_dir / "data"
        self.metadata_dir = self.base_dir / "metadata"
        
        self.data_dir.mkdir(exist_ok=True)
        self.metadata_dir.mkdir(exist_ok=True)
        
        logger.debug(f"Initialized file backend at {self.base_dir}")
    
    def _get_data_path(self, checkpoint_id: str) -> Path:
        """Get file path for checkpoint data."""
        return self.data_dir / f"{checkpoint_id}.json"
    
    def _get_metadata_path(self, checkpoint_id: str) -> Path:
        """Get file path for checkpoint metadata."""
        return self.metadata_dir / f"{checkpoint_id}.meta.json"
    
    async def save(
        self, 
        checkpoint_id: str, 
        data: Dict[str, Any], 
        metadata: CheckpointMetadata
    ) -> None:
        """Save checkpoint data and metadata."""
        try:
            # Save data
            data_path = self._get_data_path(checkpoint_id)
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            # Save metadata
            metadata_path = self._get_metadata_path(checkpoint_id)
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata.to_dict(), f, indent=2, ensure_ascii=False)
            
            logger.debug(f"Saved checkpoint {checkpoint_id} to {data_path}")
            
        except Exception as e:
            raise StorageError(f"Failed to save checkpoint to file: {e}", cause=e)
    
    async def load(self, checkpoint_id: str) -> Dict[str, Any]:
        """Load checkpoint data."""
        try:
            data_path = self._get_data_path(checkpoint_id)
            
            if not data_path.exists():
                raise StorageError(f"Checkpoint {checkpoint_id} not found")
            
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            logger.debug(f"Loaded checkpoint {checkpoint_id} from {data_path}")
            return data
            
        except StorageError:
            raise
        except Exception as e:
            raise StorageError(f"Failed to load checkpoint from file: {e}", cause=e)
    
    async def delete(self, checkpoint_id: str) -> None:
        """Delete checkpoint files."""
        try:
            data_path = self._get_data_path(checkpoint_id)
            metadata_path = self._get_metadata_path(checkpoint_id)
            
            # Remove data file
            if data_path.exists():
                data_path.unlink()
            
            # Remove metadata file
            if metadata_path.exists():
                metadata_path.unlink()
            
            logger.debug(f"Deleted checkpoint {checkpoint_id}")
            
        except Exception as e:
            raise StorageError(f"Failed to delete checkpoint: {e}", cause=e)
    
    async def exists(self, checkpoint_id: str) -> bool:
        """Check if checkpoint exists."""
        data_path = self._get_data_path(checkpoint_id)
        metadata_path = self._get_metadata_path(checkpoint_id)
        return data_path.exists() and metadata_path.exists()
    
    async def list_checkpoints(
        self, 
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100
    ) -> List[CheckpointMetadata]:
        """List available checkpoints."""
        try:
            checkpoints = []
            
            # Find all metadata files
            metadata_files = list(self.metadata_dir.glob("*.meta.json"))
            
            for metadata_path in metadata_files:
                try:
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        metadata_dict = json.load(f)
                    
                    metadata = CheckpointMetadata.from_dict(metadata_dict)
                    
                    # Apply filters
                    if session_id and metadata.session_id != session_id:
                        continue
                    
                    if user_id and metadata.user_id != user_id:
                        continue
                    
                    checkpoints.append(metadata)
                    
                except Exception as e:
                    logger.warning(f"Error reading metadata file {metadata_path}: {e}")
                    continue
            
            # Sort by creation time (newest first) and apply limit
            checkpoints.sort(key=lambda c: c.created_at, reverse=True)
            return checkpoints[:limit]
            
        except Exception as e:
            raise StorageError(f"Failed to list checkpoints: {e}", cause=e)
    
    async def get_metadata(self, checkpoint_id: str) -> CheckpointMetadata:
        """Get checkpoint metadata."""
        try:
            metadata_path = self._get_metadata_path(checkpoint_id)
            
            if not metadata_path.exists():
                raise StorageError(f"Checkpoint metadata {checkpoint_id} not found")
            
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata_dict = json.load(f)
            
            return CheckpointMetadata.from_dict(metadata_dict)
            
        except StorageError:
            raise
        except Exception as e:
            raise StorageError(f"Failed to get checkpoint metadata: {e}", cause=e)
    
    def cleanup_directory(self) -> None:
        """Clean up checkpoint directory (utility method)."""
        try:
            # Remove empty directories
            for dir_path in [self.data_dir, self.metadata_dir]:
                if dir_path.exists() and not any(dir_path.iterdir()):
                    dir_path.rmdir()
            
            if self.base_dir.exists() and not any(self.base_dir.iterdir()):
                self.base_dir.rmdir()
                
        except Exception as e:
            logger.warning(f"Error during directory cleanup: {e}")
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        try:
            data_files = list(self.data_dir.glob("*.json"))
            metadata_files = list(self.metadata_dir.glob("*.meta.json"))
            
            total_size = sum(f.stat().st_size for f in data_files + metadata_files)
            
            return {
                "backend": "file",
                "base_directory": str(self.base_dir),
                "checkpoint_count": len(data_files),
                "total_size_bytes": total_size,
                "data_files": len(data_files),
                "metadata_files": len(metadata_files)
            }
            
        except Exception as e:
            logger.error(f"Error getting storage stats: {e}")
            return {
                "backend": "file",
                "base_directory": str(self.base_dir),
                "error": str(e)
            }