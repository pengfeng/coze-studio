"""Redis backend for checkpoint storage."""

import json
import asyncio
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta

from llm_agent.checkpoint.checkpoint_manager import CheckpointStorage, CheckpointMetadata
from llm_agent.utils.exceptions import StorageError, ConnectionError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)

try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None


class RedisBackend(CheckpointStorage):
    """Redis storage backend for checkpoints."""
    
    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        key_prefix: str = "checkpoint:",
        metadata_prefix: str = "meta:",
        default_ttl: Optional[int] = None
    ):
        """
        Initialize Redis backend.
        
        Args:
            redis_url: Redis connection URL
            key_prefix: Prefix for checkpoint data keys
            metadata_prefix: Prefix for metadata keys
            default_ttl: Default TTL for keys in seconds (None for no expiry)
        """
        if not REDIS_AVAILABLE:
            raise StorageError("Redis not available. Install with: pip install redis")
        
        self.redis_url = redis_url
        self.key_prefix = key_prefix
        self.metadata_prefix = metadata_prefix
        self.default_ttl = default_ttl
        
        self._client: Optional[redis.Redis] = None
        self._lock = asyncio.Lock()
        
        logger.debug(f"Initialized Redis backend with URL {redis_url}")
    
    async def _get_client(self) -> redis.Redis:
        """Get Redis client, creating connection if needed."""
        if self._client is None:
            async with self._lock:
                if self._client is None:
                    try:
                        self._client = redis.from_url(self.redis_url, decode_responses=True)
                        # Test connection
                        await self._client.ping()
                        logger.debug("Connected to Redis")
                    except Exception as e:
                        raise ConnectionError(f"Failed to connect to Redis: {e}", cause=e)
        
        return self._client
    
    def _get_data_key(self, checkpoint_id: str) -> str:
        """Get Redis key for checkpoint data."""
        return f"{self.key_prefix}{checkpoint_id}"
    
    def _get_metadata_key(self, checkpoint_id: str) -> str:
        """Get Redis key for checkpoint metadata."""
        return f"{self.key_prefix}{self.metadata_prefix}{checkpoint_id}"
    
    async def save(
        self, 
        checkpoint_id: str, 
        data: Dict[str, Any], 
        metadata: CheckpointMetadata
    ) -> None:
        """Save checkpoint data and metadata to Redis."""
        try:
            client = await self._get_client()
            
            # Serialize data
            data_json = json.dumps(data, ensure_ascii=False)
            metadata_json = json.dumps(metadata.to_dict(), ensure_ascii=False)
            
            # Save with pipeline for atomicity
            async with client.pipeline() as pipe:
                data_key = self._get_data_key(checkpoint_id)
                metadata_key = self._get_metadata_key(checkpoint_id)
                
                pipe.set(data_key, data_json)
                pipe.set(metadata_key, metadata_json)
                
                # Set TTL if specified
                if self.default_ttl:
                    pipe.expire(data_key, self.default_ttl)
                    pipe.expire(metadata_key, self.default_ttl)
                
                await pipe.execute()
            
            logger.debug(f"Saved checkpoint {checkpoint_id} to Redis")
            
        except Exception as e:
            raise StorageError(f"Failed to save checkpoint to Redis: {e}", cause=e)
    
    async def load(self, checkpoint_id: str) -> Dict[str, Any]:
        """Load checkpoint data from Redis."""
        try:
            client = await self._get_client()
            data_key = self._get_data_key(checkpoint_id)
            
            data_json = await client.get(data_key)
            if data_json is None:
                raise StorageError(f"Checkpoint {checkpoint_id} not found")
            
            data = json.loads(data_json)
            logger.debug(f"Loaded checkpoint {checkpoint_id} from Redis")
            return data
            
        except StorageError:
            raise
        except Exception as e:
            raise StorageError(f"Failed to load checkpoint from Redis: {e}", cause=e)
    
    async def delete(self, checkpoint_id: str) -> None:
        """Delete checkpoint from Redis."""
        try:
            client = await self._get_client()
            
            data_key = self._get_data_key(checkpoint_id)
            metadata_key = self._get_metadata_key(checkpoint_id)
            
            # Delete both keys
            deleted = await client.delete(data_key, metadata_key)
            logger.debug(f"Deleted checkpoint {checkpoint_id} from Redis (keys removed: {deleted})")
            
        except Exception as e:
            raise StorageError(f"Failed to delete checkpoint from Redis: {e}", cause=e)
    
    async def exists(self, checkpoint_id: str) -> bool:
        """Check if checkpoint exists in Redis."""
        try:
            client = await self._get_client()
            data_key = self._get_data_key(checkpoint_id)
            
            exists_result = await client.exists(data_key)
            return bool(exists_result)
            
        except Exception as e:
            logger.warning(f"Error checking checkpoint existence in Redis: {e}")
            return False
    
    async def list_checkpoints(
        self, 
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100
    ) -> List[CheckpointMetadata]:
        """List available checkpoints from Redis."""
        try:
            client = await self._get_client()
            
            # Find all metadata keys
            metadata_pattern = f"{self.key_prefix}{self.metadata_prefix}*"
            metadata_keys = await client.keys(metadata_pattern)
            
            checkpoints = []
            
            # Get metadata for each checkpoint
            if metadata_keys:
                metadata_values = await client.mget(metadata_keys)
                
                for metadata_json in metadata_values:
                    if metadata_json is None:
                        continue
                    
                    try:
                        metadata_dict = json.loads(metadata_json)
                        metadata = CheckpointMetadata.from_dict(metadata_dict)
                        
                        # Apply filters
                        if session_id and metadata.session_id != session_id:
                            continue
                        
                        if user_id and metadata.user_id != user_id:
                            continue
                        
                        checkpoints.append(metadata)
                        
                    except Exception as e:
                        logger.warning(f"Error parsing checkpoint metadata: {e}")
                        continue
            
            # Sort by creation time (newest first) and apply limit
            checkpoints.sort(key=lambda c: c.created_at, reverse=True)
            return checkpoints[:limit]
            
        except Exception as e:
            raise StorageError(f"Failed to list checkpoints from Redis: {e}", cause=e)
    
    async def get_metadata(self, checkpoint_id: str) -> CheckpointMetadata:
        """Get checkpoint metadata from Redis."""
        try:
            client = await self._get_client()
            metadata_key = self._get_metadata_key(checkpoint_id)
            
            metadata_json = await client.get(metadata_key)
            if metadata_json is None:
                raise StorageError(f"Checkpoint metadata {checkpoint_id} not found")
            
            metadata_dict = json.loads(metadata_json)
            return CheckpointMetadata.from_dict(metadata_dict)
            
        except StorageError:
            raise
        except Exception as e:
            raise StorageError(f"Failed to get checkpoint metadata from Redis: {e}", cause=e)
    
    async def set_ttl(self, checkpoint_id: str, ttl_seconds: int) -> None:
        """Set TTL for a checkpoint."""
        try:
            client = await self._get_client()
            
            data_key = self._get_data_key(checkpoint_id)
            metadata_key = self._get_metadata_key(checkpoint_id)
            
            await client.expire(data_key, ttl_seconds)
            await client.expire(metadata_key, ttl_seconds)
            
            logger.debug(f"Set TTL {ttl_seconds}s for checkpoint {checkpoint_id}")
            
        except Exception as e:
            raise StorageError(f"Failed to set TTL for checkpoint: {e}", cause=e)
    
    async def get_storage_stats(self) -> Dict[str, Any]:
        """Get Redis storage statistics."""
        try:
            client = await self._get_client()
            
            # Get Redis info
            info = await client.info()
            
            # Count our keys
            data_pattern = f"{self.key_prefix}*"
            data_keys = await client.keys(data_pattern)
            
            metadata_pattern = f"{self.key_prefix}{self.metadata_prefix}*"
            metadata_keys = await client.keys(metadata_pattern)
            
            # Calculate checkpoint count (data keys minus metadata keys)
            checkpoint_count = len(data_keys) - len(metadata_keys)
            
            return {
                "backend": "redis",
                "redis_url": self.redis_url,
                "checkpoint_count": checkpoint_count,
                "data_keys": len(data_keys),
                "metadata_keys": len(metadata_keys),
                "redis_memory_used": info.get("used_memory_human", "unknown"),
                "redis_connected_clients": info.get("connected_clients", 0),
                "redis_uptime_seconds": info.get("uptime_in_seconds", 0)
            }
            
        except Exception as e:
            logger.error(f"Error getting Redis storage stats: {e}")
            return {
                "backend": "redis",
                "redis_url": self.redis_url,
                "error": str(e)
            }
    
    async def close(self) -> None:
        """Close Redis connection."""
        if self._client:
            await self._client.close()
            self._client = None
            logger.debug("Closed Redis connection")
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()