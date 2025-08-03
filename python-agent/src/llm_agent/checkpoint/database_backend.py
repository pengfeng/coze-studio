"""Database backend for checkpoint storage."""

import json
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta

from llm_agent.checkpoint.checkpoint_manager import CheckpointStorage, CheckpointMetadata
from llm_agent.utils.exceptions import StorageError, ConnectionError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)

try:
    import sqlite3
    import aiosqlite
    SQLITE_AVAILABLE = True
except ImportError:
    SQLITE_AVAILABLE = False
    aiosqlite = None


class DatabaseBackend(CheckpointStorage):
    """SQLite database storage backend for checkpoints."""
    
    def __init__(self, database_path: str = "./checkpoints.db"):
        """
        Initialize database backend.
        
        Args:
            database_path: Path to SQLite database file
        """
        if not SQLITE_AVAILABLE:
            raise StorageError("SQLite not available. Install with: pip install aiosqlite")
        
        self.database_path = database_path
        self._initialized = False
        
        logger.debug(f"Initialized database backend at {database_path}")
    
    async def _ensure_initialized(self) -> None:
        """Ensure database tables are created."""
        if self._initialized:
            return
        
        try:
            async with aiosqlite.connect(self.database_path) as db:
                # Create checkpoints table
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS checkpoints (
                        checkpoint_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        user_id TEXT,
                        data TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        version TEXT DEFAULT '1.0',
                        description TEXT,
                        tags TEXT,
                        INDEX(session_id),
                        INDEX(user_id),
                        INDEX(created_at)
                    )
                """)
                
                await db.commit()
                
            self._initialized = True
            logger.debug("Database initialized successfully")
            
        except Exception as e:
            raise StorageError(f"Failed to initialize database: {e}", cause=e)
    
    async def save(
        self, 
        checkpoint_id: str, 
        data: Dict[str, Any], 
        metadata: CheckpointMetadata
    ) -> None:
        """Save checkpoint data and metadata to database."""
        await self._ensure_initialized()
        
        try:
            # Serialize data
            data_json = json.dumps(data, ensure_ascii=False)
            tags_json = json.dumps(metadata.tags) if metadata.tags else None
            
            async with aiosqlite.connect(self.database_path) as db:
                await db.execute("""
                    INSERT OR REPLACE INTO checkpoints (
                        checkpoint_id, session_id, user_id, data,
                        created_at, updated_at, size_bytes, version,
                        description, tags
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    checkpoint_id,
                    metadata.session_id,
                    metadata.user_id,
                    data_json,
                    metadata.created_at.isoformat(),
                    metadata.updated_at.isoformat(),
                    metadata.size_bytes,
                    metadata.version,
                    metadata.description,
                    tags_json
                ))
                
                await db.commit()
            
            logger.debug(f"Saved checkpoint {checkpoint_id} to database")
            
        except Exception as e:
            raise StorageError(f"Failed to save checkpoint to database: {e}", cause=e)
    
    async def load(self, checkpoint_id: str) -> Dict[str, Any]:
        """Load checkpoint data from database."""
        await self._ensure_initialized()
        
        try:
            async with aiosqlite.connect(self.database_path) as db:
                async with db.execute(
                    "SELECT data FROM checkpoints WHERE checkpoint_id = ?",
                    (checkpoint_id,)
                ) as cursor:
                    row = await cursor.fetchone()
                    
                if row is None:
                    raise StorageError(f"Checkpoint {checkpoint_id} not found")
                
                data = json.loads(row[0])
                logger.debug(f"Loaded checkpoint {checkpoint_id} from database")
                return data
                
        except StorageError:
            raise
        except Exception as e:
            raise StorageError(f"Failed to load checkpoint from database: {e}", cause=e)
    
    async def delete(self, checkpoint_id: str) -> None:
        """Delete checkpoint from database."""
        await self._ensure_initialized()
        
        try:
            async with aiosqlite.connect(self.database_path) as db:
                await db.execute(
                    "DELETE FROM checkpoints WHERE checkpoint_id = ?",
                    (checkpoint_id,)
                )
                await db.commit()
            
            logger.debug(f"Deleted checkpoint {checkpoint_id} from database")
            
        except Exception as e:
            raise StorageError(f"Failed to delete checkpoint from database: {e}", cause=e)
    
    async def exists(self, checkpoint_id: str) -> bool:
        """Check if checkpoint exists in database."""
        await self._ensure_initialized()
        
        try:
            async with aiosqlite.connect(self.database_path) as db:
                async with db.execute(
                    "SELECT 1 FROM checkpoints WHERE checkpoint_id = ?",
                    (checkpoint_id,)
                ) as cursor:
                    row = await cursor.fetchone()
                    return row is not None
                    
        except Exception as e:
            logger.warning(f"Error checking checkpoint existence in database: {e}")
            return False
    
    async def list_checkpoints(
        self, 
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100
    ) -> List[CheckpointMetadata]:
        """List available checkpoints from database."""
        await self._ensure_initialized()
        
        try:
            # Build query with filters
            query = """
                SELECT checkpoint_id, session_id, user_id, created_at, updated_at,
                       size_bytes, version, description, tags
                FROM checkpoints
            """
            params = []
            
            conditions = []
            if session_id:
                conditions.append("session_id = ?")
                params.append(session_id)
            
            if user_id:
                conditions.append("user_id = ?")
                params.append(user_id)
            
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            
            query += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)
            
            checkpoints = []
            
            async with aiosqlite.connect(self.database_path) as db:
                async with db.execute(query, params) as cursor:
                    async for row in cursor:
                        try:
                            tags = json.loads(row[8]) if row[8] else None
                            
                            metadata = CheckpointMetadata(
                                checkpoint_id=row[0],
                                session_id=row[1],
                                user_id=row[2],
                                created_at=datetime.fromisoformat(row[3]),
                                updated_at=datetime.fromisoformat(row[4]),
                                size_bytes=row[5],
                                version=row[6],
                                description=row[7],
                                tags=tags
                            )
                            
                            checkpoints.append(metadata)
                            
                        except Exception as e:
                            logger.warning(f"Error parsing checkpoint metadata: {e}")
                            continue
            
            return checkpoints
            
        except Exception as e:
            raise StorageError(f"Failed to list checkpoints from database: {e}", cause=e)
    
    async def get_metadata(self, checkpoint_id: str) -> CheckpointMetadata:
        """Get checkpoint metadata from database."""
        await self._ensure_initialized()
        
        try:
            async with aiosqlite.connect(self.database_path) as db:
                async with db.execute("""
                    SELECT checkpoint_id, session_id, user_id, created_at, updated_at,
                           size_bytes, version, description, tags
                    FROM checkpoints WHERE checkpoint_id = ?
                """, (checkpoint_id,)) as cursor:
                    row = await cursor.fetchone()
                    
                if row is None:
                    raise StorageError(f"Checkpoint metadata {checkpoint_id} not found")
                
                tags = json.loads(row[8]) if row[8] else None
                
                metadata = CheckpointMetadata(
                    checkpoint_id=row[0],
                    session_id=row[1],
                    user_id=row[2],
                    created_at=datetime.fromisoformat(row[3]),
                    updated_at=datetime.fromisoformat(row[4]),
                    size_bytes=row[5],
                    version=row[6],
                    description=row[7],
                    tags=tags
                )
                
                return metadata
                
        except StorageError:
            raise
        except Exception as e:
            raise StorageError(f"Failed to get checkpoint metadata from database: {e}", cause=e)
    
    async def get_storage_stats(self) -> Dict[str, Any]:
        """Get database storage statistics."""
        try:
            await self._ensure_initialized()
            
            async with aiosqlite.connect(self.database_path) as db:
                # Get checkpoint count
                async with db.execute("SELECT COUNT(*) FROM checkpoints") as cursor:
                    count_row = await cursor.fetchone()
                    checkpoint_count = count_row[0] if count_row else 0
                
                # Get total size
                async with db.execute("SELECT SUM(size_bytes) FROM checkpoints") as cursor:
                    size_row = await cursor.fetchone()
                    total_size = size_row[0] if size_row and size_row[0] else 0
                
                # Get database file size
                import os
                db_file_size = os.path.getsize(self.database_path) if os.path.exists(self.database_path) else 0
                
                return {
                    "backend": "database",
                    "database_path": self.database_path,
                    "checkpoint_count": checkpoint_count,
                    "total_data_size_bytes": total_size,
                    "database_file_size_bytes": db_file_size
                }
                
        except Exception as e:
            logger.error(f"Error getting database storage stats: {e}")
            return {
                "backend": "database",
                "database_path": self.database_path,
                "error": str(e)
            }
    
    async def cleanup_old_checkpoints(self, max_age_days: int = 30) -> int:
        """Clean up old checkpoints from database."""
        await self._ensure_initialized()
        
        try:
            cutoff_date = datetime.utcnow() - timedelta(days=max_age_days)
            
            async with aiosqlite.connect(self.database_path) as db:
                # Get count of checkpoints to delete
                async with db.execute(
                    "SELECT COUNT(*) FROM checkpoints WHERE created_at < ?",
                    (cutoff_date.isoformat(),)
                ) as cursor:
                    count_row = await cursor.fetchone()
                    delete_count = count_row[0] if count_row else 0
                
                # Delete old checkpoints
                await db.execute(
                    "DELETE FROM checkpoints WHERE created_at < ?",
                    (cutoff_date.isoformat(),)
                )
                await db.commit()
                
                # Vacuum database to reclaim space
                await db.execute("VACUUM")
                
            logger.info(f"Cleaned up {delete_count} old checkpoints from database")
            return delete_count
            
        except Exception as e:
            logger.error(f"Error during database cleanup: {e}")
            return 0