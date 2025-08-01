"""Vector database integration for knowledge retrieval."""

import asyncio
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
import numpy as np
import json
import aiohttp

from llm_agent.knowledge.document_processor import DocumentChunk
from llm_agent.utils.exceptions import VectorStoreError, ConnectionError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class VectorSearchResult:
    """Result from vector similarity search."""
    
    document_id: str
    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    similarity_score: float
    vector: Optional[List[float]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "content": self.content,
            "metadata": self.metadata,
            "similarity_score": self.similarity_score,
            "vector": self.vector
        }


class VectorStore:
    """
    Vector database abstraction for knowledge storage and retrieval.
    
    Provides unified interface for different vector database backends
    including Milvus, Pinecone, Weaviate, and in-memory stores.
    """
    
    def __init__(
        self,
        store_type: str = "memory",
        connection_config: Optional[Dict[str, Any]] = None,
        embedding_dimension: int = 1536,
        similarity_metric: str = "cosine"
    ) -> None:
        """
        Initialize vector store.
        
        Args:
            store_type: Type of vector store (memory, milvus, pinecone, weaviate)
            connection_config: Configuration for external vector databases
            embedding_dimension: Dimension of embedding vectors
            similarity_metric: Similarity metric (cosine, euclidean, dot_product)
        """
        self.store_type = store_type
        self.connection_config = connection_config or {}
        self.embedding_dimension = embedding_dimension
        self.similarity_metric = similarity_metric
        
        # In-memory storage for simple implementations
        self._memory_vectors: Dict[str, List[float]] = {}
        self._memory_metadata: Dict[str, Dict[str, Any]] = {}
        
        # Connection objects for external stores
        self._client = None
        self._collection_name = self.connection_config.get("collection_name", "knowledge_base")
        
        logger.debug(f"Initialized VectorStore (type={store_type}, dim={embedding_dimension})")
    
    async def initialize(self) -> None:
        """Initialize connection to vector database."""
        try:
            if self.store_type == "memory":
                # No initialization needed for memory store
                pass
            elif self.store_type == "milvus":
                await self._initialize_milvus()
            elif self.store_type == "pinecone":
                await self._initialize_pinecone()
            elif self.store_type == "weaviate":
                await self._initialize_weaviate()
            else:
                raise ValueError(f"Unsupported vector store type: {self.store_type}")
            
            logger.info(f"Vector store initialized: {self.store_type}")
            
        except Exception as e:
            error_msg = f"Vector store initialization failed: {e}"
            logger.error(error_msg)
            raise VectorStoreError(error_msg, cause=e)
    
    async def add_vectors(
        self,
        vectors: List[List[float]],
        metadata_list: List[Dict[str, Any]],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add vectors with metadata to the store.
        
        Args:
            vectors: List of embedding vectors
            metadata_list: List of metadata dictionaries for each vector
            ids: Optional list of IDs, will be generated if not provided
            
        Returns:
            List of vector IDs
            
        Raises:
            VectorStoreError: If adding vectors fails
        """
        try:
            if len(vectors) != len(metadata_list):
                raise ValueError("Vectors and metadata lists must have same length")
            
            # Generate IDs if not provided
            if ids is None:
                ids = [f"vec_{i}_{hash(str(vec))}" for i, vec in enumerate(vectors)]
            
            if self.store_type == "memory":
                return await self._add_vectors_memory(vectors, metadata_list, ids)
            elif self.store_type == "milvus":
                return await self._add_vectors_milvus(vectors, metadata_list, ids)
            elif self.store_type == "pinecone":
                return await self._add_vectors_pinecone(vectors, metadata_list, ids)
            elif self.store_type == "weaviate":
                return await self._add_vectors_weaviate(vectors, metadata_list, ids)
            else:
                raise VectorStoreError(f"Unsupported store type: {self.store_type}")
                
        except Exception as e:
            error_msg = f"Failed to add vectors: {e}"
            logger.error(error_msg)
            raise VectorStoreError(error_msg, cause=e)
    
    async def search_vectors(
        self,
        query_vector: List[float],
        top_k: int = 10,
        similarity_threshold: float = 0.0,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[VectorSearchResult]:
        """
        Search for similar vectors.
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of top results to return
            similarity_threshold: Minimum similarity score
            metadata_filter: Optional metadata filtering conditions
            
        Returns:
            List of search results ordered by similarity
            
        Raises:
            VectorStoreError: If search fails
        """
        try:
            if len(query_vector) != self.embedding_dimension:
                raise ValueError(f"Query vector dimension mismatch: expected {self.embedding_dimension}, got {len(query_vector)}")
            
            if self.store_type == "memory":
                return await self._search_vectors_memory(query_vector, top_k, similarity_threshold, metadata_filter)
            elif self.store_type == "milvus":
                return await self._search_vectors_milvus(query_vector, top_k, similarity_threshold, metadata_filter)
            elif self.store_type == "pinecone":
                return await self._search_vectors_pinecone(query_vector, top_k, similarity_threshold, metadata_filter)
            elif self.store_type == "weaviate":
                return await self._search_vectors_weaviate(query_vector, top_k, similarity_threshold, metadata_filter)
            else:
                raise VectorStoreError(f"Unsupported store type: {self.store_type}")
                
        except Exception as e:
            error_msg = f"Vector search failed: {e}"
            logger.error(error_msg)
            raise VectorStoreError(error_msg, cause=e)
    
    async def delete_vectors(self, ids: List[str]) -> int:
        """
        Delete vectors by IDs.
        
        Args:
            ids: List of vector IDs to delete
            
        Returns:
            Number of vectors successfully deleted
            
        Raises:
            VectorStoreError: If deletion fails
        """
        try:
            if self.store_type == "memory":
                return await self._delete_vectors_memory(ids)
            elif self.store_type == "milvus":
                return await self._delete_vectors_milvus(ids)
            elif self.store_type == "pinecone":
                return await self._delete_vectors_pinecone(ids)
            elif self.store_type == "weaviate":
                return await self._delete_vectors_weaviate(ids)
            else:
                raise VectorStoreError(f"Unsupported store type: {self.store_type}")
                
        except Exception as e:
            error_msg = f"Vector deletion failed: {e}"
            logger.error(error_msg)
            raise VectorStoreError(error_msg, cause=e)
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        try:
            if self.store_type == "memory":
                return {
                    "total_vectors": len(self._memory_vectors),
                    "store_type": self.store_type,
                    "embedding_dimension": self.embedding_dimension,
                    "similarity_metric": self.similarity_metric
                }
            else:
                # For external stores, implement specific stats queries
                return {
                    "store_type": self.store_type,
                    "embedding_dimension": self.embedding_dimension,
                    "similarity_metric": self.similarity_metric
                }
                
        except Exception as e:
            logger.error(f"Failed to get vector store stats: {e}")
            return {"error": str(e)}
    
    # Memory store implementations
    async def _add_vectors_memory(
        self,
        vectors: List[List[float]],
        metadata_list: List[Dict[str, Any]],
        ids: List[str]
    ) -> List[str]:
        """Add vectors to in-memory store."""
        for vector, metadata, vector_id in zip(vectors, metadata_list, ids):
            self._memory_vectors[vector_id] = vector
            self._memory_metadata[vector_id] = metadata
        
        logger.debug(f"Added {len(vectors)} vectors to memory store")
        return ids
    
    async def _search_vectors_memory(
        self,
        query_vector: List[float],
        top_k: int,
        similarity_threshold: float,
        metadata_filter: Optional[Dict[str, Any]]
    ) -> List[VectorSearchResult]:
        """Search vectors in memory store."""
        if not self._memory_vectors:
            return []
        
        results = []
        query_np = np.array(query_vector)
        
        for vector_id, vector in self._memory_vectors.items():
            metadata = self._memory_metadata.get(vector_id, {})
            
            # Apply metadata filter
            if metadata_filter:
                if not self._matches_filter(metadata, metadata_filter):
                    continue
            
            # Calculate similarity
            vector_np = np.array(vector)
            similarity = self._calculate_similarity(query_np, vector_np)
            
            if similarity >= similarity_threshold:
                result = VectorSearchResult(
                    document_id=metadata.get("document_id", "unknown"),
                    chunk_id=vector_id,
                    content=metadata.get("content", ""),
                    metadata=metadata,
                    similarity_score=similarity,
                    vector=vector
                )
                results.append(result)
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results[:top_k]
    
    async def _delete_vectors_memory(self, ids: List[str]) -> int:
        """Delete vectors from memory store."""
        deleted_count = 0
        for vector_id in ids:
            if vector_id in self._memory_vectors:
                del self._memory_vectors[vector_id]
                self._memory_metadata.pop(vector_id, None)
                deleted_count += 1
        
        logger.debug(f"Deleted {deleted_count} vectors from memory store")
        return deleted_count
    
    # Milvus implementations (placeholder)
    async def _initialize_milvus(self) -> None:
        """Initialize Milvus connection."""
        # Placeholder for Milvus initialization
        # In production, use pymilvus client
        logger.info("Milvus connection initialized (placeholder)")
    
    async def _add_vectors_milvus(
        self,
        vectors: List[List[float]],
        metadata_list: List[Dict[str, Any]],
        ids: List[str]
    ) -> List[str]:
        """Add vectors to Milvus."""
        # Placeholder implementation
        logger.debug(f"Added {len(vectors)} vectors to Milvus (placeholder)")
        return ids
    
    async def _search_vectors_milvus(
        self,
        query_vector: List[float],
        top_k: int,
        similarity_threshold: float,
        metadata_filter: Optional[Dict[str, Any]]
    ) -> List[VectorSearchResult]:
        """Search vectors in Milvus."""
        # Placeholder implementation
        return []
    
    async def _delete_vectors_milvus(self, ids: List[str]) -> int:
        """Delete vectors from Milvus."""
        # Placeholder implementation
        return len(ids)
    
    # Pinecone implementations (placeholder)
    async def _initialize_pinecone(self) -> None:
        """Initialize Pinecone connection."""
        logger.info("Pinecone connection initialized (placeholder)")
    
    async def _add_vectors_pinecone(
        self,
        vectors: List[List[float]],
        metadata_list: List[Dict[str, Any]],
        ids: List[str]
    ) -> List[str]:
        """Add vectors to Pinecone."""
        logger.debug(f"Added {len(vectors)} vectors to Pinecone (placeholder)")
        return ids
    
    async def _search_vectors_pinecone(
        self,
        query_vector: List[float],
        top_k: int,
        similarity_threshold: float,
        metadata_filter: Optional[Dict[str, Any]]
    ) -> List[VectorSearchResult]:
        """Search vectors in Pinecone."""
        return []
    
    async def _delete_vectors_pinecone(self, ids: List[str]) -> int:
        """Delete vectors from Pinecone."""
        return len(ids)
    
    # Weaviate implementations (placeholder)
    async def _initialize_weaviate(self) -> None:
        """Initialize Weaviate connection."""
        logger.info("Weaviate connection initialized (placeholder)")
    
    async def _add_vectors_weaviate(
        self,
        vectors: List[List[float]],
        metadata_list: List[Dict[str, Any]],
        ids: List[str]
    ) -> List[str]:
        """Add vectors to Weaviate."""
        logger.debug(f"Added {len(vectors)} vectors to Weaviate (placeholder)")
        return ids
    
    async def _search_vectors_weaviate(
        self,
        query_vector: List[float],
        top_k: int,
        similarity_threshold: float,
        metadata_filter: Optional[Dict[str, Any]]
    ) -> List[VectorSearchResult]:
        """Search vectors in Weaviate."""
        return []
    
    async def _delete_vectors_weaviate(self, ids: List[str]) -> int:
        """Delete vectors from Weaviate."""
        return len(ids)
    
    # Utility methods
    def _calculate_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate vector similarity based on configured metric."""
        try:
            if self.similarity_metric == "cosine":
                # Cosine similarity
                dot_product = np.dot(vec1, vec2)
                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)
                if norm1 == 0 or norm2 == 0:
                    return 0.0
                return dot_product / (norm1 * norm2)
            
            elif self.similarity_metric == "euclidean":
                # Convert euclidean distance to similarity (1 / (1 + distance))
                distance = np.linalg.norm(vec1 - vec2)
                return 1.0 / (1.0 + distance)
            
            elif self.similarity_metric == "dot_product":
                # Dot product similarity
                return np.dot(vec1, vec2)
            
            else:
                # Default to cosine
                dot_product = np.dot(vec1, vec2)
                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)
                if norm1 == 0 or norm2 == 0:
                    return 0.0
                return dot_product / (norm1 * norm2)
                
        except Exception as e:
            logger.warning(f"Similarity calculation failed: {e}")
            return 0.0
    
    def _matches_filter(self, metadata: Dict[str, Any], filter_conditions: Dict[str, Any]) -> bool:
        """Check if metadata matches filter conditions."""
        try:
            for key, expected_value in filter_conditions.items():
                if key not in metadata:
                    return False
                
                actual_value = metadata[key]
                
                # Handle different filter types
                if isinstance(expected_value, dict):
                    # Range or operator filters
                    if "$gte" in expected_value and actual_value < expected_value["$gte"]:
                        return False
                    if "$lte" in expected_value and actual_value > expected_value["$lte"]:
                        return False
                    if "$in" in expected_value and actual_value not in expected_value["$in"]:
                        return False
                else:
                    # Exact match
                    if actual_value != expected_value:
                        return False
            
            return True
            
        except Exception as e:
            logger.warning(f"Filter matching failed: {e}")
            return False
    
    async def add_document_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> List[str]:
        """
        Add document chunks with their embeddings to the vector store.
        
        Args:
            chunks: List of document chunks
            embeddings: Corresponding embedding vectors
            
        Returns:
            List of vector IDs
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings lists must have same length")
        
        # Prepare metadata for each chunk
        metadata_list = []
        ids = []
        
        for chunk in chunks:
            metadata = chunk.metadata.copy()
            metadata.update({
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content
            })
            metadata_list.append(metadata)
            ids.append(chunk.chunk_id)
        
        return await self.add_vectors(embeddings, metadata_list, ids)
    
    async def search_chunks(
        self,
        query_embedding: List[float],
        top_k: int = 10,
        similarity_threshold: float = 0.0,
        document_filter: Optional[str] = None
    ) -> List[DocumentChunk]:
        """
        Search for document chunks similar to query embedding.
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score
            document_filter: Optional document ID filter
            
        Returns:
            List of matching document chunks
        """
        # Prepare metadata filter
        metadata_filter = None
        if document_filter:
            metadata_filter = {"document_id": document_filter}
        
        # Search vectors
        search_results = await self.search_vectors(
            query_embedding, top_k, similarity_threshold, metadata_filter
        )
        
        # Convert to DocumentChunk objects
        chunks = []
        for result in search_results:
            chunk = DocumentChunk(
                content=result.content,
                metadata=result.metadata,
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                chunk_index=result.metadata.get("chunk_index", 0)
            )
            chunks.append(chunk)
        
        return chunks