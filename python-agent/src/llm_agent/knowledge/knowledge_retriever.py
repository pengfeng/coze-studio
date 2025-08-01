"""RAG knowledge retrieval for agent context enhancement."""

import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json
import aiohttp

from llm_agent.utils.exceptions import KnowledgeError, ConnectionError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class KnowledgeDocument:
    """Document retrieved from knowledge base."""
    
    content: str
    metadata: Dict[str, Any]
    relevance_score: float
    source: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "metadata": self.metadata,
            "relevance_score": self.relevance_score,
            "source": self.source
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KnowledgeDocument':
        """Create from dictionary."""
        return cls(
            content=data["content"],
            metadata=data.get("metadata", {}),
            relevance_score=data.get("relevance_score", 0.0),
            source=data.get("source", "unknown")
        )
    
    def get_preview(self, max_length: int = 200) -> str:
        """Get content preview."""
        if len(self.content) <= max_length:
            return self.content
        return self.content[:max_length] + "..."


class KnowledgeRetriever:
    """
    RAG knowledge retrieval component for enhanced agent responses.
    
    Provides semantic search across multiple knowledge sources using
    vector similarity and optional reranking.
    """
    
    def __init__(
        self,
        default_max_results: int = 10,
        default_threshold: float = 0.7,
        timeout_seconds: int = 30
    ) -> None:
        """
        Initialize knowledge retriever.
        
        Args:
            default_max_results: Default maximum results per source
            default_threshold: Default similarity threshold
            timeout_seconds: Request timeout for knowledge sources
        """
        self.default_max_results = default_max_results
        self.default_threshold = default_threshold
        self.timeout_seconds = timeout_seconds
        
        logger.debug("Initialized KnowledgeRetriever")
    
    async def retrieve(
        self,
        query: str,
        knowledge_sources: List[Dict[str, Any]],
        max_results: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        rerank: bool = True
    ) -> Tuple[List[KnowledgeDocument], Dict[str, Any]]:
        """
        Retrieve relevant documents from knowledge sources.
        
        Args:
            query: Search query for knowledge retrieval
            knowledge_sources: List of knowledge base configurations
            max_results: Maximum results per source
            similarity_threshold: Minimum similarity score
            rerank: Whether to apply semantic reranking
            
        Returns:
            Tuple of (documents list, retrieval metadata)
            
        Raises:
            KnowledgeError: If retrieval fails
            ValueError: If query is invalid
        """
        try:
            if not query or not query.strip():
                raise ValueError("Query cannot be empty")
            
            if not knowledge_sources:
                logger.warning("No knowledge sources provided")
                return [], {"total_sources": 0, "successful_sources": 0}
            
            max_results = max_results or self.default_max_results
            similarity_threshold = similarity_threshold or self.default_threshold
            
            logger.debug(f"Retrieving knowledge for query: '{query[:50]}...'")
            
            # Retrieve from all sources concurrently
            tasks = []
            for source in knowledge_sources:
                task = self._retrieve_from_source(
                    query, source, max_results, similarity_threshold
                )
                tasks.append(task)
            
            source_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Collect successful results
            all_documents = []
            successful_sources = 0
            
            for i, result in enumerate(source_results):
                if isinstance(result, Exception):
                    logger.warning(f"Source {i} failed: {result}")
                    continue
                
                documents, metadata = result
                all_documents.extend(documents)
                successful_sources += 1
            
            # Sort by relevance score
            all_documents.sort(key=lambda doc: doc.relevance_score, reverse=True)
            
            # Apply reranking if requested
            if rerank and len(all_documents) > 1:
                all_documents = await self._rerank_documents(query, all_documents)
            
            # Limit total results
            final_documents = all_documents[:max_results * 2]  # Allow more from multiple sources
            
            retrieval_metadata = {
                "total_sources": len(knowledge_sources),
                "successful_sources": successful_sources,
                "total_documents": len(final_documents),
                "query": query,
                "reranked": rerank,
                "similarity_threshold": similarity_threshold
            }
            
            logger.debug(f"Retrieved {len(final_documents)} documents from {successful_sources} sources")
            
            return final_documents, retrieval_metadata
            
        except Exception as e:
            error_msg = f"Knowledge retrieval failed: {e}"
            logger.error(error_msg)
            raise KnowledgeError(error_msg, cause=e)
    
    async def _retrieve_from_source(
        self,
        query: str,
        source_config: Dict[str, Any],
        max_results: int,
        similarity_threshold: float
    ) -> Tuple[List[KnowledgeDocument], Dict[str, Any]]:
        """Retrieve documents from a single knowledge source."""
        source_type = source_config.get("type", "unknown")
        source_name = source_config.get("name", "unnamed")
        
        try:
            if source_type == "vector_db":
                return await self._retrieve_from_vector_db(
                    query, source_config, max_results, similarity_threshold
                )
            elif source_type == "elasticsearch":
                return await self._retrieve_from_elasticsearch(
                    query, source_config, max_results, similarity_threshold
                )
            elif source_type == "api":
                return await self._retrieve_from_api(
                    query, source_config, max_results, similarity_threshold
                )
            else:
                logger.warning(f"Unknown source type: {source_type}")
                return [], {"source": source_name, "error": "unknown_type"}
                
        except Exception as e:
            logger.error(f"Failed to retrieve from source {source_name}: {e}")
            raise ConnectionError(f"Source {source_name} unavailable: {e}")
    
    async def _retrieve_from_vector_db(
        self,
        query: str,
        source_config: Dict[str, Any],
        max_results: int,
        similarity_threshold: float
    ) -> Tuple[List[KnowledgeDocument], Dict[str, Any]]:
        """Retrieve from vector database."""
        # This would integrate with actual vector DB like Milvus, Pinecone, etc.
        # For now, return mock results
        logger.debug(f"Retrieving from vector DB: {source_config.get('name')}")
        
        # Mock implementation - replace with actual vector DB integration
        mock_documents = [
            KnowledgeDocument(
                content=f"Vector search result for '{query}' from {source_config.get('name')}",
                metadata={
                    "source_type": "vector_db",
                    "collection": source_config.get("collection", "default"),
                    "indexed_at": "2024-01-01T00:00:00Z"
                },
                relevance_score=0.9,
                source=source_config.get("name", "vector_db")
            )
        ]
        
        # Filter by threshold
        filtered_docs = [
            doc for doc in mock_documents 
            if doc.relevance_score >= similarity_threshold
        ][:max_results]
        
        metadata = {
            "source": source_config.get("name"),
            "type": "vector_db",
            "retrieved_count": len(filtered_docs)
        }
        
        return filtered_docs, metadata
    
    async def _retrieve_from_elasticsearch(
        self,
        query: str,
        source_config: Dict[str, Any],
        max_results: int,
        similarity_threshold: float
    ) -> Tuple[List[KnowledgeDocument], Dict[str, Any]]:
        """Retrieve from Elasticsearch."""
        endpoint = source_config.get("endpoint")
        index = source_config.get("index", "documents")
        
        if not endpoint:
            raise ValueError("Elasticsearch endpoint not configured")
        
        search_body = {
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["content", "title", "description"],
                    "type": "best_fields"
                }
            },
            "size": max_results,
            "min_score": similarity_threshold
        }
        
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(self.timeout_seconds)) as session:
                url = f"{endpoint}/{index}/_search"
                headers = {"Content-Type": "application/json"}
                
                # Add authentication if configured
                auth = source_config.get("auth")
                if auth:
                    headers["Authorization"] = f"Bearer {auth.get('token', '')}"
                
                async with session.post(url, json=search_body, headers=headers) as response:
                    if response.status != 200:
                        raise ConnectionError(f"Elasticsearch returned {response.status}")
                    
                    result = await response.json()
                    
                    documents = []
                    for hit in result.get("hits", {}).get("hits", []):
                        doc = KnowledgeDocument(
                            content=hit["_source"].get("content", ""),
                            metadata={
                                "id": hit["_id"],
                                "index": hit["_index"],
                                "type": hit["_type"],
                                **hit["_source"].get("metadata", {})
                            },
                            relevance_score=hit["_score"] / 10.0,  # Normalize score
                            source=source_config.get("name", "elasticsearch")
                        )
                        documents.append(doc)
                    
                    metadata = {
                        "source": source_config.get("name"),
                        "type": "elasticsearch",
                        "retrieved_count": len(documents),
                        "total_hits": result.get("hits", {}).get("total", {}).get("value", 0)
                    }
                    
                    return documents, metadata
                    
        except Exception as e:
            logger.error(f"Elasticsearch retrieval failed: {e}")
            raise ConnectionError(f"Elasticsearch error: {e}")
    
    async def _retrieve_from_api(
        self,
        query: str,
        source_config: Dict[str, Any],
        max_results: int,
        similarity_threshold: float
    ) -> Tuple[List[KnowledgeDocument], Dict[str, Any]]:
        """Retrieve from REST API."""
        endpoint = source_config.get("endpoint")
        if not endpoint:
            raise ValueError("API endpoint not configured")
        
        params = {
            "query": query,
            "limit": max_results,
            "threshold": similarity_threshold
        }
        
        # Add custom parameters
        custom_params = source_config.get("params", {})
        params.update(custom_params)
        
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(self.timeout_seconds)) as session:
                headers = {"Content-Type": "application/json"}
                
                # Add authentication
                auth = source_config.get("auth")
                if auth:
                    if auth.get("type") == "bearer":
                        headers["Authorization"] = f"Bearer {auth.get('token')}"
                    elif auth.get("type") == "api_key":
                        headers[auth.get("header", "X-API-Key")] = auth.get("key")
                
                async with session.get(endpoint, params=params, headers=headers) as response:
                    if response.status != 200:
                        raise ConnectionError(f"API returned {response.status}")
                    
                    result = await response.json()
                    
                    documents = []
                    for item in result.get("documents", []):
                        doc = KnowledgeDocument(
                            content=item.get("content", ""),
                            metadata=item.get("metadata", {}),
                            relevance_score=item.get("score", 0.0),
                            source=source_config.get("name", "api")
                        )
                        documents.append(doc)
                    
                    metadata = {
                        "source": source_config.get("name"),
                        "type": "api",
                        "retrieved_count": len(documents),
                        "api_response_time": result.get("response_time_ms", 0)
                    }
                    
                    return documents, metadata
                    
        except Exception as e:
            logger.error(f"API retrieval failed: {e}")
            raise ConnectionError(f"API error: {e}")
    
    async def _rerank_documents(
        self,
        query: str,
        documents: List[KnowledgeDocument]
    ) -> List[KnowledgeDocument]:
        """Apply semantic reranking to documents."""
        try:
            # Simple reranking based on query term frequency
            # In production, use proper reranking models
            query_terms = set(query.lower().split())
            
            for doc in documents:
                content_terms = set(doc.content.lower().split())
                term_overlap = len(query_terms.intersection(content_terms))
                total_terms = len(query_terms)
                
                if total_terms > 0:
                    term_score = term_overlap / total_terms
                    # Boost score based on term overlap
                    doc.relevance_score = doc.relevance_score * (1 + term_score * 0.2)
            
            # Re-sort by updated scores
            documents.sort(key=lambda doc: doc.relevance_score, reverse=True)
            
            logger.debug(f"Reranked {len(documents)} documents")
            return documents
            
        except Exception as e:
            logger.warning(f"Reranking failed, using original order: {e}")
            return documents
    
    def pack_knowledge_context(
        self,
        documents: List[KnowledgeDocument],
        max_context_length: int = 2000,
        include_metadata: bool = False
    ) -> str:
        """
        Pack retrieved documents into context string for LLM.
        
        Args:
            documents: List of knowledge documents
            max_context_length: Maximum context length
            include_metadata: Whether to include document metadata
            
        Returns:
            Formatted context string
        """
        if not documents:
            return ""
        
        context_parts = ["## Retrieved Knowledge:\n"]
        current_length = len(context_parts[0])
        
        for i, doc in enumerate(documents):
            # Create document section
            doc_section = f"\n### Document {i+1} (Score: {doc.relevance_score:.2f})\n"
            doc_section += f"Source: {doc.source}\n\n"
            
            if include_metadata and doc.metadata:
                doc_section += f"Metadata: {json.dumps(doc.metadata, indent=2)}\n\n"
            
            doc_section += f"Content:\n{doc.content}\n"
            
            # Check if adding this document would exceed limit
            if current_length + len(doc_section) > max_context_length:
                # Try to fit partial content
                remaining_space = max_context_length - current_length - 100  # Leave buffer
                if remaining_space > 200:  # Only add if we have reasonable space
                    truncated_content = doc.content[:remaining_space] + "... [truncated]"
                    doc_section = f"\n### Document {i+1} (Score: {doc.relevance_score:.2f})\n"
                    doc_section += f"Source: {doc.source}\n\n"
                    doc_section += f"Content:\n{truncated_content}\n"
                    context_parts.append(doc_section)
                break
            
            context_parts.append(doc_section)
            current_length += len(doc_section)
        
        return "".join(context_parts)


async def retrieve_knowledge(
    query: str,
    knowledge_sources: List[Dict[str, Any]],
    max_results: int = 10,
    similarity_threshold: float = 0.7,
    rerank: bool = True
) -> Tuple[List[KnowledgeDocument], Dict[str, Any]]:
    """
    Perform RAG knowledge retrieval for agent context enhancement.
    
    Searches knowledge bases using vector similarity and optional reranking
    to find relevant documents for the user query. Supports multiple
    knowledge sources with weighted retrieval.
    
    Args:
        query: User's search query for knowledge retrieval
        knowledge_sources: List of knowledge base configurations with endpoints
        max_results: Maximum number of documents to retrieve per source
        similarity_threshold: Minimum similarity score for document inclusion
        rerank: Whether to apply semantic reranking to results
        
    Returns:
        Tuple of (retrieved documents list, retrieval metadata dict)
        
    Raises:
        ConnectionError: If knowledge base is unavailable
        ValueError: If query is empty or invalid
    """
    retriever = KnowledgeRetriever()
    return await retriever.retrieve(
        query, knowledge_sources, max_results, similarity_threshold, rerank
    )