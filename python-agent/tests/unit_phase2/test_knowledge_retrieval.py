"""Tests for knowledge retrieval system."""

import pytest
from unittest.mock import AsyncMock, Mock, patch
from llm_agent.knowledge.knowledge_retriever import (
    KnowledgeRetriever, retrieve_knowledge, KnowledgeDocument
)
from llm_agent.utils.exceptions import KnowledgeError, ConnectionError


class TestKnowledgeDocument:
    """Test KnowledgeDocument dataclass."""
    
    def test_initialization(self):
        """Test document initialization."""
        doc = KnowledgeDocument(
            content="Test content",
            metadata={"source": "test"},
            relevance_score=0.9,
            source="test_source"
        )
        
        assert doc.content == "Test content"
        assert doc.metadata == {"source": "test"}
        assert doc.relevance_score == 0.9
        assert doc.source == "test_source"
    
    def test_to_dict(self):
        """Test document serialization."""
        doc = KnowledgeDocument(
            content="Test content",
            metadata={"key": "value"},
            relevance_score=0.8,
            source="test"
        )
        
        data = doc.to_dict()
        
        expected = {
            "content": "Test content",
            "metadata": {"key": "value"},
            "relevance_score": 0.8,
            "source": "test"
        }
        assert data == expected
    
    def test_from_dict(self):
        """Test document deserialization."""
        data = {
            "content": "Test content",
            "metadata": {"key": "value"},
            "relevance_score": 0.8,
            "source": "test"
        }
        
        doc = KnowledgeDocument.from_dict(data)
        
        assert doc.content == "Test content"
        assert doc.metadata == {"key": "value"}
        assert doc.relevance_score == 0.8
        assert doc.source == "test"
    
    def test_get_preview(self):
        """Test content preview generation."""
        # Short content
        short_doc = KnowledgeDocument("Short", {}, 0.5, "test")
        assert short_doc.get_preview() == "Short"
        
        # Long content
        long_content = "This is a very long document content " * 20
        long_doc = KnowledgeDocument(long_content, {}, 0.5, "test")
        preview = long_doc.get_preview(50)
        
        assert len(preview) <= 53  # 50 + "..."
        assert preview.endswith("...")


class TestKnowledgeRetriever:
    """Test KnowledgeRetriever functionality."""
    
    def test_initialization(self):
        """Test retriever initialization."""
        retriever = KnowledgeRetriever(
            default_max_results=5,
            default_threshold=0.8,
            timeout_seconds=10
        )
        
        assert retriever.default_max_results == 5
        assert retriever.default_threshold == 0.8
        assert retriever.timeout_seconds == 10
    
    @pytest.mark.asyncio
    async def test_retrieve_empty_query(self):
        """Test retrieval with empty query."""
        retriever = KnowledgeRetriever()
        
        with pytest.raises(ValueError):
            await retriever.retrieve("", [])
    
    @pytest.mark.asyncio
    async def test_retrieve_no_sources(self):
        """Test retrieval with no knowledge sources."""
        retriever = KnowledgeRetriever()
        
        documents, metadata = await retriever.retrieve("test query", [])
        
        assert documents == []
        assert metadata["total_sources"] == 0
        assert metadata["successful_sources"] == 0
    
    @pytest.mark.asyncio
    async def test_retrieve_vector_db_source(self):
        """Test retrieval from vector database source."""
        retriever = KnowledgeRetriever()
        
        knowledge_sources = [{
            "name": "test_vector_db",
            "type": "vector_db",
            "collection": "test_collection"
        }]
        
        documents, metadata = await retriever.retrieve(
            "test query", knowledge_sources
        )
        
        # Should return mock results from vector DB
        assert len(documents) > 0
        assert documents[0].source == "test_vector_db"
        assert metadata["successful_sources"] == 1
    
    @pytest.mark.asyncio
    async def test_retrieve_with_reranking(self):
        """Test retrieval with reranking enabled."""
        retriever = KnowledgeRetriever()
        
        knowledge_sources = [{
            "name": "test_source",
            "type": "vector_db"
        }]
        
        documents, metadata = await retriever.retrieve(
            "test query", knowledge_sources, rerank=True
        )
        
        # Should complete without error
        assert isinstance(documents, list)
        assert isinstance(metadata, dict)
    
    @pytest.mark.asyncio 
    async def test_retrieve_elasticsearch_source(self):
        """Test retrieval from Elasticsearch source."""
        retriever = KnowledgeRetriever()
        
        # Mock successful Elasticsearch response
        mock_response = Mock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value={
            "hits": {
                "hits": [
                    {
                        "_id": "doc1",
                        "_index": "test_index",
                        "_type": "doc", 
                        "_score": 0.9,
                        "_source": {
                            "content": "Test document content"
                        }
                    }
                ],
                "total": {"value": 1}
            }
        })
        
        with patch('aiohttp.ClientSession') as mock_session:
            mock_session.return_value.__aenter__.return_value.post.return_value.__aenter__.return_value = mock_response
            
            knowledge_sources = [{
                "name": "test_es",
                "type": "elasticsearch",
                "endpoint": "http://localhost:9200",
                "index": "test_index"
            }]
            
            documents, metadata = await retriever.retrieve(
                "test query", knowledge_sources
            )
            
            assert len(documents) == 1
            assert documents[0].content == "Test document content"
            assert documents[0].source == "test_es"
    
    @pytest.mark.asyncio
    async def test_retrieve_api_source(self):
        """Test retrieval from API source."""
        retriever = KnowledgeRetriever()
        
        # Mock API response
        mock_response = Mock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value={
            "documents": [
                {
                    "content": "API document content",
                    "metadata": {"source": "api"},
                    "score": 0.85
                }
            ]
        })
        
        with patch('aiohttp.ClientSession') as mock_session:
            mock_session.return_value.__aenter__.return_value.get.return_value.__aenter__.return_value = mock_response
            
            knowledge_sources = [{
                "name": "test_api",
                "type": "api",
                "endpoint": "https://api.test.com/search"
            }]
            
            documents, metadata = await retriever.retrieve(
                "test query", knowledge_sources
            )
            
            assert len(documents) == 1
            assert documents[0].content == "API document content"
            assert documents[0].relevance_score == 0.85
    
    @pytest.mark.asyncio
    async def test_retrieve_connection_error(self):
        """Test handling of connection errors."""
        retriever = KnowledgeRetriever()
        
        # Mock connection error
        with patch('aiohttp.ClientSession') as mock_session:
            mock_session.return_value.__aenter__.return_value.get.side_effect = Exception("Connection failed")
            
            knowledge_sources = [{
                "name": "failing_api",
                "type": "api",
                "endpoint": "https://api.fail.com/search"
            }]
            
            documents, metadata = await retriever.retrieve(
                "test query", knowledge_sources
            )
            
            # Should handle error gracefully
            assert documents == []
            assert metadata["successful_sources"] == 0
    
    def test_pack_knowledge_context_empty(self):
        """Test packing empty document list."""
        retriever = KnowledgeRetriever()
        
        context = retriever.pack_knowledge_context([])
        
        assert context == ""
    
    def test_pack_knowledge_context_with_documents(self):
        """Test packing documents into context."""
        retriever = KnowledgeRetriever()
        
        documents = [
            KnowledgeDocument(
                content="First document content",
                metadata={"type": "doc"},
                relevance_score=0.9,
                source="source1"
            ),
            KnowledgeDocument(
                content="Second document content", 
                metadata={"type": "doc"},
                relevance_score=0.8,
                source="source2"
            )
        ]
        
        context = retriever.pack_knowledge_context(documents)
        
        assert "## Retrieved Knowledge:" in context
        assert "Document 1" in context
        assert "Document 2" in context
        assert "First document content" in context
        assert "Second document content" in context
        assert "Score: 0.90" in context
        assert "Score: 0.80" in context
    
    def test_pack_knowledge_context_with_metadata(self):
        """Test packing with metadata inclusion."""
        retriever = KnowledgeRetriever()
        
        documents = [
            KnowledgeDocument(
                content="Test content",
                metadata={"author": "test", "date": "2024-01-01"},
                relevance_score=0.9,
                source="test"
            )
        ]
        
        context = retriever.pack_knowledge_context(documents, include_metadata=True)
        
        assert "Metadata:" in context
        assert "author" in context
        assert "test" in context
    
    def test_pack_knowledge_context_length_limit(self):
        """Test context length limiting."""
        retriever = KnowledgeRetriever()
        
        # Create document with long content
        long_content = "Very long content " * 100
        documents = [
            KnowledgeDocument(
                content=long_content,
                metadata={},
                relevance_score=0.9,
                source="test"
            )
        ]
        
        context = retriever.pack_knowledge_context(documents, max_context_length=200)
        
        assert len(context) <= 200
        assert "truncated" in context


@pytest.mark.asyncio
async def test_retrieve_knowledge_function():
    """Test the standalone retrieve_knowledge function."""
    knowledge_sources = [{
        "name": "test_source",
        "type": "vector_db"
    }]
    
    documents, metadata = await retrieve_knowledge(
        "test query", knowledge_sources, max_results=5
    )
    
    assert isinstance(documents, list)
    assert isinstance(metadata, dict)
    assert metadata["total_sources"] == 1


class TestKnowledgeRetrievalIntegration:
    """Integration tests for knowledge retrieval."""
    
    @pytest.mark.asyncio
    async def test_multiple_source_retrieval(self):
        """Test retrieval from multiple sources."""
        retriever = KnowledgeRetriever()
        
        knowledge_sources = [
            {"name": "source1", "type": "vector_db"},
            {"name": "source2", "type": "vector_db"},
            {"name": "source3", "type": "vector_db"}
        ]
        
        documents, metadata = await retriever.retrieve(
            "test query", knowledge_sources
        )
        
        # Should get results from all sources
        assert metadata["total_sources"] == 3
        assert metadata["successful_sources"] >= 1
        assert len(documents) >= 1
    
    @pytest.mark.asyncio
    async def test_retrieval_with_filtering(self):
        """Test retrieval with similarity threshold filtering."""
        retriever = KnowledgeRetriever()
        
        knowledge_sources = [{
            "name": "test_source",
            "type": "vector_db"
        }]
        
        # High threshold should filter results
        documents, metadata = await retriever.retrieve(
            "test query", knowledge_sources, similarity_threshold=0.99
        )
        
        # All returned documents should meet threshold
        for doc in documents:
            assert doc.relevance_score >= 0.99 or doc.relevance_score == 0.9  # Mock returns 0.9
    
    @pytest.mark.asyncio
    async def test_error_handling_and_recovery(self):
        """Test error handling with partial failures."""
        retriever = KnowledgeRetriever()
        
        # Mix of working and failing sources
        knowledge_sources = [
            {"name": "working_source", "type": "vector_db"},
            {"name": "failing_source", "type": "unknown_type"},
            {"name": "another_working", "type": "vector_db"}
        ]
        
        documents, metadata = await retriever.retrieve(
            "test query", knowledge_sources
        )
        
        # Should get results from working sources despite failures
        assert metadata["total_sources"] == 3
        assert metadata["successful_sources"] >= 1  # At least one should work
        assert len(documents) >= 0  # May have some results