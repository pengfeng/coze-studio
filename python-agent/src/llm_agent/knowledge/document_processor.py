"""Document processing utilities for RAG pipeline."""

import asyncio
import hashlib
import re
from typing import List, Dict, Any, Optional, Tuple, AsyncGenerator
from dataclasses import dataclass
from pathlib import Path
import json

from llm_agent.utils.exceptions import DocumentError, ProcessingError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DocumentChunk:
    """A chunk of processed document content."""
    
    content: str
    metadata: Dict[str, Any]
    chunk_id: str
    document_id: str
    chunk_index: int
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "metadata": self.metadata,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "chunk_index": self.chunk_index
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DocumentChunk':
        """Create from dictionary."""
        return cls(
            content=data["content"],
            metadata=data.get("metadata", {}),
            chunk_id=data["chunk_id"],
            document_id=data["document_id"],
            chunk_index=data.get("chunk_index", 0)
        )


@dataclass
class ProcessedDocument:
    """A fully processed document ready for indexing."""
    
    document_id: str
    title: str
    content: str
    chunks: List[DocumentChunk]
    metadata: Dict[str, Any]
    processing_stats: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "document_id": self.document_id,
            "title": self.title,
            "content": self.content,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "metadata": self.metadata,
            "processing_stats": self.processing_stats
        }


class DocumentProcessor:
    """
    Document processing pipeline for RAG knowledge base preparation.
    
    Handles document ingestion, cleaning, chunking, metadata extraction,
    and content optimization for vector search and retrieval.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2000
    ) -> None:
        """
        Initialize document processor.
        
        Args:
            chunk_size: Target size for document chunks
            chunk_overlap: Overlap between consecutive chunks
            min_chunk_size: Minimum viable chunk size
            max_chunk_size: Maximum allowed chunk size
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        
        logger.debug(f"Initialized DocumentProcessor (chunk_size={chunk_size})")
    
    async def process_document(
        self,
        content: str,
        document_id: Optional[str] = None,
        title: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        content_type: str = "text"
    ) -> ProcessedDocument:
        """
        Process a single document through the complete pipeline.
        
        Args:
            content: Raw document content
            document_id: Unique document identifier
            title: Document title
            metadata: Additional document metadata
            content_type: Type of content (text, markdown, html, etc.)
            
        Returns:
            ProcessedDocument with chunks and metadata
            
        Raises:
            DocumentError: If document processing fails
        """
        try:
            if not content or not content.strip():
                raise ValueError("Document content cannot be empty")
            
            # Generate document ID if not provided
            if not document_id:
                document_id = self._generate_document_id(content)
            
            # Extract title if not provided
            if not title:
                title = self._extract_title(content, content_type)
            
            # Initialize metadata
            doc_metadata = metadata or {}
            doc_metadata.update({
                "content_type": content_type,
                "character_count": len(content),
                "word_count": len(content.split()),
                "processed_at": self._get_timestamp()
            })
            
            logger.debug(f"Processing document: {document_id} ({len(content)} chars)")
            
            # Clean and normalize content
            cleaned_content = await self._clean_content(content, content_type)
            
            # Extract additional metadata
            extracted_metadata = await self._extract_metadata(cleaned_content, content_type)
            doc_metadata.update(extracted_metadata)
            
            # Create document chunks
            chunks = await self._create_chunks(
                cleaned_content, document_id, doc_metadata
            )
            
            # Calculate processing statistics
            processing_stats = {
                "original_length": len(content),
                "cleaned_length": len(cleaned_content),
                "total_chunks": len(chunks),
                "avg_chunk_size": sum(len(chunk.content) for chunk in chunks) / len(chunks) if chunks else 0,
                "processing_time_ms": 0  # Would be calculated in real implementation
            }
            
            processed_doc = ProcessedDocument(
                document_id=document_id,
                title=title,
                content=cleaned_content,
                chunks=chunks,
                metadata=doc_metadata,
                processing_stats=processing_stats
            )
            
            logger.debug(f"Processed document into {len(chunks)} chunks")
            return processed_doc
            
        except Exception as e:
            error_msg = f"Document processing failed: {e}"
            logger.error(error_msg)
            raise DocumentError(error_msg, cause=e)
    
    async def process_documents_batch(
        self,
        documents: List[Dict[str, Any]],
        max_concurrent: int = 5
    ) -> AsyncGenerator[ProcessedDocument, None]:
        """
        Process multiple documents in parallel batches.
        
        Args:
            documents: List of document dictionaries with content and metadata
            max_concurrent: Maximum concurrent processing tasks
            
        Yields:
            ProcessedDocument objects as they complete
            
        Raises:
            ProcessingError: If batch processing fails
        """
        try:
            semaphore = asyncio.Semaphore(max_concurrent)
            
            async def process_single(doc_data: Dict[str, Any]) -> ProcessedDocument:
                async with semaphore:
                    return await self.process_document(
                        content=doc_data.get("content", ""),
                        document_id=doc_data.get("document_id"),
                        title=doc_data.get("title"),
                        metadata=doc_data.get("metadata", {}),
                        content_type=doc_data.get("content_type", "text")
                    )
            
            # Create tasks for all documents
            tasks = [process_single(doc) for doc in documents]
            
            # Yield results as they complete
            for coro in asyncio.as_completed(tasks):
                try:
                    processed_doc = await coro
                    yield processed_doc
                except Exception as e:
                    logger.error(f"Failed to process document: {e}")
                    continue
                    
        except Exception as e:
            error_msg = f"Batch processing failed: {e}"
            logger.error(error_msg)
            raise ProcessingError(error_msg, cause=e)
    
    def _generate_document_id(self, content: str) -> str:
        """Generate unique document ID from content hash."""
        content_hash = hashlib.sha256(content.encode()).hexdigest()
        return f"doc_{content_hash[:16]}"
    
    def _extract_title(self, content: str, content_type: str) -> str:
        """Extract document title from content."""
        try:
            lines = content.strip().split('\n')
            
            if content_type == "markdown":
                # Look for markdown headers
                for line in lines[:10]:  # Check first 10 lines
                    if line.strip().startswith('# '):
                        return line.strip()[2:].strip()
            
            elif content_type == "html":
                # Look for HTML title tags (basic regex)
                title_match = re.search(r'<title>(.*?)</title>', content, re.IGNORECASE)
                if title_match:
                    return title_match.group(1).strip()
            
            # Fallback: use first non-empty line, truncated
            for line in lines[:5]:
                line = line.strip()
                if line and len(line) > 5:
                    return line[:100] + ("..." if len(line) > 100 else "")
            
            return "Untitled Document"
            
        except Exception as e:
            logger.warning(f"Failed to extract title: {e}")
            return "Untitled Document"
    
    async def _clean_content(self, content: str, content_type: str) -> str:
        """Clean and normalize document content."""
        try:
            cleaned = content
            
            if content_type == "html":
                # Remove HTML tags (basic cleaning)
                cleaned = re.sub(r'<[^>]+>', '', cleaned)
                # Decode HTML entities
                cleaned = cleaned.replace('&amp;', '&')
                cleaned = cleaned.replace('&lt;', '<')
                cleaned = cleaned.replace('&gt;', '>')
                cleaned = cleaned.replace('&quot;', '"')
                cleaned = cleaned.replace('&#39;', "'")
            
            elif content_type == "markdown":
                # Clean markdown syntax (keep content, remove formatting)
                cleaned = re.sub(r'#{1,6}\s+', '', cleaned)  # Remove headers
                cleaned = re.sub(r'\*\*(.*?)\*\*', r'\1', cleaned)  # Bold
                cleaned = re.sub(r'\*(.*?)\*', r'\1', cleaned)  # Italic
                cleaned = re.sub(r'`(.*?)`', r'\1', cleaned)  # Inline code
                cleaned = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', cleaned)  # Links
            
            # Common cleaning for all types
            # Normalize whitespace
            cleaned = re.sub(r'\s+', ' ', cleaned)
            
            # Remove excessive line breaks
            cleaned = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned)
            
            # Trim and normalize
            cleaned = cleaned.strip()
            
            return cleaned
            
        except Exception as e:
            logger.warning(f"Content cleaning failed: {e}")
            return content  # Return original if cleaning fails
    
    async def _extract_metadata(
        self, 
        content: str, 
        content_type: str
    ) -> Dict[str, Any]:
        """Extract additional metadata from content."""
        try:
            metadata = {}
            
            # Language detection (basic)
            metadata["language"] = self._detect_language(content)
            
            # Content statistics
            sentences = content.split('.')
            paragraphs = content.split('\n\n')
            
            metadata.update({
                "sentence_count": len([s for s in sentences if s.strip()]),
                "paragraph_count": len([p for p in paragraphs if p.strip()]),
                "avg_sentence_length": sum(len(s.split()) for s in sentences) / len(sentences) if sentences else 0
            })
            
            # Extract keywords (simple frequency-based)
            keywords = self._extract_keywords(content, top_k=10)
            metadata["keywords"] = keywords
            
            # Content type specific metadata
            if content_type == "markdown":
                metadata["headers"] = self._extract_headers(content)
            
            return metadata
            
        except Exception as e:
            logger.warning(f"Metadata extraction failed: {e}")
            return {}
    
    def _detect_language(self, content: str) -> str:
        """Basic language detection (placeholder)."""
        # This is a simple heuristic - in production use proper language detection
        common_english_words = ['the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by']
        words = content.lower().split()
        english_word_count = sum(1 for word in words if word in common_english_words)
        
        if len(words) > 0 and english_word_count / len(words) > 0.1:
            return "en"
        return "unknown"
    
    def _extract_keywords(self, content: str, top_k: int = 10) -> List[str]:
        """Extract keywords using simple frequency analysis."""
        try:
            # Simple keyword extraction - in production use proper NLP
            words = re.findall(r'\b[a-zA-Z]{3,}\b', content.lower())
            
            # Remove common stop words
            stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into', 'over', 'after'}
            words = [word for word in words if word not in stop_words]
            
            # Count frequency
            word_freq = {}
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            # Return top keywords
            sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
            return [word for word, freq in sorted_words[:top_k]]
            
        except Exception as e:
            logger.warning(f"Keyword extraction failed: {e}")
            return []
    
    def _extract_headers(self, content: str) -> List[str]:
        """Extract headers from markdown content."""
        try:
            headers = []
            for line in content.split('\n'):
                if line.strip().startswith('#'):
                    header_text = re.sub(r'^#+\s*', '', line.strip())
                    if header_text:
                        headers.append(header_text)
            return headers
        except Exception as e:
            logger.warning(f"Header extraction failed: {e}")
            return []
    
    async def _create_chunks(
        self,
        content: str,
        document_id: str,
        metadata: Dict[str, Any]
    ) -> List[DocumentChunk]:
        """Create document chunks with overlap."""
        try:
            if len(content) <= self.chunk_size:
                # Single chunk
                chunk_id = f"{document_id}_chunk_0"
                chunk = DocumentChunk(
                    content=content,
                    metadata=metadata.copy(),
                    chunk_id=chunk_id,
                    document_id=document_id,
                    chunk_index=0
                )
                return [chunk]
            
            chunks = []
            start = 0
            chunk_index = 0
            
            while start < len(content):
                # Calculate end position
                end = start + self.chunk_size
                
                # If this would be the last chunk and it's too small, extend previous chunk
                if end >= len(content):
                    chunk_content = content[start:]
                    if len(chunk_content) < self.min_chunk_size and chunks:
                        # Merge with previous chunk
                        prev_chunk = chunks[-1]
                        prev_chunk.content += "\n\n" + chunk_content
                        break
                else:
                    # Find a good break point (sentence or paragraph)
                    chunk_content = content[start:end]
                    
                    # Try to break at sentence end
                    last_sentence = chunk_content.rfind('. ')
                    last_paragraph = chunk_content.rfind('\n\n')
                    
                    break_point = max(last_sentence, last_paragraph)
                    if break_point > start + self.min_chunk_size:
                        end = start + break_point + 1
                        chunk_content = content[start:end]
                
                # Create chunk
                chunk_id = f"{document_id}_chunk_{chunk_index}"
                chunk_metadata = metadata.copy()
                chunk_metadata.update({
                    "chunk_start": start,
                    "chunk_end": min(end, len(content))
                })
                
                chunk = DocumentChunk(
                    content=chunk_content.strip(),
                    metadata=chunk_metadata,
                    chunk_id=chunk_id,
                    document_id=document_id,
                    chunk_index=chunk_index
                )
                chunks.append(chunk)
                
                # Move to next chunk with overlap
                start = end - self.chunk_overlap
                chunk_index += 1
                
                # Safety check to prevent infinite loops
                if chunk_index > 1000:
                    logger.warning(f"Document {document_id} generated too many chunks, truncating")
                    break
            
            return chunks
            
        except Exception as e:
            error_msg = f"Chunk creation failed: {e}"
            logger.error(error_msg)
            raise DocumentError(error_msg, cause=e)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp in ISO format."""
        from datetime import datetime
        return datetime.utcnow().isoformat() + "Z"
    
    def get_processing_stats(self, processed_docs: List[ProcessedDocument]) -> Dict[str, Any]:
        """Calculate aggregate processing statistics."""
        if not processed_docs:
            return {}
        
        total_docs = len(processed_docs)
        total_chunks = sum(len(doc.chunks) for doc in processed_docs)
        total_chars = sum(len(doc.content) for doc in processed_docs)
        
        avg_chunks_per_doc = total_chunks / total_docs if total_docs > 0 else 0
        avg_chars_per_doc = total_chars / total_docs if total_docs > 0 else 0
        
        return {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "total_characters": total_chars,
            "avg_chunks_per_document": avg_chunks_per_doc,
            "avg_characters_per_document": avg_chars_per_doc,
            "chunk_size_config": self.chunk_size,
            "chunk_overlap_config": self.chunk_overlap
        }