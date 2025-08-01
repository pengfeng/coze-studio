#!/usr/bin/env python3
"""RAG-enabled chatbot example using knowledge retrieval."""

import asyncio
import os
from typing import List, Dict, Any

from llm_agent import ReActAgent
from llm_agent.tools import BaseTool
from llm_agent.knowledge import KnowledgeRetriever, DocumentProcessor, VectorStore


class KnowledgeSearchTool(BaseTool):
    """Tool for searching knowledge base."""
    
    def __init__(self, knowledge_retriever: KnowledgeRetriever):
        super().__init__(
            name="search_knowledge",
            description="Search the knowledge base for relevant information"
        )
        self.knowledge_retriever = knowledge_retriever
    
    async def execute(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """Search knowledge base."""
        try:
            # Sample knowledge sources configuration
            knowledge_sources = [
                {
                    "name": "documentation",
                    "type": "vector_db",
                    "collection": "docs"
                },
                {
                    "name": "faq",
                    "type": "api",
                    "endpoint": "https://api.example.com/search",
                    "auth": {"type": "bearer", "token": "demo-token"}
                }
            ]
            
            documents, metadata = await self.knowledge_retriever.retrieve(
                query=query,
                knowledge_sources=knowledge_sources,
                max_results=max_results,
                rerank=True
            )
            
            if not documents:
                return {
                    "success": True,
                    "result": "No relevant information found in knowledge base.",
                    "content": "No relevant information found."
                }
            
            # Format results
            formatted_results = []
            for doc in documents:
                formatted_results.append({
                    "content": doc.content,
                    "source": doc.source,
                    "relevance_score": doc.relevance_score,
                    "preview": doc.get_preview(150)
                })
            
            # Create summary content
            content_parts = [f"Found {len(documents)} relevant documents:"]
            for i, doc in enumerate(documents[:3], 1):  # Show top 3
                content_parts.append(f"\n{i}. **{doc.source}** (Score: {doc.relevance_score:.2f})")
                content_parts.append(f"   {doc.get_preview(200)}")
            
            if len(documents) > 3:
                content_parts.append(f"\n... and {len(documents) - 3} more results")
            
            return {
                "success": True,
                "result": formatted_results,
                "content": "\n".join(content_parts),
                "metadata": metadata
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "content": f"Knowledge search failed: {e}"
            }
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema."""
        return {
            "type": "function",
            "function": {
                "name": "search_knowledge",
                "description": "Search the knowledge base for relevant information",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query for the knowledge base"
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of results to return",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                }
            }
        }


class DocumentSummarizer(BaseTool):
    """Tool for summarizing documents."""
    
    def __init__(self):
        super().__init__(
            name="summarize_document",
            description="Summarize a document or text content"
        )
    
    async def execute(self, content: str, max_length: int = 200) -> Dict[str, Any]:
        """Summarize document content."""
        try:
            if not content.strip():
                return {
                    "success": False,
                    "error": "No content provided to summarize",
                    "content": ""
                }
            
            # Simple extractive summarization (first and last sentences + keywords)
            sentences = [s.strip() for s in content.split('.') if s.strip()]
            
            if len(sentences) <= 2:
                summary = content[:max_length] + ("..." if len(content) > max_length else "")
            else:
                # Take first sentence, middle key sentence, and last sentence
                first_sentence = sentences[0] + "."
                last_sentence = sentences[-1] + "."
                
                # Find sentence with most common words (simple heuristic)
                word_freq = {}
                for sentence in sentences:
                    for word in sentence.lower().split():
                        if len(word) > 3:  # Skip short words
                            word_freq[word] = word_freq.get(word, 0) + 1
                
                # Score sentences by word frequency
                sentence_scores = []
                for i, sentence in enumerate(sentences[1:-1], 1):  # Skip first and last
                    score = sum(word_freq.get(word.lower(), 0) for word in sentence.split())
                    sentence_scores.append((score, i, sentence))
                
                # Get best middle sentence
                if sentence_scores:
                    sentence_scores.sort(reverse=True)
                    key_sentence = sentence_scores[0][2] + "."
                    summary = f"{first_sentence} {key_sentence} {last_sentence}"
                else:
                    summary = f"{first_sentence} {last_sentence}"
                
                # Truncate if still too long
                if len(summary) > max_length:
                    summary = summary[:max_length-3] + "..."
            
            return {
                "success": True,
                "result": summary,
                "content": f"Summary: {summary}",
                "metadata": {
                    "original_length": len(content),
                    "summary_length": len(summary),
                    "compression_ratio": len(summary) / len(content) if content else 0
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "content": f"Summarization failed: {e}"
            }
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema."""
        return {
            "type": "function",
            "function": {
                "name": "summarize_document",
                "description": "Summarize a document or text content",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "Text content to summarize"
                        },
                        "max_length": {
                            "type": "integer",
                            "description": "Maximum length of summary",
                            "default": 200
                        }
                    },
                    "required": ["content"]
                }
            }
        }


async def setup_knowledge_base():
    """Set up sample knowledge base with documents."""
    print("Setting up knowledge base...")
    
    # Initialize document processor
    doc_processor = DocumentProcessor(
        chunk_size=800,
        chunk_overlap=100,
        min_chunk_size=50
    )
    
    # Sample documents
    sample_docs = [
        {
            "content": """
            Machine Learning Fundamentals
            
            Machine learning is a subset of artificial intelligence (AI) that enables computers to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can analyze data, identify patterns, and make decisions with minimal human intervention.
            
            There are three main types of machine learning:
            
            1. Supervised Learning: Uses labeled training data to learn a mapping function from inputs to outputs. Common examples include classification and regression tasks.
            
            2. Unsupervised Learning: Finds hidden patterns in data without labeled examples. Clustering and dimensionality reduction are typical applications.
            
            3. Reinforcement Learning: Learns through interaction with an environment, receiving rewards or penalties for actions taken.
            
            Key algorithms include linear regression, decision trees, neural networks, support vector machines, and k-means clustering. The choice of algorithm depends on the problem type, data size, and accuracy requirements.
            """,
            "title": "Machine Learning Basics",
            "metadata": {"category": "AI", "difficulty": "beginner"}
        },
        {
            "content": """
            Python Programming Best Practices
            
            Writing clean, maintainable Python code requires following established best practices and conventions. Here are essential guidelines for Python developers:
            
            Code Style and Formatting:
            - Follow PEP 8 style guidelines for consistent formatting
            - Use meaningful variable and function names
            - Keep line length under 79 characters
            - Use proper indentation (4 spaces per level)
            
            Error Handling:
            - Use specific exception types rather than bare except clauses
            - Provide meaningful error messages
            - Clean up resources using context managers (with statements)
            
            Performance Optimization:
            - Use list comprehensions for simple transformations
            - Leverage built-in functions like map(), filter(), and reduce()
            - Profile code to identify bottlenecks before optimizing
            - Use appropriate data structures for the task
            
            Testing and Documentation:
            - Write unit tests for all functions
            - Use docstrings to document modules, classes, and functions
            - Include type hints for better code clarity
            - Follow the DRY (Don't Repeat Yourself) principle
            """,
            "title": "Python Best Practices",
            "metadata": {"category": "Programming", "language": "Python"}
        },
        {
            "content": """
            Data Science Workflow
            
            A typical data science project follows a structured workflow that ensures systematic analysis and reliable results. Understanding this process is crucial for successful data science projects.
            
            1. Problem Definition:
            - Clearly define the business problem or research question
            - Identify success metrics and constraints
            - Determine the type of analysis needed (descriptive, predictive, prescriptive)
            
            2. Data Collection and Preparation:
            - Gather data from various sources (databases, APIs, files)
            - Clean and preprocess data (handle missing values, outliers)
            - Perform exploratory data analysis (EDA) to understand patterns
            - Feature engineering and selection
            
            3. Model Development:
            - Select appropriate algorithms based on the problem type
            - Split data into training, validation, and test sets
            - Train models and tune hyperparameters
            - Evaluate model performance using appropriate metrics
            
            4. Deployment and Monitoring:
            - Deploy models to production environments
            - Set up monitoring for model performance and data drift
            - Establish feedback loops for continuous improvement
            - Document processes and maintain version control
            
            Tools commonly used include Python/R for analysis, SQL for data extraction, and various visualization libraries for insights communication.
            """,
            "title": "Data Science Process",
            "metadata": {"category": "Data Science", "difficulty": "intermediate"}
        }
    ]
    
    # Process documents
    processed_docs = []
    async for doc in doc_processor.process_documents_batch(sample_docs):
        processed_docs.append(doc)
        print(f"Processed: {doc.title} ({len(doc.chunks)} chunks)")
    
    print(f"Knowledge base ready with {len(processed_docs)} documents")
    return processed_docs


async def main():
    """Main chatbot loop with RAG capabilities."""
    # Get API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
    
    print("=== RAG-Enabled Chatbot ===")
    print("Setting up knowledge base and tools...")
    
    # Set up knowledge base
    processed_docs = await setup_knowledge_base()
    
    # Initialize knowledge retriever
    knowledge_retriever = KnowledgeRetriever(
        default_max_results=5,
        default_threshold=0.6
    )
    
    # Create tools
    knowledge_tool = KnowledgeSearchTool(knowledge_retriever)
    summarizer_tool = DocumentSummarizer()
    
    # Create RAG-enabled agent with custom system prompt
    rag_system_prompt = """You are a knowledgeable AI assistant with access to a comprehensive knowledge base and document processing tools.

When users ask questions:
1. First, search the knowledge base for relevant information using the search_knowledge tool
2. If you find relevant information, use it to provide accurate, detailed answers
3. You can also summarize long documents or content using the summarize_document tool
4. Always cite your sources when using information from the knowledge base
5. If no relevant information is found, use your general knowledge but mention that you couldn't find specific information in the knowledge base

Be helpful, accurate, and transparent about your information sources."""
    
    agent = ReActAgent(
        api_key=api_key,
        model="gpt-4",
        tools=[knowledge_tool, summarizer_tool],
        system_prompt=rag_system_prompt,
        temperature=0.7,
        stream_responses=True
    )
    
    print("\nRAG Chatbot is ready!")
    print("Try asking about:")
    print("- Machine learning concepts")
    print("- Python programming best practices") 
    print("- Data science workflows")
    print("- Or ask me to summarize any text content")
    print("\nType 'quit' to exit\n")
    
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            
            if not user_input:
                continue
            
            print("Assistant: ", end="", flush=True)
            
            # Stream response with RAG
            async for response in agent.chat(user_input):
                if response.get("type") == "content":
                    content = response.get("content", "")
                    print(content, end="", flush=True)
                
                elif response.get("type") == "tool_call":
                    tool_name = response.get("tool_name", "unknown")
                    status = response.get("status", "unknown")
                    if status == "started":
                        print(f"\n[Searching {tool_name}...]", end="", flush=True)
                
                elif response.get("type") == "tool_result":
                    status = response.get("status", "unknown")
                    if status == "completed":
                        print(" ✓", end="", flush=True)
                    elif status == "failed":
                        error = response.get("error", "Unknown error")
                        print(f" ✗ ({error})", end="", flush=True)
                
                elif response.get("type") == "error":
                    error_msg = response.get("content", "Unknown error")
                    print(f"\n[Error: {error_msg}]")
            
            print("\n")  # New line after response
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            continue


if __name__ == "__main__":
    asyncio.run(main())