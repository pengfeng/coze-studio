"""Tool selection and pre-retrieval for query relevance optimization."""

from typing import Dict, Any, List, Optional, Set, Tuple
import re
from dataclasses import dataclass
from collections import defaultdict
from datetime import datetime

from llm_agent.utils.exceptions import AgentError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToolRelevanceScore:
    """Represents tool relevance scoring."""
    
    tool_name: str
    relevance_score: float
    matching_keywords: List[str]
    semantic_score: Optional[float] = None
    category_match: bool = False
    description_match: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "tool_name": self.tool_name,
            "relevance_score": self.relevance_score,
            "matching_keywords": self.matching_keywords,
            "semantic_score": self.semantic_score,
            "category_match": self.category_match,
            "description_match": self.description_match
        }


class ToolSelector:
    """Selects and filters tools based on query relevance."""
    
    def __init__(self):
        """Initialize tool selector."""
        self._keyword_cache: Dict[str, Set[str]] = {}
        self._semantic_embeddings_available = self._check_embeddings_availability()
        
    def _check_embeddings_availability(self) -> bool:
        """Check if sentence embeddings are available."""
        try:
            # Check for common embedding libraries
            import sentence_transformers
            return True
        except ImportError:
            try:
                import openai
                return True  # Can use OpenAI embeddings
            except ImportError:
                logger.info("No embedding libraries available, using keyword-based matching only")
                return False
    
    def select_tools(
        self,
        user_query: str,
        available_tools: List[Dict[str, Any]],
        agent_config: Dict[str, Any],
        max_tools: int = 20,
        use_semantic_matching: bool = True
    ) -> Tuple[List[Dict[str, Any]], Set[str]]:
        """
        Select relevant tools based on query analysis.
        
        Args:
            user_query: User's input query
            available_tools: Complete list of available tools
            agent_config: Agent configuration
            max_tools: Maximum number of tools to return
            use_semantic_matching: Whether to use semantic similarity
            
        Returns:
            Tuple of (selected tools, excluded tool names)
        """
        try:
            if not available_tools:
                return [], set()
            
            # Score all tools for relevance
            tool_scores = self._score_tools(
                query=user_query,
                tools=available_tools,
                config=agent_config,
                use_semantic=use_semantic_matching and self._semantic_embeddings_available
            )
            
            # Apply filtering strategies
            filtered_scores = self._apply_filters(
                tool_scores=tool_scores,
                query=user_query,
                config=agent_config
            )
            
            # Sort by relevance and apply limits
            filtered_scores.sort(key=lambda x: x.relevance_score, reverse=True)
            selected_scores = filtered_scores[:max_tools]
            
            # Extract selected tools and excluded names
            selected_tools = []
            selected_names = set()
            
            for score in selected_scores:
                # Find the original tool
                for tool in available_tools:
                    if tool.get("name") == score.tool_name:
                        # Add relevance metadata
                        enhanced_tool = tool.copy()
                        enhanced_tool["_relevance_score"] = score.relevance_score
                        enhanced_tool["_matching_keywords"] = score.matching_keywords
                        enhanced_tool["_selection_reason"] = self._get_selection_reason(score)
                        
                        selected_tools.append(enhanced_tool)
                        selected_names.add(score.tool_name)
                        break
            
            # Get excluded tool names
            all_tool_names = {tool.get("name") for tool in available_tools}
            excluded_names = all_tool_names - selected_names
            
            logger.info(f"Selected {len(selected_tools)}/{len(available_tools)} tools for query")
            return selected_tools, excluded_names
            
        except Exception as e:
            logger.error(f"Tool selection failed: {e}")
            # Fallback: return first max_tools tools
            fallback_tools = available_tools[:max_tools]
            excluded = {tool.get("name") for tool in available_tools[max_tools:]}
            return fallback_tools, excluded
    
    def _score_tools(
        self,
        query: str,
        tools: List[Dict[str, Any]],
        config: Dict[str, Any],
        use_semantic: bool = False
    ) -> List[ToolRelevanceScore]:
        """Score tools for relevance to the query."""
        query_keywords = self._extract_keywords(query)
        tool_scores = []
        
        for tool in tools:
            score = self._score_single_tool(
                tool=tool,
                query=query,
                query_keywords=query_keywords,
                config=config,
                use_semantic=use_semantic
            )
            tool_scores.append(score)
        
        return tool_scores
    
    def _score_single_tool(
        self,
        tool: Dict[str, Any],
        query: str,
        query_keywords: Set[str],
        config: Dict[str, Any],
        use_semantic: bool = False
    ) -> ToolRelevanceScore:
        """Score a single tool for relevance."""
        tool_name = tool.get("name", "")
        tool_description = tool.get("description", "")
        tool_category = tool.get("category", "")
        tool_keywords = tool.get("keywords", [])
        
        # Keyword-based scoring
        keyword_score, matching_keywords = self._calculate_keyword_score(
            query_keywords=query_keywords,
            tool_name=tool_name,
            tool_description=tool_description,
            tool_keywords=tool_keywords
        )
        
        # Category matching
        category_score = self._calculate_category_score(
            query=query,
            tool_category=tool_category,
            config=config
        )
        
        # Description similarity
        description_score = self._calculate_description_score(
            query=query,
            tool_description=tool_description
        )
        
        # Semantic similarity (if available)
        semantic_score = None
        if use_semantic:
            semantic_score = self._calculate_semantic_score(query, tool_description)
        
        # Combine scores
        weights = config.get("tool_selection_weights", {
            "keyword": 0.4,
            "category": 0.2,
            "description": 0.2,
            "semantic": 0.2
        })
        
        total_score = (
            keyword_score * weights.get("keyword", 0.4) +
            category_score * weights.get("category", 0.2) +
            description_score * weights.get("description", 0.2)
        )
        
        if semantic_score is not None:
            total_score += semantic_score * weights.get("semantic", 0.2)
        else:
            # Redistribute semantic weight to other components
            semantic_weight = weights.get("semantic", 0.2)
            total_score += semantic_weight * (keyword_score + description_score) / 2
        
        return ToolRelevanceScore(
            tool_name=tool_name,
            relevance_score=total_score,
            matching_keywords=matching_keywords,
            semantic_score=semantic_score,
            category_match=category_score > 0,
            description_match=description_score > 0
        )
    
    def _extract_keywords(self, text: str) -> Set[str]:
        """Extract keywords from text."""
        if not text:
            return set()
        
        # Use cache if available
        cache_key = text.lower()
        if cache_key in self._keyword_cache:
            return self._keyword_cache[cache_key]
        
        # Clean and tokenize
        text_clean = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text_clean.split()
        
        # Filter out common stop words
        stop_words = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'can', 'could', 'should', 'would',
            'i', 'me', 'my', 'you', 'your', 'we', 'us', 'our', 'they', 'them',
            'this', 'that', 'these', 'those', 'what', 'when', 'where', 'why',
            'how', 'do', 'does', 'did', 'have', 'had', 'get', 'got', 'make',
            'made', 'go', 'went', 'come', 'came', 'see', 'saw', 'know', 'knew'
        }
        
        # Extract meaningful keywords (length > 2, not stop words)
        keywords = {
            word for word in words 
            if len(word) > 2 and word not in stop_words
        }
        
        # Cache the result
        self._keyword_cache[cache_key] = keywords
        
        return keywords
    
    def _calculate_keyword_score(
        self,
        query_keywords: Set[str],
        tool_name: str,
        tool_description: str,
        tool_keywords: List[str]
    ) -> Tuple[float, List[str]]:
        """Calculate keyword-based relevance score."""
        if not query_keywords:
            return 0.0, []
        
        # Extract tool keywords
        tool_text = f"{tool_name} {tool_description} {' '.join(tool_keywords)}"
        tool_keyword_set = self._extract_keywords(tool_text)
        
        # Find matches
        matching_keywords = list(query_keywords.intersection(tool_keyword_set))
        
        if not matching_keywords:
            return 0.0, []
        
        # Calculate score based on matches
        score = len(matching_keywords) / len(query_keywords)
        
        # Bonus for tool name matches
        tool_name_keywords = self._extract_keywords(tool_name)
        name_matches = query_keywords.intersection(tool_name_keywords)
        if name_matches:
            score += 0.3  # Bonus for name match
        
        return min(score, 1.0), matching_keywords
    
    def _calculate_category_score(
        self,
        query: str,
        tool_category: str,
        config: Dict[str, Any]
    ) -> float:
        """Calculate category-based relevance score."""
        if not tool_category:
            return 0.0
        
        # Define category keywords
        category_keywords = {
            "web": ["website", "url", "web", "browser", "http", "html", "scrape"],
            "data": ["data", "database", "sql", "query", "table", "csv", "json"],
            "file": ["file", "document", "pdf", "txt", "excel", "word", "read", "write"],
            "api": ["api", "request", "endpoint", "service", "call", "rest", "graphql"],
            "math": ["calculate", "math", "number", "compute", "formula", "equation"],
            "text": ["text", "string", "parse", "format", "analyze", "process", "nlp"],
            "image": ["image", "picture", "photo", "visual", "draw", "generate", "edit"],
            "email": ["email", "mail", "send", "message", "notify", "communication"],
            "calendar": ["calendar", "schedule", "appointment", "meeting", "date", "time"],
            "weather": ["weather", "temperature", "forecast", "climate", "rain", "snow"],
            "search": ["search", "find", "lookup", "query", "discover", "explore"],
            "social": ["social", "twitter", "facebook", "linkedin", "post", "share"],
            "finance": ["finance", "money", "price", "stock", "investment", "payment"],
            "location": ["location", "map", "address", "gps", "coordinates", "place"]
        }
        
        query_lower = query.lower()
        category_lower = tool_category.lower()
        
        # Direct category match
        if category_lower in query_lower:
            return 1.0
        
        # Keyword-based category match
        keywords = category_keywords.get(category_lower, [])
        for keyword in keywords:
            if keyword in query_lower:
                return 0.8
        
        return 0.0
    
    def _calculate_description_score(self, query: str, tool_description: str) -> float:
        """Calculate description similarity score."""
        if not tool_description:
            return 0.0
        
        query_keywords = self._extract_keywords(query)
        description_keywords = self._extract_keywords(tool_description)
        
        if not query_keywords or not description_keywords:
            return 0.0
        
        # Jaccard similarity
        intersection = len(query_keywords.intersection(description_keywords))
        union = len(query_keywords.union(description_keywords))
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_semantic_score(self, query: str, tool_description: str) -> Optional[float]:
        """Calculate semantic similarity score using embeddings."""
        if not self._semantic_embeddings_available or not tool_description:
            return None
        
        try:
            # Try sentence-transformers first
            try:
                from sentence_transformers import SentenceTransformer
                import numpy as np
                
                # Use a small, fast model
                model = SentenceTransformer('all-MiniLM-L6-v2')
                
                # Get embeddings
                query_embedding = model.encode([query])
                desc_embedding = model.encode([tool_description])
                
                # Calculate cosine similarity
                similarity = np.dot(query_embedding[0], desc_embedding[0]) / (
                    np.linalg.norm(query_embedding[0]) * np.linalg.norm(desc_embedding[0])
                )
                
                return float(similarity)
                
            except ImportError:
                # Fallback to OpenAI embeddings
                return self._calculate_openai_semantic_score(query, tool_description)
                
        except Exception as e:
            logger.warning(f"Semantic scoring failed: {e}")
            return None
    
    def _calculate_openai_semantic_score(self, query: str, tool_description: str) -> Optional[float]:
        """Calculate semantic score using OpenAI embeddings."""
        try:
            import openai
            import numpy as np
            
            # Get embeddings from OpenAI
            response = openai.Embedding.create(
                input=[query, tool_description],
                model="text-embedding-ada-002"
            )
            
            embeddings = [item['embedding'] for item in response['data']]
            query_embedding = np.array(embeddings[0])
            desc_embedding = np.array(embeddings[1])
            
            # Calculate cosine similarity
            similarity = np.dot(query_embedding, desc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(desc_embedding)
            )
            
            return float(similarity)
            
        except Exception as e:
            logger.warning(f"OpenAI semantic scoring failed: {e}")
            return None
    
    def _apply_filters(
        self,
        tool_scores: List[ToolRelevanceScore],
        query: str,
        config: Dict[str, Any]
    ) -> List[ToolRelevanceScore]:
        """Apply filtering strategies to tool scores."""
        filtered_scores = tool_scores.copy()
        
        # Minimum relevance threshold
        min_threshold = config.get("min_relevance_threshold", 0.1)
        filtered_scores = [
            score for score in filtered_scores 
            if score.relevance_score >= min_threshold
        ]
        
        # Category preferences
        preferred_categories = config.get("preferred_tool_categories", [])
        if preferred_categories:
            # Boost scores for preferred categories
            for score in filtered_scores:
                # Find the original tool to check category
                for tool in config.get("available_tools", []):
                    if tool.get("name") == score.tool_name:
                        if tool.get("category") in preferred_categories:
                            score.relevance_score *= 1.2  # 20% boost
                        break
        
        # Avoid certain tools if specified
        avoid_tools = config.get("avoid_tools", [])
        if avoid_tools:
            filtered_scores = [
                score for score in filtered_scores 
                if score.tool_name not in avoid_tools
            ]
        
        # Ensure minimum variety in categories
        if config.get("ensure_category_diversity", False):
            filtered_scores = self._ensure_category_diversity(filtered_scores, config)
        
        return filtered_scores
    
    def _ensure_category_diversity(
        self,
        tool_scores: List[ToolRelevanceScore],
        config: Dict[str, Any]
    ) -> List[ToolRelevanceScore]:
        """Ensure diversity in tool categories."""
        max_per_category = config.get("max_tools_per_category", 5)
        
        # Group by category
        category_groups = defaultdict(list)
        available_tools = config.get("available_tools", [])
        
        for score in tool_scores:
            # Find tool category
            category = "unknown"
            for tool in available_tools:
                if tool.get("name") == score.tool_name:
                    category = tool.get("category", "unknown")
                    break
            
            category_groups[category].append(score)
        
        # Limit tools per category
        diverse_scores = []
        for category, scores in category_groups.items():
            # Sort by relevance and take top N
            scores.sort(key=lambda x: x.relevance_score, reverse=True)
            diverse_scores.extend(scores[:max_per_category])
        
        return diverse_scores
    
    def _get_selection_reason(self, score: ToolRelevanceScore) -> str:
        """Get human-readable selection reason."""
        reasons = []
        
        if score.matching_keywords:
            reasons.append(f"keyword match: {', '.join(score.matching_keywords[:3])}")
        
        if score.category_match:
            reasons.append("category relevance")
        
        if score.description_match:
            reasons.append("description similarity")
        
        if score.semantic_score and score.semantic_score > 0.7:
            reasons.append("high semantic similarity")
        
        if not reasons:
            reasons.append("general relevance")
        
        return "; ".join(reasons)
    
    def analyze_tool_coverage(
        self,
        query: str,
        available_tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze how well available tools cover the query requirements."""
        query_keywords = self._extract_keywords(query)
        
        # Analyze coverage
        covered_keywords = set()
        tool_coverage = {}
        
        for tool in available_tools:
            tool_name = tool.get("name", "")
            tool_text = f"{tool_name} {tool.get('description', '')} {' '.join(tool.get('keywords', []))}"
            tool_keywords = self._extract_keywords(tool_text)
            
            # Find coverage for this tool
            tool_matches = query_keywords.intersection(tool_keywords)
            if tool_matches:
                tool_coverage[tool_name] = list(tool_matches)
                covered_keywords.update(tool_matches)
        
        uncovered_keywords = query_keywords - covered_keywords
        coverage_ratio = len(covered_keywords) / len(query_keywords) if query_keywords else 1.0
        
        return {
            "total_query_keywords": len(query_keywords),
            "covered_keywords": list(covered_keywords),
            "uncovered_keywords": list(uncovered_keywords),
            "coverage_ratio": coverage_ratio,
            "tool_coverage": tool_coverage,
            "tools_with_matches": len(tool_coverage),
            "coverage_quality": "excellent" if coverage_ratio > 0.8 else 
                              "good" if coverage_ratio > 0.6 else
                              "partial" if coverage_ratio > 0.3 else "poor"
        }


def pre_retrieve_tools(
    user_query: str,
    available_tools: List[Dict[str, Any]],
    agent_config: Dict[str, Any],
    max_tools: int = 20,
    use_semantic_matching: bool = True
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    Prepare and filter tools based on query relevance for agent execution.
    
    Analyzes user query to identify potentially relevant tools, reducing
    the tool context sent to LLM while maintaining capability coverage.
    Uses semantic similarity and keyword matching.
    
    Args:
        user_query: User's input query for tool relevance analysis
        available_tools: Complete list of tools with schemas and descriptions
        agent_config: Agent configuration containing tool preferences
        max_tools: Maximum number of tools to include in LLM context
        use_semantic_matching: Whether to use embedding-based tool matching
        
    Returns:
        Tuple of (filtered tools list, set of excluded tool names)
        
    Raises:
        ValueError: If max_tools exceeds available tools
        RuntimeError: If semantic matching fails
    """
    try:
        # Validate inputs
        if not isinstance(available_tools, list):
            raise ValueError("available_tools must be a list")
        
        if max_tools > len(available_tools):
            logger.warning(f"max_tools ({max_tools}) exceeds available tools ({len(available_tools)})")
            max_tools = len(available_tools)
        
        if max_tools <= 0:
            raise ValueError("max_tools must be positive")
        
        # Initialize selector
        selector = ToolSelector()
        
        # Select tools
        selected_tools, excluded_names = selector.select_tools(
            user_query=user_query,
            available_tools=available_tools,
            agent_config=agent_config,
            max_tools=max_tools,
            use_semantic_matching=use_semantic_matching
        )
        
        # Analyze coverage
        coverage_analysis = selector.analyze_tool_coverage(user_query, available_tools)
        
        # Add metadata to config
        enhanced_config = agent_config.copy()
        enhanced_config["_tool_selection_metadata"] = {
            "total_available": len(available_tools),
            "selected_count": len(selected_tools),
            "excluded_count": len(excluded_names),
            "coverage_analysis": coverage_analysis,
            "selection_timestamp": datetime.utcnow().isoformat()
        }
        
        logger.info(f"Pre-retrieved {len(selected_tools)} tools from {len(available_tools)} available "
                   f"(coverage: {coverage_analysis['coverage_quality']})")
        
        return selected_tools, excluded_names
        
    except Exception as e:
        logger.error(f"Tool pre-retrieval failed: {e}")
        
        # Fallback: return first N tools
        fallback_tools = available_tools[:max_tools]
        excluded = {tool.get("name", f"tool_{i}") for i, tool in enumerate(available_tools[max_tools:])}
        
        return fallback_tools, excluded