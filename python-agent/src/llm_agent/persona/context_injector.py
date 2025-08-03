"""Context injection for dynamic persona enhancement."""

from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta

from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class ContextInjector:
    """Injects dynamic context into persona rendering."""
    
    def __init__(self):
        """Initialize context injector."""
        self._context_cache: Dict[str, Any] = {}
        self._cache_timestamps: Dict[str, datetime] = {}
        
    def inject_context(
        self,
        base_context: Dict[str, Any],
        user_input: Dict[str, Any],
        injection_config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Inject dynamic context variables.
        
        Args:
            base_context: Base context variables
            user_input: User input data
            injection_config: Configuration for context injection
            
        Returns:
            Enhanced context with injected variables
        """
        config = injection_config or {}
        enhanced_context = {}
        
        try:
            # Time-based context
            if config.get("inject_time", True):
                enhanced_context.update(self._inject_time_context())
            
            # User information context
            if config.get("inject_user_info", True):
                enhanced_context.update(self._inject_user_context(user_input))
            
            # Conversation statistics
            if config.get("inject_conversation_stats", True):
                enhanced_context.update(self._inject_conversation_context(user_input))
            
            # System information
            if config.get("inject_system_info", False):
                enhanced_context.update(self._inject_system_context())
            
            # Environment variables
            if config.get("inject_environment", False):
                env_vars = config.get("environment_variables", [])
                enhanced_context.update(self._inject_environment_context(env_vars))
            
            # Custom context injectors
            custom_injectors = config.get("custom_injectors", [])
            for injector_config in custom_injectors:
                enhanced_context.update(
                    self._apply_custom_injector(injector_config, base_context, user_input)
                )
            
            logger.debug(f"Injected {len(enhanced_context)} context variables")
            return enhanced_context
            
        except Exception as e:
            logger.error(f"Context injection failed: {e}")
            return {}
    
    def _inject_time_context(self) -> Dict[str, Any]:
        """Inject time-related context variables."""
        now = datetime.utcnow()
        
        return {
            "current_timestamp": now.isoformat(),
            "current_year": now.year,
            "current_month": now.month,
            "current_day": now.day,
            "current_hour": now.hour,
            "current_minute": now.minute,
            "day_of_week": now.strftime("%A"),
            "month_name": now.strftime("%B"),
            "formatted_date": now.strftime("%B %d, %Y"),
            "formatted_time": now.strftime("%I:%M %p UTC"),
            "formatted_datetime": now.strftime("%B %d, %Y at %I:%M %p UTC"),
            "unix_timestamp": int(now.timestamp()),
            "is_weekend": now.weekday() >= 5,
            "time_of_day": self._get_time_of_day(now.hour),
            "season": self._get_season(now.month)
        }
    
    def _inject_user_context(self, user_input: Dict[str, Any]) -> Dict[str, Any]:
        """Inject user-related context variables."""
        user_context = {}
        
        # Basic user info
        user_id = user_input.get("user_id")
        if user_id:
            user_context["user_id"] = user_id
            user_context["user_id_short"] = user_id[:8] if len(user_id) > 8 else user_id
        
        # User preferences
        preferences = user_input.get("preferences", {})
        user_context.update({
            "user_timezone": preferences.get("timezone", "UTC"),
            "user_language": preferences.get("language", "en"),
            "user_theme": preferences.get("theme", "default"),
            "user_notification_settings": preferences.get("notifications", {}),
            "user_preferred_format": preferences.get("response_format", "markdown")
        })
        
        # Query analysis
        query = user_input.get("query", "")
        if query:
            user_context.update({
                "query_length": len(query),
                "query_word_count": len(query.split()),
                "query_has_question": "?" in query,
                "query_language_detected": self._detect_query_language(query),
                "query_sentiment": self._analyze_query_sentiment(query),
                "query_intent": self._analyze_query_intent(query)
            })
        
        return user_context
    
    def _inject_conversation_context(self, user_input: Dict[str, Any]) -> Dict[str, Any]:
        """Inject conversation-related context variables."""
        conversation_context = user_input.get("conversation_context", {})
        
        return {
            "conversation_turn_count": conversation_context.get("turn_count", 0),
            "conversation_message_count": conversation_context.get("message_count", 0),
            "conversation_duration_minutes": conversation_context.get("duration_minutes", 0),
            "conversation_started_at": conversation_context.get("started_at"),
            "last_user_message_time": conversation_context.get("last_user_message_time"),
            "conversation_topic": conversation_context.get("topic", "general"),
            "conversation_complexity": conversation_context.get("complexity", "simple"),
            "user_satisfaction": conversation_context.get("satisfaction_score"),
            "has_previous_context": conversation_context.get("turn_count", 0) > 0,
            "is_follow_up": conversation_context.get("turn_count", 0) > 1,
            "conversation_tags": conversation_context.get("tags", [])
        }
    
    def _inject_system_context(self) -> Dict[str, Any]:
        """Inject system information context."""
        try:
            import platform
            import psutil
            
            return {
                "system_platform": platform.system(),
                "system_version": platform.version(),
                "python_version": platform.python_version(),
                "cpu_count": psutil.cpu_count(),
                "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
                "disk_free_gb": round(psutil.disk_usage("/").free / (1024**3), 2),
                "system_load": psutil.getloadavg()[0] if hasattr(psutil, 'getloadavg') else None
            }
        except ImportError:
            logger.warning("psutil not available for system context injection")
            import platform
            return {
                "system_platform": platform.system(),
                "python_version": platform.python_version()
            }
    
    def _inject_environment_context(self, env_vars: List[str]) -> Dict[str, Any]:
        """Inject environment variables."""
        import os
        
        env_context = {}
        for var_name in env_vars:
            value = os.getenv(var_name)
            if value is not None:
                env_context[f"env_{var_name.lower()}"] = value
        
        return env_context
    
    def _apply_custom_injector(
        self,
        injector_config: Dict[str, Any],
        base_context: Dict[str, Any],
        user_input: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Apply a custom context injector."""
        injector_type = injector_config.get("type")
        
        if injector_type == "static":
            return injector_config.get("variables", {})
        
        elif injector_type == "computed":
            return self._apply_computed_injector(injector_config, base_context, user_input)
        
        elif injector_type == "cached":
            return self._apply_cached_injector(injector_config, base_context, user_input)
        
        else:
            logger.warning(f"Unknown custom injector type: {injector_type}")
            return {}
    
    def _apply_computed_injector(
        self,
        config: Dict[str, Any],
        base_context: Dict[str, Any],
        user_input: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Apply computed context variables."""
        computed_vars = {}
        
        expressions = config.get("expressions", {})
        for var_name, expression in expressions.items():
            try:
                # Simple expression evaluation (extend as needed)
                if expression == "query_upper":
                    computed_vars[var_name] = user_input.get("query", "").upper()
                elif expression == "query_word_count":
                    computed_vars[var_name] = len(user_input.get("query", "").split())
                elif expression == "context_size":
                    computed_vars[var_name] = len(str(base_context))
                elif expression.startswith("format_time:"):
                    format_str = expression.split(":", 1)[1]
                    computed_vars[var_name] = datetime.utcnow().strftime(format_str)
                else:
                    # More complex expressions could be evaluated here
                    logger.warning(f"Unknown computed expression: {expression}")
                    
            except Exception as e:
                logger.error(f"Failed to compute variable {var_name}: {e}")
        
        return computed_vars
    
    def _apply_cached_injector(
        self,
        config: Dict[str, Any],
        base_context: Dict[str, Any],
        user_input: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Apply cached context variables."""
        cache_key = config.get("cache_key", "default")
        cache_ttl = config.get("cache_ttl_seconds", 300)  # 5 minutes default
        
        # Check cache
        if (cache_key in self._context_cache and 
            cache_key in self._cache_timestamps):
            
            cached_time = self._cache_timestamps[cache_key]
            if (datetime.utcnow() - cached_time).total_seconds() < cache_ttl:
                logger.debug(f"Using cached context for key: {cache_key}")
                return self._context_cache[cache_key]
        
        # Generate new context
        new_context = {}
        
        # Add expensive-to-compute variables here
        if config.get("include_system_stats", False):
            new_context.update(self._inject_system_context())
        
        # Cache the result
        self._context_cache[cache_key] = new_context
        self._cache_timestamps[cache_key] = datetime.utcnow()
        
        return new_context
    
    def _get_time_of_day(self, hour: int) -> str:
        """Get time of day description."""
        if 5 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 21:
            return "evening"
        else:
            return "night"
    
    def _get_season(self, month: int) -> str:
        """Get season based on month (Northern Hemisphere)."""
        if month in [12, 1, 2]:
            return "winter"
        elif month in [3, 4, 5]:
            return "spring"
        elif month in [6, 7, 8]:
            return "summer"
        else:
            return "autumn"
    
    def _detect_query_language(self, query: str) -> str:
        """Simple language detection for query."""
        # Very basic language detection - extend as needed
        if not query:
            return "unknown"
        
        # Count non-ASCII characters
        non_ascii_count = sum(1 for char in query if ord(char) > 127)
        non_ascii_ratio = non_ascii_count / len(query)
        
        if non_ascii_ratio > 0.1:
            return "non-english"
        else:
            return "english"
    
    def _analyze_query_sentiment(self, query: str) -> str:
        """Simple sentiment analysis for query."""
        if not query:
            return "neutral"
        
        query_lower = query.lower()
        
        # Basic sentiment keywords
        positive_words = ["good", "great", "excellent", "amazing", "wonderful", "thank", "please"]
        negative_words = ["bad", "terrible", "awful", "hate", "angry", "frustrated", "problem"]
        
        positive_count = sum(1 for word in positive_words if word in query_lower)
        negative_count = sum(1 for word in negative_words if word in query_lower)
        
        if positive_count > negative_count:
            return "positive"
        elif negative_count > positive_count:
            return "negative"
        else:
            return "neutral"
    
    def _analyze_query_intent(self, query: str) -> str:
        """Simple intent analysis for query."""
        if not query:
            return "unknown"
        
        query_lower = query.lower()
        
        # Basic intent patterns
        if any(word in query_lower for word in ["how", "what", "when", "where", "why", "which"]):
            return "question"
        elif any(word in query_lower for word in ["please", "can you", "could you", "would you"]):
            return "request"
        elif any(word in query_lower for word in ["help", "assist", "support"]):
            return "help"
        elif any(word in query_lower for word in ["create", "make", "generate", "build"]):
            return "creation"
        elif any(word in query_lower for word in ["explain", "describe", "tell me about"]):
            return "explanation"
        else:
            return "general"
    
    def clear_cache(self) -> None:
        """Clear the context cache."""
        self._context_cache.clear()
        self._cache_timestamps.clear()
        logger.debug("Cleared context injection cache")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "cache_size": len(self._context_cache),
            "cache_keys": list(self._context_cache.keys()),
            "oldest_entry": min(self._cache_timestamps.values()) if self._cache_timestamps else None,
            "newest_entry": max(self._cache_timestamps.values()) if self._cache_timestamps else None
        }