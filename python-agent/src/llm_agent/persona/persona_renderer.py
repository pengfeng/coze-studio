"""Persona rendering for dynamic agent behavior customization."""

from typing import Dict, Any, Optional, List
from datetime import datetime

from llm_agent.persona.template_engine import TemplateEngine
from llm_agent.persona.context_injector import ContextInjector
from llm_agent.utils.exceptions import TemplateError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class PersonaRenderer:
    """Renders agent personas with dynamic context injection."""
    
    def __init__(self):
        """Initialize persona renderer."""
        self.template_engine = TemplateEngine()
        self.context_injector = ContextInjector()
        
    def render(
        self,
        persona_template: str,
        user_input: Dict[str, Any],
        context_variables: Optional[Dict[str, Any]] = None,
        persona_config: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Render persona template with dynamic context.
        
        Args:
            persona_template: Template string for the persona
            user_input: User's current input and metadata
            context_variables: Additional context variables
            persona_config: Persona configuration options
            
        Returns:
            Rendered persona string
            
        Raises:
            TemplateError: If template rendering fails
        """
        try:
            config = persona_config or {}
            
            # Prepare rendering context
            rendering_context = self._prepare_context(
                user_input=user_input,
                context_variables=context_variables or {},
                persona_config=config
            )
            
            # Inject dynamic context if enabled
            if config.get("enable_context_injection", True):
                enhanced_context = self.context_injector.inject_context(
                    base_context=rendering_context,
                    user_input=user_input,
                    injection_config=config.get("context_injection", {})
                )
                rendering_context.update(enhanced_context)
            
            # Render the template
            rendered_persona = self.template_engine.render(
                template=persona_template,
                context=rendering_context,
                engine_config=config.get("template_engine", {})
            )
            
            # Post-process if needed
            if config.get("enable_post_processing", False):
                rendered_persona = self._post_process_persona(
                    rendered_persona,
                    config.get("post_processing", {})
                )
            
            logger.debug(f"Rendered persona: {len(rendered_persona)} characters")
            return rendered_persona
            
        except Exception as e:
            raise TemplateError(f"Failed to render persona: {e}", cause=e)
    
    def _prepare_context(
        self,
        user_input: Dict[str, Any],
        context_variables: Dict[str, Any],
        persona_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare the base rendering context."""
        # Start with current timestamp
        base_context = {
            "current_time": datetime.utcnow().isoformat(),
            "current_date": datetime.utcnow().strftime("%Y-%m-%d"),
            "current_datetime": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        }
        
        # Add user input data
        base_context.update({
            "user_query": user_input.get("query", ""),
            "user_id": user_input.get("user_id"),
            "session_id": user_input.get("session_id"),
            "user_name": user_input.get("user_name", "User"),
            "user_preferences": user_input.get("preferences", {}),
            "conversation_context": user_input.get("conversation_context", {})
        })
        
        # Add custom context variables
        base_context.update(context_variables)
        
        # Add persona-specific variables
        persona_vars = persona_config.get("variables", {})
        base_context.update(persona_vars)
        
        return base_context
    
    def _post_process_persona(
        self,
        rendered_persona: str,
        post_config: Dict[str, Any]
    ) -> str:
        """Post-process the rendered persona."""
        result = rendered_persona
        
        # Trim whitespace
        if post_config.get("trim_whitespace", True):
            result = result.strip()
        
        # Remove extra blank lines
        if post_config.get("remove_extra_newlines", True):
            import re
            result = re.sub(r'\n\s*\n\s*\n', '\n\n', result)
        
        # Apply length limits
        max_length = post_config.get("max_length")
        if max_length and len(result) > max_length:
            result = result[:max_length].rsplit('\n', 1)[0]  # Cut at line boundary
            if post_config.get("add_truncation_notice", True):
                result += "\n[Content truncated...]"
        
        # Apply custom transformations
        transformations = post_config.get("transformations", [])
        for transform in transformations:
            if transform["type"] == "replace":
                result = result.replace(transform["old"], transform["new"])
            elif transform["type"] == "regex":
                import re
                result = re.sub(transform["pattern"], transform["replacement"], result)
        
        return result
    
    def render_multi_persona(
        self,
        persona_templates: List[Dict[str, Any]],
        user_input: Dict[str, Any],
        context_variables: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, str]]:
        """
        Render multiple personas for comparison or selection.
        
        Args:
            persona_templates: List of persona template configurations
            user_input: User's current input
            context_variables: Additional context variables
            
        Returns:
            List of rendered personas with metadata
        """
        rendered_personas = []
        
        for i, template_config in enumerate(persona_templates):
            try:
                template = template_config.get("template", "")
                config = template_config.get("config", {})
                name = template_config.get("name", f"persona_{i}")
                
                rendered = self.render(
                    persona_template=template,
                    user_input=user_input,
                    context_variables=context_variables,
                    persona_config=config
                )
                
                rendered_personas.append({
                    "name": name,
                    "persona": rendered,
                    "config": config,
                    "length": len(rendered)
                })
                
            except Exception as e:
                logger.error(f"Failed to render persona {i}: {e}")
                rendered_personas.append({
                    "name": template_config.get("name", f"persona_{i}"),
                    "persona": "",
                    "error": str(e),
                    "config": template_config.get("config", {})
                })
        
        return rendered_personas
    
    def validate_template(
        self,
        persona_template: str,
        required_variables: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Validate a persona template.
        
        Args:
            persona_template: Template to validate
            required_variables: Optional list of required variables
            
        Returns:
            Validation result with issues and suggestions
        """
        return self.template_engine.validate_template(
            template=persona_template,
            required_variables=required_variables or []
        )
    
    def get_template_variables(self, persona_template: str) -> List[str]:
        """
        Extract variables used in a template.
        
        Args:
            persona_template: Template to analyze
            
        Returns:
            List of variable names used in the template
        """
        return self.template_engine.get_template_variables(persona_template)
    
    def create_persona_from_config(
        self,
        persona_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create a complete persona configuration.
        
        Args:
            persona_config: Base persona configuration
            
        Returns:
            Complete persona configuration with defaults
        """
        default_config = {
            "name": "default_persona",
            "description": "A helpful AI assistant",
            "template": "You are a helpful AI assistant named {{assistant_name}}.",
            "variables": {
                "assistant_name": "Assistant"
            },
            "config": {
                "enable_context_injection": True,
                "enable_post_processing": True,
                "template_engine": {
                    "engine_type": "jinja2",
                    "strict_mode": False
                },
                "context_injection": {
                    "inject_time": True,
                    "inject_user_info": True,
                    "inject_conversation_stats": True
                },
                "post_processing": {
                    "trim_whitespace": True,
                    "remove_extra_newlines": True,
                    "max_length": 2000
                }
            }
        }
        
        # Merge with provided config
        result = default_config.copy()
        
        def deep_merge(target: Dict[str, Any], source: Dict[str, Any]) -> None:
            for key, value in source.items():
                if key in target and isinstance(target[key], dict) and isinstance(value, dict):
                    deep_merge(target[key], value)
                else:
                    target[key] = value
        
        deep_merge(result, persona_config)
        
        return result


def render_persona(
    persona_template: str,
    user_input: Dict[str, Any],
    context_variables: Optional[Dict[str, Any]] = None
) -> str:
    """
    Process agent persona and prompt templates with dynamic context.
    
    Renders the agent's persona prompt by substituting template variables
    with user input and context data, following Jinja2-style templating.
    
    Args:
        persona_template: Template string containing the agent's personality and instructions
        user_input: User's current input containing query and metadata
        context_variables: Optional additional variables for template rendering
        
    Returns:
        Rendered persona string ready for LLM consumption
        
    Raises:
        TemplateError: If template contains invalid syntax
        KeyError: If required template variables are missing
    """
    try:
        renderer = PersonaRenderer()
        
        # Render with default configuration
        rendered = renderer.render(
            persona_template=persona_template,
            user_input=user_input,
            context_variables=context_variables
        )
        
        logger.debug(f"Rendered persona template: {len(rendered)} characters")
        return rendered
        
    except Exception as e:
        logger.error(f"Persona rendering failed: {e}")
        
        # Fallback: return template with basic substitutions
        fallback_context = {
            "user_query": user_input.get("query", ""),
            "user_name": user_input.get("user_name", "User"),
            "current_time": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        }
        
        # Simple string replacement for critical variables
        fallback_result = persona_template
        for key, value in fallback_context.items():
            fallback_result = fallback_result.replace(f"{{{{{key}}}}}", str(value))
            fallback_result = fallback_result.replace(f"{{{{ {key} }}}}", str(value))
        
        logger.warning(f"Used fallback persona rendering due to error: {e}")
        return fallback_result