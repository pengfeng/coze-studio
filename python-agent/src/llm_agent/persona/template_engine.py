"""Template engine for persona and prompt rendering."""

import re
from typing import Dict, Any, List, Optional, Set
from datetime import datetime

from llm_agent.utils.exceptions import TemplateError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class TemplateEngine:
    """Template engine supporting multiple template formats."""
    
    def __init__(self):
        """Initialize template engine."""
        self._jinja2_available = self._check_jinja2_availability()
        
    def _check_jinja2_availability(self) -> bool:
        """Check if Jinja2 is available."""
        try:
            import jinja2
            return True
        except ImportError:
            logger.warning("Jinja2 not available, using simple template engine")
            return False
    
    def render(
        self,
        template: str,
        context: Dict[str, Any],
        engine_config: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Render template with context variables.
        
        Args:
            template: Template string
            context: Context variables for rendering
            engine_config: Engine configuration options
            
        Returns:
            Rendered template string
            
        Raises:
            TemplateError: If template rendering fails
        """
        config = engine_config or {}
        engine_type = config.get("engine_type", "auto")
        
        try:
            if engine_type == "jinja2" or (engine_type == "auto" and self._jinja2_available):
                return self._render_jinja2(template, context, config)
            else:
                return self._render_simple(template, context, config)
                
        except Exception as e:
            if config.get("strict_mode", False):
                raise TemplateError(f"Template rendering failed: {e}", cause=e)
            else:
                # Fallback to simple rendering
                logger.warning(f"Template rendering failed, using simple fallback: {e}")
                return self._render_simple(template, context, {})
    
    def _render_jinja2(
        self,
        template: str,
        context: Dict[str, Any],
        config: Dict[str, Any]
    ) -> str:
        """Render template using Jinja2."""
        try:
            import jinja2
            
            # Configure Jinja2 environment
            env_config = {
                "undefined": jinja2.StrictUndefined if config.get("strict_mode", False) else jinja2.Undefined,
                "trim_blocks": config.get("trim_blocks", True),
                "lstrip_blocks": config.get("lstrip_blocks", True),
                "autoescape": config.get("autoescape", False)
            }
            
            env = jinja2.Environment(**env_config)
            
            # Add custom filters if configured
            custom_filters = config.get("custom_filters", {})
            for filter_name, filter_func in custom_filters.items():
                env.filters[filter_name] = filter_func
            
            # Add built-in filters
            env.filters.update(self._get_builtin_filters())
            
            # Render template
            jinja_template = env.from_string(template)
            rendered = jinja_template.render(**context)
            
            return rendered
            
        except Exception as e:
            raise TemplateError(f"Jinja2 rendering failed: {e}", cause=e)
    
    def _render_simple(
        self,
        template: str,
        context: Dict[str, Any],
        config: Dict[str, Any]
    ) -> str:
        """Render template using simple string substitution."""
        try:
            rendered = template
            strict_mode = config.get("strict_mode", False)
            
            # Find all template variables
            variables = self._find_template_variables(template)
            
            # Replace variables
            for var_name in variables:
                var_patterns = [
                    f"{{{{{var_name}}}}}",  # {{variable}}
                    f"{{{{ {var_name} }}}}",  # {{ variable }}
                    f"${{{var_name}}}",  # ${variable}
                    f"$({var_name})"  # $(variable)
                ]
                
                # Get variable value
                if var_name in context:
                    value = self._format_value(context[var_name], config)
                elif strict_mode:
                    raise TemplateError(f"Missing required variable: {var_name}")
                else:
                    value = f"[{var_name}]"  # Placeholder for missing variables
                
                # Replace all patterns
                for pattern in var_patterns:
                    rendered = rendered.replace(pattern, str(value))
            
            # Process conditional blocks (simple if/endif)
            rendered = self._process_conditionals(rendered, context)
            
            return rendered
            
        except Exception as e:
            raise TemplateError(f"Simple template rendering failed: {e}", cause=e)
    
    def _find_template_variables(self, template: str) -> Set[str]:
        """Find all template variables in the template."""
        variables = set()
        
        # Jinja2-style variables: {{ variable }}
        jinja_pattern = r'\{\{\s*(\w+)\s*\}\}'
        variables.update(re.findall(jinja_pattern, template))
        
        # Shell-style variables: ${variable} or $(variable)
        shell_patterns = [
            r'\$\{(\w+)\}',
            r'\$\((\w+)\)'
        ]
        
        for pattern in shell_patterns:
            variables.update(re.findall(pattern, template))
        
        return variables
    
    def _format_value(self, value: Any, config: Dict[str, Any]) -> str:
        """Format a value for template insertion."""
        if value is None:
            return config.get("null_value", "")
        
        if isinstance(value, bool):
            return "true" if value else "false"
        
        if isinstance(value, (int, float)):
            return str(value)
        
        if isinstance(value, datetime):
            date_format = config.get("date_format", "%Y-%m-%d %H:%M:%S")
            return value.strftime(date_format)
        
        if isinstance(value, (list, tuple)):
            separator = config.get("list_separator", ", ")
            return separator.join(str(item) for item in value)
        
        if isinstance(value, dict):
            # Convert dict to key=value pairs
            pairs = [f"{k}={v}" for k, v in value.items()]
            return ", ".join(pairs)
        
        return str(value)
    
    def _process_conditionals(
        self,
        template: str,
        context: Dict[str, Any]
    ) -> str:
        """Process simple conditional blocks."""
        # Simple if/endif processing
        # Format: {% if variable %}content{% endif %}
        conditional_pattern = r'\{%\s*if\s+(\w+)\s*%\}(.*?)\{%\s*endif\s*%\}'
        
        def replace_conditional(match):
            var_name = match.group(1)
            content = match.group(2)
            
            # Check if variable exists and is truthy
            if var_name in context and context[var_name]:
                return content
            else:
                return ""
        
        return re.sub(conditional_pattern, replace_conditional, template, flags=re.DOTALL)
    
    def _get_builtin_filters(self) -> Dict[str, Any]:
        """Get built-in template filters."""
        return {
            "upper": lambda x: str(x).upper(),
            "lower": lambda x: str(x).lower(),
            "title": lambda x: str(x).title(),
            "length": lambda x: len(x) if hasattr(x, '__len__') else 0,
            "default": lambda x, default="": x if x else default,
            "trim": lambda x: str(x).strip(),
            "truncate": lambda x, length=100: str(x)[:length] + "..." if len(str(x)) > length else str(x),
            "join": lambda x, separator=", ": separator.join(str(item) for item in x) if hasattr(x, '__iter__') else str(x),
            "first": lambda x: x[0] if x and hasattr(x, '__getitem__') else "",
            "last": lambda x: x[-1] if x and hasattr(x, '__getitem__') else ""
        }
    
    def validate_template(
        self,
        template: str,
        required_variables: List[str]
    ) -> Dict[str, Any]:
        """
        Validate a template.
        
        Args:
            template: Template to validate
            required_variables: List of required variable names
            
        Returns:
            Validation result with issues and suggestions
        """
        issues = []
        suggestions = []
        
        try:
            # Find all variables in template
            template_variables = self._find_template_variables(template)
            
            # Check for missing required variables
            missing_required = set(required_variables) - template_variables
            if missing_required:
                issues.append(f"Missing required variables: {', '.join(missing_required)}")
            
            # Check for unused variables
            unused_variables = template_variables - set(required_variables)
            if unused_variables:
                suggestions.append(f"Template uses additional variables: {', '.join(unused_variables)}")
            
            # Check template syntax (basic)
            if self._jinja2_available:
                try:
                    import jinja2
                    env = jinja2.Environment()
                    env.from_string(template)
                except jinja2.TemplateSyntaxError as e:
                    issues.append(f"Template syntax error: {e}")
            
            # Check for unmatched braces
            open_braces = template.count("{{")
            close_braces = template.count("}}")
            if open_braces != close_braces:
                issues.append("Unmatched template braces")
            
            # Check for common issues
            if "{{" in template and not template_variables:
                issues.append("Template appears to have variables but none were detected")
            
            return {
                "valid": len(issues) == 0,
                "issues": issues,
                "suggestions": suggestions,
                "template_variables": list(template_variables),
                "required_variables": required_variables,
                "missing_required": list(missing_required),
                "unused_variables": list(unused_variables)
            }
            
        except Exception as e:
            return {
                "valid": False,
                "issues": [f"Validation error: {e}"],
                "suggestions": [],
                "template_variables": [],
                "required_variables": required_variables
            }
    
    def get_template_variables(self, template: str) -> List[str]:
        """
        Extract variables used in a template.
        
        Args:
            template: Template to analyze
            
        Returns:
            List of variable names
        """
        return list(self._find_template_variables(template))
    
    def precompile_template(self, template: str) -> Any:
        """
        Precompile template for faster rendering.
        
        Args:
            template: Template to precompile
            
        Returns:
            Compiled template object
        """
        if self._jinja2_available:
            try:
                import jinja2
                env = jinja2.Environment()
                return env.from_string(template)
            except Exception as e:
                logger.warning(f"Failed to precompile template: {e}")
        
        # For simple engine, just return the template string
        return template
    
    def render_precompiled(
        self,
        compiled_template: Any,
        context: Dict[str, Any]
    ) -> str:
        """
        Render a precompiled template.
        
        Args:
            compiled_template: Precompiled template object
            context: Context variables
            
        Returns:
            Rendered template string
        """
        try:
            if hasattr(compiled_template, 'render'):
                # Jinja2 template
                return compiled_template.render(**context)
            else:
                # Simple template (string)
                return self._render_simple(compiled_template, context, {})
                
        except Exception as e:
            raise TemplateError(f"Failed to render precompiled template: {e}", cause=e)