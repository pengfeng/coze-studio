"""Persona and prompt templating for dynamic agent behavior."""

from llm_agent.persona.persona_renderer import PersonaRenderer, render_persona
from llm_agent.persona.template_engine import TemplateEngine
from llm_agent.persona.context_injector import ContextInjector

__all__ = [
    "PersonaRenderer",
    "render_persona", 
    "TemplateEngine",
    "ContextInjector"
]