"""Base tool interface for the agent tool system."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from llm_agent.utils.exceptions import ToolError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class BaseTool(ABC):
    """
    Base class for agent tools.
    
    Provides the interface that all tools must implement for
    integration with the agent system.
    """
    
    def __init__(self, name: str, description: str) -> None:
        """
        Initialize base tool.
        
        Args:
            name: Tool name for identification
            description: Human-readable tool description
        """
        self.name = name
        self.description = description
        
        logger.debug(f"Initialized tool: {name}")
    
    @abstractmethod
    async def execute(self, **kwargs: Any) -> Dict[str, Any]:
        """
        Execute the tool with given parameters.
        
        Args:
            **kwargs: Tool parameters
            
        Returns:
            Dictionary with execution results
            
        Raises:
            ToolError: If tool execution fails
        """
        pass
    
    @abstractmethod
    def get_schema(self) -> Dict[str, Any]:
        """
        Get the tool's parameter schema.
        
        Returns:
            JSON schema dictionary describing tool parameters
        """
        pass
    
    def validate_parameters(self, parameters: Dict[str, Any]) -> bool:
        """
        Validate tool parameters against schema.
        
        Args:
            parameters: Parameters to validate
            
        Returns:
            True if valid, False otherwise
        """
        try:
            schema = self.get_schema()
            required_params = schema.get("required", [])
            
            # Check required parameters
            for param in required_params:
                if param not in parameters:
                    logger.warning(f"Missing required parameter: {param}")
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to validate parameters: {e}")
            return False
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get tool information.
        
        Returns:
            Dictionary with tool metadata
        """
        return {
            "name": self.name,
            "description": self.description,
            "schema": self.get_schema()
        }
    
    async def safe_execute(self, **kwargs: Any) -> Dict[str, Any]:
        """
        Execute tool with error handling.
        
        Args:
            **kwargs: Tool parameters
            
        Returns:
            Execution result with success/error information
        """
        try:
            # Validate parameters
            if not self.validate_parameters(kwargs):
                return {
                    "success": False,
                    "error": "Invalid parameters",
                    "content": ""
                }
            
            # Execute tool
            result = await self.execute(**kwargs)
            
            # Ensure result has required fields
            if not isinstance(result, dict):
                result = {"content": str(result)}
            
            result.setdefault("success", True)
            result.setdefault("content", "")
            
            return result
            
        except Exception as e:
            logger.error(f"Tool execution failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "content": ""
            }
    
    def __str__(self) -> str:
        """String representation of the tool."""
        return f"{self.__class__.__name__}(name={self.name})"