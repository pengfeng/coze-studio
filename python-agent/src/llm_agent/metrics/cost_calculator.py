"""Cost calculation for LLM and tool usage."""

from typing import Dict, Optional, Any
from dataclasses import dataclass

from llm_agent.utils.exceptions import PricingError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ModelPricing:
    """Pricing configuration for a model."""
    
    input_cost_per_1k: float  # Cost per 1K input tokens
    output_cost_per_1k: float  # Cost per 1K output tokens
    cached_cost_per_1k: Optional[float] = None  # Cost per 1K cached tokens
    min_charge: float = 0.0  # Minimum charge per request
    
    def calculate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0
    ) -> float:
        """Calculate cost for token usage."""
        input_cost = (input_tokens / 1000) * self.input_cost_per_1k
        output_cost = (output_tokens / 1000) * self.output_cost_per_1k
        
        cached_cost = 0.0
        if cached_tokens > 0 and self.cached_cost_per_1k is not None:
            cached_cost = (cached_tokens / 1000) * self.cached_cost_per_1k
        
        total_cost = input_cost + output_cost + cached_cost
        return max(total_cost, self.min_charge)


class CostCalculator:
    """Calculates costs for model usage and tool executions."""
    
    def __init__(self, pricing_config: Optional[Dict[str, float]] = None):
        """
        Initialize cost calculator.
        
        Args:
            pricing_config: Custom pricing configuration
        """
        self.pricing_models = self._load_default_pricing()
        
        if pricing_config:
            self._update_pricing(pricing_config)
    
    def _load_default_pricing(self) -> Dict[str, ModelPricing]:
        """Load default model pricing."""
        return {
            # OpenAI GPT-4 models
            "gpt-4": ModelPricing(
                input_cost_per_1k=0.03,
                output_cost_per_1k=0.06
            ),
            "gpt-4-turbo": ModelPricing(
                input_cost_per_1k=0.01,
                output_cost_per_1k=0.03
            ),
            "gpt-4o": ModelPricing(
                input_cost_per_1k=0.005,
                output_cost_per_1k=0.015
            ),
            "gpt-4o-mini": ModelPricing(
                input_cost_per_1k=0.00015,
                output_cost_per_1k=0.0006
            ),
            
            # OpenAI GPT-3.5 models
            "gpt-3.5-turbo": ModelPricing(
                input_cost_per_1k=0.0015,
                output_cost_per_1k=0.002
            ),
            
            # Claude models
            "claude-3-opus": ModelPricing(
                input_cost_per_1k=0.015,
                output_cost_per_1k=0.075
            ),
            "claude-3-sonnet": ModelPricing(
                input_cost_per_1k=0.003,
                output_cost_per_1k=0.015
            ),
            "claude-3-haiku": ModelPricing(
                input_cost_per_1k=0.00025,
                output_cost_per_1k=0.00125
            ),
            
            # Generic/fallback pricing
            "unknown": ModelPricing(
                input_cost_per_1k=0.001,
                output_cost_per_1k=0.002
            )
        }
    
    def _update_pricing(self, pricing_config: Dict[str, float]) -> None:
        """Update pricing with custom configuration."""
        try:
            for model_key, config in pricing_config.items():
                if isinstance(config, dict):
                    # Full model configuration
                    self.pricing_models[model_key] = ModelPricing(
                        input_cost_per_1k=config.get("input_cost_per_1k", 0.001),
                        output_cost_per_1k=config.get("output_cost_per_1k", 0.002),
                        cached_cost_per_1k=config.get("cached_cost_per_1k"),
                        min_charge=config.get("min_charge", 0.0)
                    )
                elif isinstance(config, (int, float)):
                    # Simple cost per token
                    self.pricing_models[model_key] = ModelPricing(
                        input_cost_per_1k=config,
                        output_cost_per_1k=config
                    )
                
        except Exception as e:
            raise PricingError(f"Invalid pricing configuration: {e}", cause=e)
    
    def calculate_model_cost(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0
    ) -> float:
        """
        Calculate cost for a model API call.
        
        Args:
            model_name: Name of the model used
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens  
            cached_tokens: Number of cached tokens (if supported)
            
        Returns:
            Cost in USD
        """
        try:
            # Normalize model name for lookup
            normalized_name = self._normalize_model_name(model_name)
            
            # Get pricing model
            pricing = self.pricing_models.get(
                normalized_name,
                self.pricing_models["unknown"]
            )
            
            cost = pricing.calculate_cost(input_tokens, output_tokens, cached_tokens)
            
            logger.debug(f"Calculated cost for {model_name}: "
                        f"{input_tokens}+{output_tokens} tokens = ${cost:.6f}")
            
            return cost
            
        except Exception as e:
            logger.warning(f"Error calculating model cost: {e}")
            # Fallback to simple calculation
            return (input_tokens + output_tokens) * 0.001 / 1000
    
    def _normalize_model_name(self, model_name: str) -> str:
        """Normalize model name for pricing lookup."""
        model_name = model_name.lower().strip()
        
        # Handle version suffixes and variations
        if model_name.startswith("gpt-4o-mini"):
            return "gpt-4o-mini"
        elif model_name.startswith("gpt-4o"):
            return "gpt-4o"
        elif model_name.startswith("gpt-4-turbo"):
            return "gpt-4-turbo"
        elif model_name.startswith("gpt-4"):
            return "gpt-4"
        elif model_name.startswith("gpt-3.5"):
            return "gpt-3.5-turbo"
        elif "claude-3-opus" in model_name:
            return "claude-3-opus"
        elif "claude-3-sonnet" in model_name:
            return "claude-3-sonnet"
        elif "claude-3-haiku" in model_name:
            return "claude-3-haiku"
        
        return model_name
    
    def calculate_tool_cost(
        self,
        tool_name: str,
        execution_time_ms: int,
        api_calls: int = 0,
        data_transferred_bytes: int = 0
    ) -> float:
        """
        Calculate cost for tool execution.
        
        Args:
            tool_name: Name of the tool
            execution_time_ms: Execution time in milliseconds
            api_calls: Number of API calls made
            data_transferred_bytes: Bytes of data transferred
            
        Returns:
            Estimated cost in USD
        """
        # Basic tool cost estimation
        # This is a simplified model - real pricing would depend on specific tools
        
        base_cost = 0.0001  # Base cost per tool execution
        time_cost = (execution_time_ms / 1000) * 0.00001  # Cost per second
        api_cost = api_calls * 0.001  # Cost per API call
        data_cost = (data_transferred_bytes / 1024 / 1024) * 0.01  # Cost per MB
        
        total_cost = base_cost + time_cost + api_cost + data_cost
        
        logger.debug(f"Calculated tool cost for {tool_name}: ${total_cost:.6f}")
        return total_cost
    
    def estimate_session_cost(
        self,
        model_calls: list,
        tool_executions: list
    ) -> Dict[str, float]:
        """
        Estimate total cost for a session.
        
        Args:
            model_calls: List of model call data
            tool_executions: List of tool execution data
            
        Returns:
            Dictionary with cost breakdown
        """
        model_cost = 0.0
        tool_cost = 0.0
        
        # Calculate model costs
        for call in model_calls:
            model_cost += self.calculate_model_cost(
                model_name=call.get("model", "unknown"),
                input_tokens=call.get("input_tokens", 0),
                output_tokens=call.get("output_tokens", 0),
                cached_tokens=call.get("cached_tokens", 0)
            )
        
        # Calculate tool costs
        for execution in tool_executions:
            tool_cost += self.calculate_tool_cost(
                tool_name=execution.get("tool_name", "unknown"),
                execution_time_ms=execution.get("execution_time_ms", 0),
                api_calls=execution.get("api_calls", 0),
                data_transferred_bytes=execution.get("data_transferred_bytes", 0)
            )
        
        total_cost = model_cost + tool_cost
        
        return {
            "model_cost": model_cost,
            "tool_cost": tool_cost,
            "total_cost": total_cost,
            "model_calls_count": len(model_calls),
            "tool_executions_count": len(tool_executions)
        }
    
    def get_pricing_info(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Get pricing information for models."""
        if model_name:
            normalized_name = self._normalize_model_name(model_name)
            pricing = self.pricing_models.get(
                normalized_name,
                self.pricing_models["unknown"]
            )
            
            return {
                "model": model_name,
                "normalized_name": normalized_name,
                "input_cost_per_1k": pricing.input_cost_per_1k,
                "output_cost_per_1k": pricing.output_cost_per_1k,
                "cached_cost_per_1k": pricing.cached_cost_per_1k,
                "min_charge": pricing.min_charge
            }
        else:
            return {
                model: {
                    "input_cost_per_1k": pricing.input_cost_per_1k,
                    "output_cost_per_1k": pricing.output_cost_per_1k,
                    "cached_cost_per_1k": pricing.cached_cost_per_1k,
                    "min_charge": pricing.min_charge
                }
                for model, pricing in self.pricing_models.items()
            }