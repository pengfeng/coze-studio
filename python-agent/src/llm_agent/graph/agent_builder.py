"""Agent graph builder for ReAct execution flow optimization."""

from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field
from enum import Enum

from llm_agent.utils.exceptions import AgentError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class NodeType(Enum):
    """Types of nodes in the agent execution graph."""
    
    PERSONA_RENDER = "persona_render"
    KNOWLEDGE_RETRIEVAL = "knowledge_retrieval"
    TOOL_PRE_RETRIEVAL = "tool_pre_retrieval"
    PROMPT_ASSEMBLY = "prompt_assembly"
    LLM_EXECUTION = "llm_execution"
    TOOL_EXECUTION = "tool_execution"
    RESPONSE_FORMATTING = "response_formatting"
    SUGGESTION_GENERATION = "suggestion_generation"
    CONTEXT_MANAGEMENT = "context_management"


@dataclass
class AgentGraphNode:
    """Represents a node in the agent execution graph."""
    
    node_id: str
    node_type: NodeType
    dependencies: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)
    
    # Execution metadata
    priority: int = 0  # Higher priority executes first (when dependencies allow)
    timeout_seconds: Optional[int] = None
    retries: int = 0
    
    # Resource requirements
    cpu_intensive: bool = False
    memory_intensive: bool = False
    requires_network: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "dependencies": self.dependencies,
            "config": self.config,
            "priority": self.priority,
            "timeout_seconds": self.timeout_seconds,
            "retries": self.retries,
            "cpu_intensive": self.cpu_intensive,
            "memory_intensive": self.memory_intensive,
            "requires_network": self.requires_network
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentGraphNode":
        """Create from dictionary representation."""
        data = data.copy()
        data["node_type"] = NodeType(data["node_type"])
        return cls(**data)


class AgentBuilder:
    """Builds optimized execution graphs for ReAct agents."""
    
    def __init__(self):
        """Initialize agent builder."""
        self._node_templates = self._load_node_templates()
        
    def _load_node_templates(self) -> Dict[NodeType, Dict[str, Any]]:
        """Load default node templates."""
        return {
            NodeType.PERSONA_RENDER: {
                "priority": 100,
                "timeout_seconds": 5,
                "cpu_intensive": False,
                "memory_intensive": False,
                "requires_network": False
            },
            NodeType.KNOWLEDGE_RETRIEVAL: {
                "priority": 90,
                "timeout_seconds": 30,
                "cpu_intensive": False,
                "memory_intensive": True,
                "requires_network": True
            },
            NodeType.TOOL_PRE_RETRIEVAL: {
                "priority": 85,
                "timeout_seconds": 10,
                "cpu_intensive": True,
                "memory_intensive": False,
                "requires_network": False
            },
            NodeType.PROMPT_ASSEMBLY: {
                "priority": 80,
                "timeout_seconds": 10,
                "cpu_intensive": False,
                "memory_intensive": False,
                "requires_network": False
            },
            NodeType.LLM_EXECUTION: {
                "priority": 70,
                "timeout_seconds": 60,
                "cpu_intensive": False,
                "memory_intensive": True,
                "requires_network": True
            },
            NodeType.TOOL_EXECUTION: {
                "priority": 60,
                "timeout_seconds": 120,
                "cpu_intensive": True,
                "memory_intensive": False,
                "requires_network": True
            },
            NodeType.RESPONSE_FORMATTING: {
                "priority": 50,
                "timeout_seconds": 15,
                "cpu_intensive": False,
                "memory_intensive": False,
                "requires_network": False
            },
            NodeType.SUGGESTION_GENERATION: {
                "priority": 40,
                "timeout_seconds": 20,
                "cpu_intensive": True,
                "memory_intensive": False,
                "requires_network": False
            },
            NodeType.CONTEXT_MANAGEMENT: {
                "priority": 30,
                "timeout_seconds": 10,
                "cpu_intensive": False,
                "memory_intensive": True,
                "requires_network": False
            }
        }
    
    def create_node(
        self,
        node_id: str,
        node_type: NodeType,
        config: Optional[Dict[str, Any]] = None,
        dependencies: Optional[List[str]] = None,
        overrides: Optional[Dict[str, Any]] = None
    ) -> AgentGraphNode:
        """
        Create a graph node with default settings.
        
        Args:
            node_id: Unique identifier for the node
            node_type: Type of the node
            config: Node-specific configuration
            dependencies: List of dependency node IDs
            overrides: Override default node settings
            
        Returns:
            Configured AgentGraphNode
        """
        # Get template defaults
        template = self._node_templates.get(node_type, {})
        
        # Apply overrides
        node_config = {**template}
        if overrides:
            node_config.update(overrides)
        
        return AgentGraphNode(
            node_id=node_id,
            node_type=node_type,
            dependencies=dependencies or [],
            config=config or {},
            priority=node_config.get("priority", 0),
            timeout_seconds=node_config.get("timeout_seconds"),
            retries=node_config.get("retries", 0),
            cpu_intensive=node_config.get("cpu_intensive", False),
            memory_intensive=node_config.get("memory_intensive", False),
            requires_network=node_config.get("requires_network", False)
        )
    
    def build_standard_graph(
        self,
        agent_config: Dict[str, Any],
        tools: List[Dict[str, Any]],
        knowledge_sources: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, AgentGraphNode]:
        """
        Build a standard ReAct agent execution graph.
        
        Args:
            agent_config: Agent configuration
            tools: Available tools
            knowledge_sources: Optional knowledge sources
            
        Returns:
            Dictionary mapping node IDs to AgentGraphNode objects
        """
        nodes = {}
        
        # 1. Persona rendering (independent)
        nodes["persona"] = self.create_node(
            node_id="persona",
            node_type=NodeType.PERSONA_RENDER,
            config={
                "persona_template": agent_config.get("persona", ""),
                "system_prompts": agent_config.get("system_prompts", [])
            }
        )
        
        # 2. Knowledge retrieval (independent, if sources available)
        if knowledge_sources:
            nodes["knowledge"] = self.create_node(
                node_id="knowledge",
                node_type=NodeType.KNOWLEDGE_RETRIEVAL,
                config={
                    "sources": knowledge_sources,
                    "max_results": agent_config.get("knowledge_max_results", 10),
                    "similarity_threshold": agent_config.get("knowledge_threshold", 0.7)
                }
            )
        
        # 3. Tool pre-retrieval (independent)
        nodes["tool_filter"] = self.create_node(
            node_id="tool_filter",
            node_type=NodeType.TOOL_PRE_RETRIEVAL,
            config={
                "available_tools": tools,
                "max_tools": agent_config.get("max_tools", 20),
                "use_semantic_matching": agent_config.get("semantic_tool_matching", True)
            }
        )
        
        # 4. Prompt assembly (depends on persona, knowledge, tool_filter)
        prompt_dependencies = ["persona", "tool_filter"]
        if knowledge_sources:
            prompt_dependencies.append("knowledge")
        
        nodes["prompt"] = self.create_node(
            node_id="prompt",
            node_type=NodeType.PROMPT_ASSEMBLY,
            dependencies=prompt_dependencies,
            config={
                "template_format": agent_config.get("prompt_format", "react"),
                "include_examples": agent_config.get("include_examples", True)
            }
        )
        
        # 5. LLM execution (depends on prompt)
        nodes["llm"] = self.create_node(
            node_id="llm",
            node_type=NodeType.LLM_EXECUTION,
            dependencies=["prompt"],
            config={
                "model": agent_config.get("model", "gpt-4o-mini"),
                "temperature": agent_config.get("temperature", 0.1),
                "max_tokens": agent_config.get("max_tokens", 2000),
                "streaming": agent_config.get("streaming", True)
            }
        )
        
        # 6. Tool execution (depends on llm, conditional)
        nodes["tools"] = self.create_node(
            node_id="tools",
            node_type=NodeType.TOOL_EXECUTION,
            dependencies=["llm"],
            config={
                "parallel_execution": agent_config.get("parallel_tools", True),
                "max_concurrent": agent_config.get("max_concurrent_tools", 3),
                "timeout_per_tool": agent_config.get("tool_timeout", 30)
            }
        )
        
        # 7. Response formatting (depends on llm, tools)
        nodes["response"] = self.create_node(
            node_id="response",
            node_type=NodeType.RESPONSE_FORMATTING,
            dependencies=["llm", "tools"],
            config={
                "format": agent_config.get("response_format", "markdown"),
                "include_metadata": agent_config.get("include_metadata", False)
            }
        )
        
        # 8. Context management (depends on response)
        nodes["context"] = self.create_node(
            node_id="context",
            node_type=NodeType.CONTEXT_MANAGEMENT,
            dependencies=["response"],
            config={
                "max_context_length": agent_config.get("max_context_length", 8000),
                "compression_strategy": agent_config.get("compression_strategy", "sliding_window")
            }
        )
        
        # 9. Suggestion generation (optional, depends on response)
        if agent_config.get("generate_suggestions", False):
            nodes["suggestions"] = self.create_node(
                node_id="suggestions",
                node_type=NodeType.SUGGESTION_GENERATION,
                dependencies=["response"],
                config={
                    "max_suggestions": agent_config.get("max_suggestions", 3),
                    "suggestion_types": agent_config.get("suggestion_types", ["follow_up", "clarification"])
                }
            )
        
        logger.info(f"Built standard agent graph with {len(nodes)} nodes")
        return nodes
    
    def build_custom_graph(
        self,
        node_definitions: List[Dict[str, Any]]
    ) -> Dict[str, AgentGraphNode]:
        """
        Build a custom execution graph from node definitions.
        
        Args:
            node_definitions: List of node definition dictionaries
            
        Returns:
            Dictionary mapping node IDs to AgentGraphNode objects
        """
        nodes = {}
        
        for node_def in node_definitions:
            try:
                node_type = NodeType(node_def["node_type"])
                
                node = self.create_node(
                    node_id=node_def["node_id"],
                    node_type=node_type,
                    config=node_def.get("config", {}),
                    dependencies=node_def.get("dependencies", []),
                    overrides=node_def.get("overrides", {})
                )
                
                nodes[node.node_id] = node
                
            except Exception as e:
                logger.error(f"Error creating node {node_def.get('node_id', 'unknown')}: {e}")
                raise AgentError(f"Failed to create node: {e}", cause=e)
        
        # Validate dependencies
        self._validate_dependencies(nodes)
        
        logger.info(f"Built custom agent graph with {len(nodes)} nodes")
        return nodes
    
    def _validate_dependencies(self, nodes: Dict[str, AgentGraphNode]) -> None:
        """Validate that all dependencies exist and there are no cycles."""
        # Check that all dependencies exist
        for node in nodes.values():
            for dep_id in node.dependencies:
                if dep_id not in nodes:
                    raise AgentError(f"Node {node.node_id} depends on non-existent node {dep_id}")
        
        # Check for cycles using DFS
        visited = set()
        rec_stack = set()
        
        def has_cycle(node_id: str) -> bool:
            if node_id in rec_stack:
                return True
            if node_id in visited:
                return False
            
            visited.add(node_id)
            rec_stack.add(node_id)
            
            node = nodes[node_id]
            for dep_id in node.dependencies:
                if has_cycle(dep_id):
                    return True
            
            rec_stack.remove(node_id)
            return False
        
        for node_id in nodes:
            if node_id not in visited:
                if has_cycle(node_id):
                    raise AgentError(f"Cycle detected in dependency graph involving node {node_id}")
    
    def optimize_graph(
        self,
        nodes: Dict[str, AgentGraphNode],
        optimization_goals: Optional[List[str]] = None
    ) -> Dict[str, AgentGraphNode]:
        """
        Optimize the execution graph for performance.
        
        Args:
            nodes: Current graph nodes
            optimization_goals: List of optimization goals ("speed", "memory", "cost")
            
        Returns:
            Optimized graph nodes
        """
        goals = optimization_goals or ["speed"]
        optimized_nodes = {node_id: node for node_id, node in nodes.items()}
        
        if "speed" in goals:
            optimized_nodes = self._optimize_for_speed(optimized_nodes)
        
        if "memory" in goals:
            optimized_nodes = self._optimize_for_memory(optimized_nodes)
        
        if "cost" in goals:
            optimized_nodes = self._optimize_for_cost(optimized_nodes)
        
        logger.info(f"Optimized graph for goals: {goals}")
        return optimized_nodes
    
    def _optimize_for_speed(self, nodes: Dict[str, AgentGraphNode]) -> Dict[str, AgentGraphNode]:
        """Optimize graph for execution speed."""
        # Increase priority for parallel-executable nodes
        for node in nodes.values():
            if not node.dependencies:  # Independent nodes can start immediately
                node.priority += 10
            
            # Reduce timeouts for non-critical operations
            if node.node_type in [NodeType.PERSONA_RENDER, NodeType.PROMPT_ASSEMBLY]:
                node.timeout_seconds = min(node.timeout_seconds or 30, 5)
        
        return nodes
    
    def _optimize_for_memory(self, nodes: Dict[str, AgentGraphNode]) -> Dict[str, AgentGraphNode]:
        """Optimize graph for memory usage."""
        # Serialize memory-intensive operations
        memory_nodes = [node for node in nodes.values() if node.memory_intensive]
        
        for i, node in enumerate(memory_nodes[1:], 1):
            # Make each memory-intensive node depend on the previous one
            prev_node = memory_nodes[i-1]
            if prev_node.node_id not in node.dependencies:
                node.dependencies.append(prev_node.node_id)
        
        return nodes
    
    def _optimize_for_cost(self, nodes: Dict[str, AgentGraphNode]) -> Dict[str, AgentGraphNode]:
        """Optimize graph for cost efficiency."""
        # Reduce resource usage for expensive operations
        for node in nodes.values():
            if node.node_type == NodeType.LLM_EXECUTION:
                # Use smaller context windows
                if "max_tokens" in node.config:
                    node.config["max_tokens"] = min(node.config["max_tokens"], 1000)
            
            elif node.node_type == NodeType.KNOWLEDGE_RETRIEVAL:
                # Reduce knowledge retrieval results
                if "max_results" in node.config:
                    node.config["max_results"] = min(node.config["max_results"], 5)
        
        return nodes


def build_agent_graph(
    agent_config: Dict[str, Any],
    tools: List[Dict[str, Any]],
    knowledge_sources: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, AgentGraphNode]:
    """
    Create execution flow graph for ReAct agent pattern.
    
    Builds the execution nodes for persona rendering, knowledge retrieval,
    tool pre-retrieval, prompt template assembly, LLM execution, and
    suggestion generation following the Eino framework pattern.
    
    Args:
        agent_config: Agent configuration containing persona, prompts, model settings
        tools: List of available tools with their schemas and configurations
        knowledge_sources: Optional list of knowledge base configurations for RAG
        
    Returns:
        Dictionary mapping node IDs to AgentGraphNode objects representing
        the execution flow graph
        
    Raises:
        ValueError: If agent_config is missing required fields
        TypeError: If tools list contains invalid tool definitions
    """
    try:
        # Validate inputs
        if not isinstance(agent_config, dict):
            raise TypeError("agent_config must be a dictionary")
        
        if not isinstance(tools, list):
            raise TypeError("tools must be a list")
        
        # Check required config fields
        required_fields = ["model"]
        missing_fields = [field for field in required_fields if field not in agent_config]
        if missing_fields:
            raise ValueError(f"agent_config missing required fields: {missing_fields}")
        
        # Validate tools
        for i, tool in enumerate(tools):
            if not isinstance(tool, dict):
                raise TypeError(f"Tool at index {i} must be a dictionary")
            if "name" not in tool:
                raise TypeError(f"Tool at index {i} missing 'name' field")
        
        # Build graph
        builder = AgentBuilder()
        graph = builder.build_standard_graph(
            agent_config=agent_config,
            tools=tools,
            knowledge_sources=knowledge_sources
        )
        
        # Apply optimizations if specified
        optimization_goals = agent_config.get("optimization_goals", ["speed"])
        optimized_graph = builder.optimize_graph(graph, optimization_goals)
        
        logger.info(f"Built agent graph with {len(optimized_graph)} nodes")
        return optimized_graph
        
    except Exception as e:
        logger.error(f"Failed to build agent graph: {e}")
        raise AgentError(f"Graph building failed: {e}", cause=e)