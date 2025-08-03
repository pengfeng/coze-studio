"""Execution graph for managing agent workflow execution."""

import asyncio
from typing import Dict, Any, List, Optional, Set, AsyncGenerator
from datetime import datetime
from enum import Enum

from llm_agent.graph.agent_builder import AgentGraphNode, NodeType
from llm_agent.graph.node_scheduler import NodeScheduler
from llm_agent.graph.dependency_resolver import DependencyResolver
from llm_agent.utils.exceptions import AgentError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class ExecutionStatus(Enum):
    """Status of graph execution."""
    
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class NodeExecutionResult:
    """Result of a node execution."""
    
    def __init__(
        self,
        node_id: str,
        status: ExecutionStatus,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        execution_time_ms: Optional[int] = None
    ):
        self.node_id = node_id
        self.status = status
        self.result = result or {}
        self.error = error
        self.execution_time_ms = execution_time_ms
        self.timestamp = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "node_id": self.node_id,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "execution_time_ms": self.execution_time_ms,
            "timestamp": self.timestamp.isoformat()
        }


class ExecutionGraph:
    """Manages the execution of an agent workflow graph."""
    
    def __init__(self, nodes: Dict[str, AgentGraphNode]):
        """
        Initialize execution graph.
        
        Args:
            nodes: Dictionary of graph nodes
        """
        self.nodes = nodes
        self.scheduler = NodeScheduler()
        self.dependency_resolver = DependencyResolver(nodes)
        
        # Execution state
        self._execution_results: Dict[str, NodeExecutionResult] = {}
        self._running_nodes: Set[str] = set()
        self._completed_nodes: Set[str] = set()
        self._failed_nodes: Set[str] = set()
        self._cancelled = False
        
        # Context data shared between nodes
        self._execution_context: Dict[str, Any] = {}
        
        logger.debug(f"Initialized execution graph with {len(nodes)} nodes")
    
    async def execute(
        self,
        input_data: Dict[str, Any],
        partial_execution: bool = False
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Execute the graph workflow.
        
        Args:
            input_data: Initial input data for the workflow
            partial_execution: Allow partial execution if some nodes fail
            
        Yields:
            Execution status updates and results
        """
        try:
            # Initialize context with input data
            self._execution_context.update(input_data)
            
            yield {
                "type": "execution_started",
                "timestamp": datetime.utcnow().isoformat(),
                "total_nodes": len(self.nodes),
                "execution_order": self.dependency_resolver.get_execution_order()
            }
            
            # Get execution order
            execution_order = self.dependency_resolver.get_execution_order()
            
            # Execute nodes in dependency order
            for level_nodes in execution_order:
                if self._cancelled:
                    yield {
                        "type": "execution_cancelled",
                        "timestamp": datetime.utcnow().isoformat()
                    }
                    return
                
                # Execute nodes in this level concurrently
                level_results = await self._execute_level(level_nodes, partial_execution)
                
                # Yield results for this level
                for result in level_results:
                    yield {
                        "type": "node_completed",
                        "result": result.to_dict()
                    }
                    
                    # Check if critical node failed
                    if result.status == ExecutionStatus.FAILED and not partial_execution:
                        yield {
                            "type": "execution_failed",
                            "failed_node": result.node_id,
                            "error": result.error,
                            "timestamp": datetime.utcnow().isoformat()
                        }
                        return
            
            # Execution completed
            yield {
                "type": "execution_completed",
                "timestamp": datetime.utcnow().isoformat(),
                "completed_nodes": len(self._completed_nodes),
                "failed_nodes": len(self._failed_nodes),
                "final_context": self._execution_context
            }
            
        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            yield {
                "type": "execution_error",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
            raise AgentError(f"Graph execution failed: {e}", cause=e)
    
    async def _execute_level(
        self,
        node_ids: List[str],
        partial_execution: bool
    ) -> List[NodeExecutionResult]:
        """Execute all nodes in a dependency level concurrently."""
        tasks = []
        
        for node_id in node_ids:
            if node_id in self._failed_nodes:
                continue  # Skip failed nodes
            
            task = asyncio.create_task(self._execute_node(node_id))
            tasks.append(task)
        
        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        level_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                node_id = node_ids[i] if i < len(node_ids) else "unknown"
                level_results.append(NodeExecutionResult(
                    node_id=node_id,
                    status=ExecutionStatus.FAILED,
                    error=str(result)
                ))
            else:
                level_results.append(result)
        
        return level_results
    
    async def _execute_node(self, node_id: str) -> NodeExecutionResult:
        """Execute a single node."""
        start_time = asyncio.get_event_loop().time()
        
        try:
            node = self.nodes[node_id]
            self._running_nodes.add(node_id)
            
            logger.debug(f"Executing node {node_id} ({node.node_type.value})")
            
            # Check dependencies are satisfied
            for dep_id in node.dependencies:
                if dep_id in self._failed_nodes:
                    raise AgentError(f"Dependency {dep_id} failed")
                if dep_id not in self._completed_nodes:
                    raise AgentError(f"Dependency {dep_id} not completed")
            
            # Execute the node
            result = await self._execute_node_logic(node)
            
            # Calculate execution time
            execution_time_ms = int((asyncio.get_event_loop().time() - start_time) * 1000)
            
            # Create successful result
            node_result = NodeExecutionResult(
                node_id=node_id,
                status=ExecutionStatus.COMPLETED,
                result=result,
                execution_time_ms=execution_time_ms
            )
            
            # Update state
            self._completed_nodes.add(node_id)
            self._running_nodes.discard(node_id)
            self._execution_results[node_id] = node_result
            
            # Update execution context with result
            self._execution_context[f"{node_id}_result"] = result
            
            logger.debug(f"Completed node {node_id} in {execution_time_ms}ms")
            return node_result
            
        except Exception as e:
            execution_time_ms = int((asyncio.get_event_loop().time() - start_time) * 1000)
            
            logger.error(f"Node {node_id} failed: {e}")
            
            # Create failure result
            node_result = NodeExecutionResult(
                node_id=node_id,
                status=ExecutionStatus.FAILED,
                error=str(e),
                execution_time_ms=execution_time_ms
            )
            
            # Update state
            self._failed_nodes.add(node_id)
            self._running_nodes.discard(node_id)
            self._execution_results[node_id] = node_result
            
            return node_result
    
    async def _execute_node_logic(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute the logic for a specific node type."""
        if node.node_type == NodeType.PERSONA_RENDER:
            return await self._execute_persona_render(node)
        elif node.node_type == NodeType.KNOWLEDGE_RETRIEVAL:
            return await self._execute_knowledge_retrieval(node)
        elif node.node_type == NodeType.TOOL_PRE_RETRIEVAL:
            return await self._execute_tool_pre_retrieval(node)
        elif node.node_type == NodeType.PROMPT_ASSEMBLY:
            return await self._execute_prompt_assembly(node)
        elif node.node_type == NodeType.LLM_EXECUTION:
            return await self._execute_llm(node)
        elif node.node_type == NodeType.TOOL_EXECUTION:
            return await self._execute_tools(node)
        elif node.node_type == NodeType.RESPONSE_FORMATTING:
            return await self._execute_response_formatting(node)
        elif node.node_type == NodeType.SUGGESTION_GENERATION:
            return await self._execute_suggestion_generation(node)
        elif node.node_type == NodeType.CONTEXT_MANAGEMENT:
            return await self._execute_context_management(node)
        else:
            raise AgentError(f"Unknown node type: {node.node_type}")
    
    async def _execute_persona_render(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute persona rendering node."""
        # This would integrate with the persona rendering system
        from llm_agent.persona.persona_renderer import render_persona
        
        template = node.config.get("persona_template", "")
        user_input = self._execution_context.get("user_input", {})
        
        rendered_persona = render_persona(template, user_input, self._execution_context)
        
        return {
            "rendered_persona": rendered_persona,
            "template_used": template
        }
    
    async def _execute_knowledge_retrieval(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute knowledge retrieval node."""
        # This would integrate with the knowledge retrieval system
        from llm_agent.knowledge.knowledge_retriever import retrieve_knowledge
        
        query = self._execution_context.get("user_input", {}).get("query", "")
        sources = node.config.get("sources", [])
        max_results = node.config.get("max_results", 10)
        threshold = node.config.get("similarity_threshold", 0.7)
        
        documents, metadata = retrieve_knowledge(
            query=query,
            knowledge_sources=sources,
            max_results=max_results,
            similarity_threshold=threshold
        )
        
        return {
            "documents": [doc.to_dict() for doc in documents],
            "retrieval_metadata": metadata,
            "query_used": query
        }
    
    async def _execute_tool_pre_retrieval(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute tool pre-retrieval node."""
        # This would integrate with the tool selection system
        from llm_agent.tools.tool_selector import pre_retrieve_tools
        
        query = self._execution_context.get("user_input", {}).get("query", "")
        available_tools = node.config.get("available_tools", [])
        max_tools = node.config.get("max_tools", 20)
        
        filtered_tools, excluded = pre_retrieve_tools(
            user_query=query,
            available_tools=available_tools,
            agent_config=node.config,
            max_tools=max_tools
        )
        
        return {
            "filtered_tools": filtered_tools,
            "excluded_tools": list(excluded),
            "total_available": len(available_tools),
            "selected_count": len(filtered_tools)
        }
    
    async def _execute_prompt_assembly(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute prompt assembly node."""
        # Collect results from dependencies
        persona_result = self._execution_context.get("persona_result", {})
        knowledge_result = self._execution_context.get("knowledge_result", {})
        tool_filter_result = self._execution_context.get("tool_filter_result", {})
        
        # Assemble prompt components
        components = {
            "persona": persona_result.get("rendered_persona", ""),
            "knowledge": knowledge_result.get("documents", []),
            "tools": tool_filter_result.get("filtered_tools", []),
            "user_query": self._execution_context.get("user_input", {}).get("query", "")
        }
        
        # Build final prompt (simplified)
        prompt_parts = []
        
        if components["persona"]:
            prompt_parts.append(f"System: {components['persona']}")
        
        if components["knowledge"]:
            knowledge_text = "\n".join([doc.get("content", "") for doc in components["knowledge"][:3]])
            prompt_parts.append(f"Knowledge: {knowledge_text}")
        
        if components["tools"]:
            tool_descriptions = [f"{tool.get('name', '')}: {tool.get('description', '')}" 
                                for tool in components["tools"][:5]]
            prompt_parts.append(f"Available tools: {', '.join(tool_descriptions)}")
        
        prompt_parts.append(f"User: {components['user_query']}")
        
        assembled_prompt = "\n\n".join(prompt_parts)
        
        return {
            "assembled_prompt": assembled_prompt,
            "components": components,
            "prompt_length": len(assembled_prompt)
        }
    
    async def _execute_llm(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute LLM node."""
        # This would integrate with the LLM client
        prompt_result = self._execution_context.get("prompt_result", {})
        prompt = prompt_result.get("assembled_prompt", "")
        
        # Simulate LLM call (in real implementation, this would call OpenAI API)
        await asyncio.sleep(0.5)  # Simulate network delay
        
        # Mock response
        response = {
            "content": f"Mock response to: {prompt[:100]}...",
            "tool_calls": [],
            "model": node.config.get("model", "gpt-4o-mini"),
            "usage": {
                "input_tokens": len(prompt) // 4,  # Rough token estimate
                "output_tokens": 150,
                "total_tokens": len(prompt) // 4 + 150
            }
        }
        
        return response
    
    async def _execute_tools(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute tool execution node."""
        llm_result = self._execution_context.get("llm_result", {})
        tool_calls = llm_result.get("tool_calls", [])
        
        if not tool_calls:
            return {"tool_results": [], "execution_count": 0}
        
        # Simulate tool execution
        await asyncio.sleep(0.2)  # Simulate tool execution time
        
        tool_results = []
        for tool_call in tool_calls:
            tool_results.append({
                "tool_call_id": tool_call.get("id", "mock_id"),
                "name": tool_call.get("name", "mock_tool"),
                "result": {"status": "success", "data": "mock_result"},
                "success": True
            })
        
        return {
            "tool_results": tool_results,
            "execution_count": len(tool_calls)
        }
    
    async def _execute_response_formatting(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute response formatting node."""
        llm_result = self._execution_context.get("llm_result", {})
        tools_result = self._execution_context.get("tools_result", {})
        
        # Format response
        formatted_response = {
            "content": llm_result.get("content", ""),
            "tool_results": tools_result.get("tool_results", []),
            "format": node.config.get("format", "markdown"),
            "metadata": {
                "model_used": llm_result.get("model"),
                "tools_executed": tools_result.get("execution_count", 0)
            }
        }
        
        return formatted_response
    
    async def _execute_suggestion_generation(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute suggestion generation node."""
        response_result = self._execution_context.get("response_result", {})
        
        # Generate mock suggestions
        suggestions = [
            {"text": "Could you provide more details?", "type": "clarification"},
            {"text": "Would you like me to explain further?", "type": "follow_up"},
            {"text": "Is there anything else I can help with?", "type": "follow_up"}
        ]
        
        max_suggestions = node.config.get("max_suggestions", 3)
        
        return {
            "suggestions": suggestions[:max_suggestions],
            "suggestion_count": min(len(suggestions), max_suggestions)
        }
    
    async def _execute_context_management(self, node: AgentGraphNode) -> Dict[str, Any]:
        """Execute context management node."""
        # Update conversation context
        max_length = node.config.get("max_context_length", 8000)
        
        # This would integrate with context management
        return {
            "context_updated": True,
            "context_length": len(str(self._execution_context)),
            "max_length": max_length,
            "truncated": False
        }
    
    def cancel_execution(self) -> None:
        """Cancel the current execution."""
        self._cancelled = True
        logger.info("Graph execution cancelled")
    
    def get_execution_status(self) -> Dict[str, Any]:
        """Get current execution status."""
        return {
            "total_nodes": len(self.nodes),
            "completed_nodes": len(self._completed_nodes),
            "running_nodes": len(self._running_nodes),
            "failed_nodes": len(self._failed_nodes),
            "cancelled": self._cancelled,
            "completion_percentage": (len(self._completed_nodes) / len(self.nodes)) * 100
        }
    
    def get_node_results(self) -> Dict[str, NodeExecutionResult]:
        """Get all node execution results."""
        return self._execution_results.copy()