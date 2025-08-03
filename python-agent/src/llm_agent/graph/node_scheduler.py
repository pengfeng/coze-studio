"""Node scheduling logic for optimal execution order."""

from typing import Dict, List, Set, Optional
from collections import defaultdict, deque

from llm_agent.graph.agent_builder import AgentGraphNode
from llm_agent.utils.exceptions import AgentError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class NodeScheduler:
    """Schedules node execution for optimal performance."""
    
    def __init__(self):
        """Initialize node scheduler."""
        pass
    
    def schedule_execution(
        self,
        nodes: Dict[str, AgentGraphNode],
        scheduling_strategy: str = "priority"
    ) -> List[List[str]]:
        """
        Schedule nodes for execution.
        
        Args:
            nodes: Dictionary of nodes to schedule
            scheduling_strategy: Strategy to use ("priority", "dependency", "resource")
            
        Returns:
            List of execution levels, where each level contains node IDs that can run concurrently
        """
        if scheduling_strategy == "priority":
            return self._schedule_by_priority(nodes)
        elif scheduling_strategy == "dependency":
            return self._schedule_by_dependency(nodes)
        elif scheduling_strategy == "resource":
            return self._schedule_by_resource(nodes)
        else:
            raise AgentError(f"Unknown scheduling strategy: {scheduling_strategy}")
    
    def _schedule_by_priority(self, nodes: Dict[str, AgentGraphNode]) -> List[List[str]]:
        """Schedule nodes by priority while respecting dependencies."""
        # First, get dependency-based levels
        dependency_levels = self._schedule_by_dependency(nodes)
        
        # Within each level, sort by priority
        priority_levels = []
        for level in dependency_levels:
            # Sort nodes in this level by priority (higher priority first)
            sorted_level = sorted(level, key=lambda node_id: nodes[node_id].priority, reverse=True)
            priority_levels.append(sorted_level)
        
        logger.debug(f"Scheduled {len(nodes)} nodes in {len(priority_levels)} priority levels")
        return priority_levels
    
    def _schedule_by_dependency(self, nodes: Dict[str, AgentGraphNode]) -> List[List[str]]:
        """Schedule nodes based on dependency order (topological sort)."""
        # Build adjacency list and in-degree count
        graph = defaultdict(list)
        in_degree = defaultdict(int)
        
        # Initialize all nodes
        for node_id in nodes:
            in_degree[node_id] = 0
        
        # Build dependency graph
        for node_id, node in nodes.items():
            for dep_id in node.dependencies:
                if dep_id not in nodes:
                    raise AgentError(f"Node {node_id} depends on non-existent node {dep_id}")
                graph[dep_id].append(node_id)
                in_degree[node_id] += 1
        
        # Topological sort using Kahn's algorithm
        levels = []
        queue = deque([node_id for node_id in nodes if in_degree[node_id] == 0])
        
        while queue:
            # All nodes in the current queue can execute in parallel
            current_level = []
            next_queue = deque()
            
            while queue:
                node_id = queue.popleft()
                current_level.append(node_id)
                
                # Reduce in-degree for dependent nodes
                for dependent in graph[node_id]:
                    in_degree[dependent] -= 1
                    if in_degree[dependent] == 0:
                        next_queue.append(dependent)
            
            if current_level:
                levels.append(current_level)
            
            queue = next_queue
        
        # Check for cycles
        if sum(len(level) for level in levels) != len(nodes):
            remaining_nodes = set(nodes.keys()) - set(node_id for level in levels for node_id in level)
            raise AgentError(f"Dependency cycle detected involving nodes: {remaining_nodes}")
        
        logger.debug(f"Scheduled {len(nodes)} nodes in {len(levels)} dependency levels")
        return levels
    
    def _schedule_by_resource(self, nodes: Dict[str, AgentGraphNode]) -> List[List[str]]:
        """Schedule nodes to optimize resource usage."""
        # Start with dependency-based scheduling
        base_levels = self._schedule_by_dependency(nodes)
        
        # Optimize within levels based on resource requirements
        optimized_levels = []
        
        for level in base_levels:
            # Separate nodes by resource requirements
            cpu_intensive = []
            memory_intensive = []
            network_intensive = []
            lightweight = []
            
            for node_id in level:
                node = nodes[node_id]
                if node.cpu_intensive:
                    cpu_intensive.append(node_id)
                elif node.memory_intensive:
                    memory_intensive.append(node_id)
                elif node.requires_network:
                    network_intensive.append(node_id)
                else:
                    lightweight.append(node_id)
            
            # Schedule resource groups to minimize conflicts
            # Lightweight nodes can run with anything
            # CPU and memory intensive nodes should be separated
            # Network nodes can run together if bandwidth allows
            
            if cpu_intensive and memory_intensive:
                # Split CPU and memory intensive into separate sub-levels
                optimized_levels.append(cpu_intensive + lightweight[:len(lightweight)//2])
                optimized_levels.append(memory_intensive + network_intensive + lightweight[len(lightweight)//2:])
            else:
                # All nodes in this level can run together
                optimized_levels.append(level)
        
        logger.debug(f"Resource-optimized schedule with {len(optimized_levels)} levels")
        return optimized_levels
    
    def estimate_execution_time(
        self,
        nodes: Dict[str, AgentGraphNode],
        schedule: List[List[str]]
    ) -> Dict[str, float]:
        """
        Estimate execution time for the schedule.
        
        Args:
            nodes: Dictionary of nodes
            schedule: Execution schedule
            
        Returns:
            Dictionary with timing estimates
        """
        # Estimate execution time for each node type
        node_time_estimates = {
            "persona_render": 2.0,
            "knowledge_retrieval": 5.0,
            "tool_pre_retrieval": 3.0,
            "prompt_assembly": 1.0,
            "llm_execution": 15.0,
            "tool_execution": 10.0,
            "response_formatting": 2.0,
            "suggestion_generation": 3.0,
            "context_management": 1.0
        }
        
        total_time = 0.0
        level_times = []
        
        for level in schedule:
            # Time for this level is the maximum time of any node in the level
            level_time = 0.0
            for node_id in level:
                node = nodes[node_id]
                node_type_key = node.node_type.value
                estimated_time = node_time_estimates.get(node_type_key, 5.0)
                
                # Apply modifiers based on node properties
                if node.cpu_intensive:
                    estimated_time *= 1.5
                if node.memory_intensive:
                    estimated_time *= 1.3
                if node.requires_network:
                    estimated_time *= 2.0
                
                level_time = max(level_time, estimated_time)
            
            level_times.append(level_time)
            total_time += level_time
        
        return {
            "total_estimated_time_seconds": total_time,
            "level_times": level_times,
            "critical_path_time": total_time,
            "parallelization_efficiency": sum(
                len(level) for level in schedule
            ) / len(schedule) if schedule else 1.0
        }
    
    def optimize_schedule(
        self,
        nodes: Dict[str, AgentGraphNode],
        schedule: List[List[str]],
        optimization_goal: str = "time"
    ) -> List[List[str]]:
        """
        Optimize an existing schedule.
        
        Args:
            nodes: Dictionary of nodes
            schedule: Current schedule
            optimization_goal: Goal to optimize for ("time", "resource", "cost")
            
        Returns:
            Optimized schedule
        """
        if optimization_goal == "time":
            return self._optimize_for_time(nodes, schedule)
        elif optimization_goal == "resource":
            return self._optimize_for_resources(nodes, schedule)
        elif optimization_goal == "cost":
            return self._optimize_for_cost(nodes, schedule)
        else:
            logger.warning(f"Unknown optimization goal: {optimization_goal}")
            return schedule
    
    def _optimize_for_time(
        self,
        nodes: Dict[str, AgentGraphNode],
        schedule: List[List[str]]
    ) -> List[List[str]]:
        """Optimize schedule for minimum execution time."""
        # Try to move independent nodes to earlier levels
        optimized_schedule = []
        
        for i, level in enumerate(schedule):
            current_level = []
            moveable_nodes = []
            
            for node_id in level:
                node = nodes[node_id]
                
                # Check if this node can be moved to an earlier level
                can_move_earlier = True
                for dep_id in node.dependencies:
                    # Find which level the dependency is in
                    dep_level = None
                    for j, prev_level in enumerate(optimized_schedule):
                        if dep_id in prev_level:
                            dep_level = j
                            break
                    
                    # If dependency is in the immediately previous level, we can't move
                    if dep_level is not None and dep_level == len(optimized_schedule) - 1:
                        can_move_earlier = False
                        break
                
                if can_move_earlier and optimized_schedule:
                    moveable_nodes.append(node_id)
                else:
                    current_level.append(node_id)
            
            # Try to add moveable nodes to previous levels
            for node_id in moveable_nodes:
                added = False
                for j in range(len(optimized_schedule) - 1, -1, -1):
                    # Check if all dependencies are satisfied at this level
                    node = nodes[node_id]
                    deps_satisfied = True
                    
                    for dep_id in node.dependencies:
                        dep_found = False
                        for k in range(j + 1):
                            if dep_id in optimized_schedule[k]:
                                dep_found = True
                                break
                        if not dep_found:
                            deps_satisfied = False
                            break
                    
                    if deps_satisfied:
                        optimized_schedule[j].append(node_id)
                        added = True
                        break
                
                if not added:
                    current_level.append(node_id)
            
            if current_level:
                optimized_schedule.append(current_level)
        
        return optimized_schedule
    
    def _optimize_for_resources(
        self,
        nodes: Dict[str, AgentGraphNode],
        schedule: List[List[str]]
    ) -> List[List[str]]:
        """Optimize schedule for resource efficiency."""
        # Spread resource-intensive nodes across levels
        optimized_schedule = []
        
        for level in schedule:
            # Group nodes by resource type
            resource_groups = {
                'cpu': [],
                'memory': [],
                'network': [],
                'lightweight': []
            }
            
            for node_id in level:
                node = nodes[node_id]
                if node.cpu_intensive:
                    resource_groups['cpu'].append(node_id)
                elif node.memory_intensive:
                    resource_groups['memory'].append(node_id)
                elif node.requires_network:
                    resource_groups['network'].append(node_id)
                else:
                    resource_groups['lightweight'].append(node_id)
            
            # Create sub-levels to avoid resource conflicts
            if len(resource_groups['cpu']) > 1 or len(resource_groups['memory']) > 1:
                # Split intensive operations
                if resource_groups['cpu']:
                    optimized_schedule.append(resource_groups['cpu'][:1] + 
                                            resource_groups['lightweight'][:2])
                    if len(resource_groups['cpu']) > 1:
                        optimized_schedule.append(resource_groups['cpu'][1:] + 
                                                resource_groups['network'])
                
                if resource_groups['memory']:
                    optimized_schedule.append(resource_groups['memory'][:1] + 
                                            resource_groups['lightweight'][2:])
                    if len(resource_groups['memory']) > 1:
                        optimized_schedule.append(resource_groups['memory'][1:])
            else:
                # Current level is fine
                optimized_schedule.append(level)
        
        return optimized_schedule
    
    def _optimize_for_cost(
        self,
        nodes: Dict[str, AgentGraphNode],
        schedule: List[List[str]]
    ) -> List[List[str]]:
        """Optimize schedule for cost efficiency."""
        # Delay expensive operations and batch cheap ones
        optimized_schedule = []
        
        for level in schedule:
            expensive_nodes = []
            cheap_nodes = []
            
            for node_id in level:
                node = nodes[node_id]
                # Consider LLM and network operations as expensive
                if (node.node_type.value in ['llm_execution', 'knowledge_retrieval'] or 
                    node.requires_network):
                    expensive_nodes.append(node_id)
                else:
                    cheap_nodes.append(node_id)
            
            # Batch cheap operations together
            if cheap_nodes:
                optimized_schedule.append(cheap_nodes)
            
            # Add expensive operations in smaller batches
            if expensive_nodes:
                # Limit concurrent expensive operations
                batch_size = 2
                for i in range(0, len(expensive_nodes), batch_size):
                    batch = expensive_nodes[i:i + batch_size]
                    optimized_schedule.append(batch)
        
        return optimized_schedule