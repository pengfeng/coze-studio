"""Dependency resolution for agent execution graphs."""

from typing import Any, Dict, List, Set, Optional
from collections import defaultdict, deque

from llm_agent.graph.agent_builder import AgentGraphNode
from llm_agent.utils.exceptions import AgentError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class DependencyResolver:
    """Resolves and validates dependencies in agent execution graphs."""
    
    def __init__(self, nodes: Dict[str, AgentGraphNode]):
        """
        Initialize dependency resolver.
        
        Args:
            nodes: Dictionary of graph nodes
        """
        self.nodes = nodes
        self._validated = False
        self._execution_order: Optional[List[List[str]]] = None
        
    def validate_dependencies(self) -> None:
        """
        Validate that all dependencies are valid.
        
        Raises:
            AgentError: If dependencies are invalid
        """
        try:
            # Check that all dependencies exist
            self._check_dependency_existence()
            
            # Check for circular dependencies
            self._check_circular_dependencies()
            
            # Check for orphaned nodes
            self._check_orphaned_nodes()
            
            self._validated = True
            logger.debug("Dependency validation successful")
            
        except Exception as e:
            logger.error(f"Dependency validation failed: {e}")
            raise AgentError(f"Invalid dependencies: {e}", cause=e)
    
    def _check_dependency_existence(self) -> None:
        """Check that all referenced dependencies exist."""
        for node_id, node in self.nodes.items():
            for dep_id in node.dependencies:
                if dep_id not in self.nodes:
                    raise AgentError(
                        f"Node '{node_id}' depends on non-existent node '{dep_id}'"
                    )
    
    def _check_circular_dependencies(self) -> None:
        """Check for circular dependencies using DFS."""
        WHITE, GRAY, BLACK = 0, 1, 2
        colors = {node_id: WHITE for node_id in self.nodes}
        
        def dfs(node_id: str, path: List[str]) -> None:
            if colors[node_id] == GRAY:
                # Found a cycle
                cycle_start = path.index(node_id)
                cycle = path[cycle_start:] + [node_id]
                raise AgentError(f"Circular dependency detected: {' -> '.join(cycle)}")
            
            if colors[node_id] == BLACK:
                return
            
            colors[node_id] = GRAY
            path.append(node_id)
            
            node = self.nodes[node_id]
            for dep_id in node.dependencies:
                dfs(dep_id, path)
            
            path.pop()
            colors[node_id] = BLACK
        
        for node_id in self.nodes:
            if colors[node_id] == WHITE:
                dfs(node_id, [])
    
    def _check_orphaned_nodes(self) -> None:
        """Check for nodes that have no path to completion."""
        # Find all nodes that are dependencies of other nodes
        referenced_nodes = set()
        for node in self.nodes.values():
            referenced_nodes.update(node.dependencies)
        
        # Find root nodes (nodes with no dependencies)
        root_nodes = [
            node_id for node_id, node in self.nodes.items()
            if not node.dependencies
        ]
        
        if not root_nodes:
            # If no root nodes, check if all nodes are part of cycles
            if len(referenced_nodes) == len(self.nodes):
                raise AgentError("No entry point: all nodes have dependencies")
            else:
                # There are unreferenced nodes that could serve as roots
                pass
        
        # Check reachability from root nodes
        reachable = set()
        
        def mark_reachable(node_id: str) -> None:
            if node_id in reachable:
                return
            reachable.add(node_id)
            
            # Mark all nodes that depend on this node
            for other_id, other_node in self.nodes.items():
                if node_id in other_node.dependencies:
                    mark_reachable(other_id)
        
        for root_id in root_nodes:
            mark_reachable(root_id)
        
        # Also mark reachable any unreferenced nodes
        for node_id in self.nodes:
            if node_id not in referenced_nodes:
                mark_reachable(node_id)
        
        unreachable = set(self.nodes.keys()) - reachable
        if unreachable:
            logger.warning(f"Unreachable nodes detected: {unreachable}")
    
    def get_execution_order(self) -> List[List[str]]:
        """
        Get the execution order for nodes.
        
        Returns:
            List of execution levels, where each level contains nodes that can run in parallel
        """
        if not self._validated:
            self.validate_dependencies()
        
        if self._execution_order is not None:
            return self._execution_order
        
        # Topological sort with level grouping
        in_degree = {node_id: 0 for node_id in self.nodes}
        graph = defaultdict(list)
        
        # Build graph and calculate in-degrees
        for node_id, node in self.nodes.items():
            for dep_id in node.dependencies:
                graph[dep_id].append(node_id)
                in_degree[node_id] += 1
        
        # Kahn's algorithm with level grouping
        levels = []
        queue = deque([node_id for node_id in self.nodes if in_degree[node_id] == 0])
        
        while queue:
            # All nodes in current queue can execute in parallel
            current_level = list(queue)
            levels.append(current_level)
            
            # Process all nodes in current level
            next_queue = deque()
            for node_id in current_level:
                for dependent in graph[node_id]:
                    in_degree[dependent] -= 1
                    if in_degree[dependent] == 0:
                        next_queue.append(dependent)
            
            queue = next_queue
        
        self._execution_order = levels
        logger.debug(f"Generated execution order with {len(levels)} levels")
        return levels
    
    def get_dependency_graph(self) -> Dict[str, List[str]]:
        """
        Get the dependency graph as an adjacency list.
        
        Returns:
            Dictionary mapping node IDs to their dependencies
        """
        return {
            node_id: node.dependencies.copy()
            for node_id, node in self.nodes.items()
        }
    
    def get_reverse_dependency_graph(self) -> Dict[str, List[str]]:
        """
        Get the reverse dependency graph (which nodes depend on each node).
        
        Returns:
            Dictionary mapping node IDs to nodes that depend on them
        """
        reverse_graph = defaultdict(list)
        
        for node_id, node in self.nodes.items():
            for dep_id in node.dependencies:
                reverse_graph[dep_id].append(node_id)
        
        return dict(reverse_graph)
    
    def find_critical_path(self) -> List[str]:
        """
        Find the critical path (longest path) through the dependency graph.
        
        Returns:
            List of node IDs representing the critical path
        """
        if not self._validated:
            self.validate_dependencies()
        
        # Calculate the longest path to each node
        distances = {node_id: 0 for node_id in self.nodes}
        predecessors = {node_id: None for node_id in self.nodes}
        
        # Process nodes in topological order
        execution_order = self.get_execution_order()
        
        for level in execution_order:
            for node_id in level:
                node = self.nodes[node_id]
                
                # Find the longest path to this node through its dependencies
                for dep_id in node.dependencies:
                    new_distance = distances[dep_id] + 1
                    if new_distance > distances[node_id]:
                        distances[node_id] = new_distance
                        predecessors[node_id] = dep_id
        
        # Find the node with the maximum distance
        end_node = max(distances.keys(), key=lambda x: distances[x])
        
        # Reconstruct the critical path
        critical_path = []
        current = end_node
        
        while current is not None:
            critical_path.append(current)
            current = predecessors[current]
        
        critical_path.reverse()
        
        logger.debug(f"Critical path length: {len(critical_path)} nodes")
        return critical_path
    
    def get_independent_nodes(self) -> List[str]:
        """
        Get nodes that have no dependencies and can start immediately.
        
        Returns:
            List of node IDs with no dependencies
        """
        return [
            node_id for node_id, node in self.nodes.items()
            if not node.dependencies
        ]
    
    def get_leaf_nodes(self) -> List[str]:
        """
        Get nodes that no other nodes depend on (leaf nodes).
        
        Returns:
            List of node IDs that are not dependencies of other nodes
        """
        all_dependencies = set()
        for node in self.nodes.values():
            all_dependencies.update(node.dependencies)
        
        return [
            node_id for node_id in self.nodes
            if node_id not in all_dependencies
        ]
    
    def can_execute_parallel(self, node_id1: str, node_id2: str) -> bool:
        """
        Check if two nodes can execute in parallel.
        
        Args:
            node_id1: First node ID
            node_id2: Second node ID
            
        Returns:
            True if nodes can execute in parallel
        """
        if node_id1 not in self.nodes or node_id2 not in self.nodes:
            return False
        
        node1 = self.nodes[node_id1]
        node2 = self.nodes[node_id2]
        
        # Nodes cannot execute in parallel if one depends on the other
        if node_id1 in node2.dependencies or node_id2 in node1.dependencies:
            return False
        
        # Check indirect dependencies
        return not self._has_transitive_dependency(node_id1, node_id2)
    
    def _has_transitive_dependency(self, node_id1: str, node_id2: str) -> bool:
        """Check if node1 transitively depends on node2 or vice versa."""
        visited = set()
        
        def dfs(current: str, target: str) -> bool:
            if current == target:
                return True
            if current in visited:
                return False
            
            visited.add(current)
            
            node = self.nodes[current]
            for dep_id in node.dependencies:
                if dfs(dep_id, target):
                    return True
            
            return False
        
        # Check if node1 depends on node2
        visited.clear()
        if dfs(node_id1, node_id2):
            return True
        
        # Check if node2 depends on node1
        visited.clear()
        if dfs(node_id2, node_id1):
            return True
        
        return False
    
    def get_execution_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the execution graph.
        
        Returns:
            Dictionary with execution statistics
        """
        if not self._validated:
            self.validate_dependencies()
        
        execution_order = self.get_execution_order()
        critical_path = self.find_critical_path()
        independent_nodes = self.get_independent_nodes()
        leaf_nodes = self.get_leaf_nodes()
        
        # Calculate parallelization metrics
        total_nodes = len(self.nodes)
        max_parallel = max(len(level) for level in execution_order) if execution_order else 0
        avg_parallel = sum(len(level) for level in execution_order) / len(execution_order) if execution_order else 0
        
        # Dependency statistics
        dependency_counts = [len(node.dependencies) for node in self.nodes.values()]
        avg_dependencies = sum(dependency_counts) / len(dependency_counts) if dependency_counts else 0
        max_dependencies = max(dependency_counts) if dependency_counts else 0
        
        return {
            "total_nodes": total_nodes,
            "execution_levels": len(execution_order),
            "critical_path_length": len(critical_path),
            "independent_nodes": len(independent_nodes),
            "leaf_nodes": len(leaf_nodes),
            "max_parallel_nodes": max_parallel,
            "avg_parallel_nodes": avg_parallel,
            "avg_dependencies_per_node": avg_dependencies,
            "max_dependencies_per_node": max_dependencies,
            "parallelization_ratio": avg_parallel / total_nodes if total_nodes > 0 else 0
        }