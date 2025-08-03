"""
Phase 3 Production Agent Example

This example demonstrates the complete Phase 3 features including:
- Checkpoint management for resumable execution
- Interrupt handling for OAuth and user input
- Usage metrics tracking and cost calculation
- Agent execution graph optimization
- Persona rendering with dynamic context
- Tool pre-retrieval and semantic matching
- Advanced security validation and policies
- Comprehensive audit logging
"""

import asyncio
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

# Phase 3 imports
from llm_agent.checkpoint import CheckpointManager, FileBackend
from llm_agent.interrupts import InterruptProcessor, InterruptReason
from llm_agent.metrics import MetricsTracker, UsageExporter
from llm_agent.graph import AgentBuilder, ExecutionGraph
from llm_agent.persona import PersonaRenderer
from llm_agent.tools.tool_selector import ToolSelector
from llm_agent.security import PolicyEnforcer, PermissionManager, AuditLogger
from llm_agent.tools.advanced_validator import AdvancedToolValidator

# Core imports
from llm_agent.core.agent_state import AgentState
from llm_agent.events import AgentEvent, EventType, ToolCall
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class ProductionReActAgent:
    """Production-ready ReAct agent with all Phase 3 features."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize production agent."""
        self.config = config
        
        # Initialize Phase 3 components
        self.checkpoint_manager = CheckpointManager(FileBackend("./checkpoints"))
        self.interrupt_processor = InterruptProcessor()
        self.metrics_tracker = MetricsTracker(config.get("pricing_config", {}))
        self.usage_exporter = UsageExporter("./metrics")
        self.persona_renderer = PersonaRenderer()
        self.tool_selector = ToolSelector()
        self.policy_enforcer = PolicyEnforcer()
        self.permission_manager = PermissionManager()
        self.audit_logger = AuditLogger("./audit.log")
        self.advanced_validator = AdvancedToolValidator(
            self.policy_enforcer, 
            self.permission_manager, 
            self.audit_logger
        )
        
        # Setup user permissions
        self._setup_user_permissions()
        
        logger.info("Initialized production ReAct agent")
    
    def _setup_user_permissions(self) -> None:
        """Setup default user permissions."""
        # Assign user role
        user_id = self.config.get("user_id", "demo_user")
        self.permission_manager.assign_role(user_id, "user")
        
        # Grant additional permissions if needed
        from llm_agent.security.permission_manager import ResourceType, PermissionLevel
        
        self.permission_manager.grant_permission(
            user_id=user_id,
            resource_type=ResourceType.API,
            resource_path="weather/*",
            permission_level=PermissionLevel.READ,
            granted_by="system",
            duration_hours=24
        )
    
    async def execute_agent_workflow(
        self,
        user_input: Dict[str, Any],
        resume_from_checkpoint: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute complete agent workflow with all production features.
        
        Args:
            user_input: User input and context
            resume_from_checkpoint: Optional checkpoint ID to resume from
            
        Returns:
            Complete execution result with metrics
        """
        session_id = user_input.get("session_id", f"session_{datetime.utcnow().timestamp()}")
        user_id = user_input.get("user_id", "demo_user")
        
        # Start metrics tracking
        self.metrics_tracker.start_tracking(session_id, user_id, "react_production")
        
        try:
            # 1. Load or create agent state
            if resume_from_checkpoint:
                agent_state = await self.checkpoint_manager.load_checkpoint(resume_from_checkpoint)
                logger.info(f"Resumed from checkpoint {resume_from_checkpoint}")
            else:
                agent_state = AgentState(session_id=session_id, user_id=user_id)
                agent_state.add_user_message(user_input.get("query", ""))
            
            # 2. Render persona with dynamic context
            persona_result = await self._render_persona(user_input, agent_state)
            
            # 3. Pre-retrieve relevant tools
            tools_result = await self._pre_retrieve_tools(user_input)
            
            # 4. Build and execute agent graph
            execution_result = await self._execute_agent_graph(
                user_input, agent_state, persona_result, tools_result
            )
            
            # 5. Handle any interrupts
            if execution_result.get("requires_interrupt"):
                interrupt_result = await self._handle_interrupts(
                    execution_result["interrupt_data"], agent_state
                )
                execution_result["interrupt_result"] = interrupt_result
            
            # 6. Create checkpoint for resumable execution
            checkpoint_id = f"checkpoint_{session_id}_{datetime.utcnow().timestamp()}"
            checkpoint_metadata = await self.checkpoint_manager.save_checkpoint(
                checkpoint_id, agent_state, "Execution checkpoint"
            )
            
            # 7. Finalize metrics and generate report
            final_metrics = self.metrics_tracker.finish_tracking(session_id)
            metrics_report = await self._generate_metrics_report(final_metrics)
            
            # 8. Export usage data
            metrics_file = self.usage_exporter.export_metrics(final_metrics, "json")
            report_file = self.usage_exporter.export_report(metrics_report, "json")
            
            return {
                "execution_result": execution_result,
                "checkpoint": {
                    "checkpoint_id": checkpoint_id,
                    "metadata": checkpoint_metadata.to_dict()
                },
                "metrics": {
                    "usage_metrics": final_metrics.to_dict(),
                    "report": metrics_report,
                    "exported_files": {
                        "metrics": metrics_file,
                        "report": report_file
                    }
                },
                "session_id": session_id,
                "completion_time": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            # Log error and cleanup
            self.audit_logger.log_event(
                event_type=AuditLogger.AuditEventType.SYSTEM_EVENT,
                severity=AuditLogger.AuditSeverity.ERROR,
                user_id=user_id,
                session_id=session_id,
                resource="agent_workflow",
                action="execute",
                outcome="error",
                details={"error": str(e)}
            )
            
            logger.error(f"Agent workflow failed: {e}")
            raise
    
    async def _render_persona(
        self,
        user_input: Dict[str, Any],
        agent_state: AgentState
    ) -> Dict[str, Any]:
        """Render agent persona with dynamic context."""
        persona_template = self.config.get("persona_template", 
            "You are {{assistant_name}}, a helpful AI assistant. "
            "Current time: {{current_time}}. "
            "User: {{user_name}} ({{user_id}}). "
            "{% if conversation_context.turn_count > 0 %}"
            "This is turn {{conversation_context.turn_count}} of our conversation."
            "{% endif %}"
        )
        
        # Prepare context
        context_variables = {
            "assistant_name": self.config.get("assistant_name", "Assistant"),
            "conversation_context": {
                "turn_count": agent_state.turn_count,
                "message_count": agent_state.get_message_count()
            }
        }
        
        rendered_persona = self.persona_renderer.render(
            persona_template=persona_template,
            user_input=user_input,
            context_variables=context_variables,
            persona_config={
                "enable_context_injection": True,
                "enable_post_processing": True
            }
        )
        
        # Add to agent state
        agent_state.add_system_message(rendered_persona)
        
        return {
            "rendered_persona": rendered_persona,
            "context_variables": context_variables,
            "template_length": len(persona_template)
        }
    
    async def _pre_retrieve_tools(self, user_input: Dict[str, Any]) -> Dict[str, Any]:
        """Pre-retrieve relevant tools based on user query."""
        available_tools = self.config.get("available_tools", [
            {
                "name": "weather_get",
                "description": "Get current weather for a location",
                "category": "weather",
                "keywords": ["weather", "temperature", "forecast", "climate"]
            },
            {
                "name": "calculator",
                "description": "Perform mathematical calculations",
                "category": "math",
                "keywords": ["calculate", "math", "compute", "arithmetic"]
            },
            {
                "name": "web_search",
                "description": "Search the web for information",
                "category": "search",
                "keywords": ["search", "find", "lookup", "web", "internet"]
            },
            {
                "name": "file_read",
                "description": "Read file contents",
                "category": "file",
                "keywords": ["read", "file", "document", "text"]
            }
        ])
        
        selected_tools, excluded_tools = self.tool_selector.select_tools(
            user_query=user_input.get("query", ""),
            available_tools=available_tools,
            agent_config=self.config,
            max_tools=3,
            use_semantic_matching=True
        )
        
        # Analyze tool coverage
        coverage_analysis = self.tool_selector.analyze_tool_coverage(
            user_input.get("query", ""),
            available_tools
        )
        
        return {
            "selected_tools": selected_tools,
            "excluded_tools": list(excluded_tools),
            "coverage_analysis": coverage_analysis,
            "selection_count": len(selected_tools)
        }
    
    async def _execute_agent_graph(
        self,
        user_input: Dict[str, Any],
        agent_state: AgentState,
        persona_result: Dict[str, Any],
        tools_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute the agent using the execution graph."""
        # Build agent graph
        agent_config = {
            "model": "gpt-4o-mini",
            "temperature": 0.1,
            "max_tokens": 1000,
            "streaming": True,
            "optimization_goals": ["speed", "cost"]
        }
        
        builder = AgentBuilder()
        graph_nodes = builder.build_standard_graph(
            agent_config=agent_config,
            tools=tools_result["selected_tools"],
            knowledge_sources=self.config.get("knowledge_sources")
        )
        
        # Execute graph
        execution_graph = ExecutionGraph(graph_nodes)
        
        execution_events = []
        async for event in execution_graph.execute(user_input):
            execution_events.append(event)
            
            # Track metrics for different event types
            if event["type"] == "node_completed":
                node_result = event["result"]
                if "llm" in node_result["node_id"]:
                    # Mock LLM call tracking
                    self.metrics_tracker.track_model_call(
                        session_id=agent_state.session_id,
                        model_name="gpt-4o-mini",
                        input_tokens=100,
                        output_tokens=150,
                        latency_ms=800
                    )
                elif "tools" in node_result["node_id"]:
                    # Track tool executions
                    self.metrics_tracker.track_tool_execution(
                        session_id=agent_state.session_id,
                        tool_name="mock_tool",
                        execution_time_ms=500,
                        success=True
                    )
        
        # Check if any interrupts are needed
        requires_interrupt = self._check_for_interrupts(execution_events)
        
        result = {
            "execution_events": execution_events,
            "graph_nodes": len(graph_nodes),
            "requires_interrupt": requires_interrupt
        }
        
        if requires_interrupt:
            result["interrupt_data"] = {
                "type": "user_input_needed",
                "data": {
                    "prompt": "Do you want to continue with this action?",
                    "input_type": "choice",
                    "choices": [
                        {"id": "yes", "label": "Yes, continue"},
                        {"id": "no", "label": "No, cancel"}
                    ]
                }
            }
        
        return result
    
    def _check_for_interrupts(self, execution_events: List[Dict[str, Any]]) -> bool:
        """Check if execution requires user interrupts."""
        # Simple logic: require interrupt for demonstration
        # In real implementation, this would check for OAuth needs, approvals, etc.
        return len(execution_events) > 5  # Mock condition
    
    async def _handle_interrupts(
        self,
        interrupt_data: Dict[str, Any],
        agent_state: AgentState
    ) -> Dict[str, Any]:
        """Handle agent execution interrupts."""
        interrupt_type = interrupt_data.get("type")
        
        if interrupt_type == "oauth_required":
            # Handle OAuth flow
            oauth_result = await self.interrupt_processor.process_oauth_interrupt(
                interrupt_data["data"],
                timeout_seconds=300
            )
            return {"type": "oauth", "result": oauth_result}
            
        elif interrupt_type == "user_input_needed":
            # Handle user input request
            input_result = await self.interrupt_processor.process_user_input_interrupt(
                interrupt_data["data"],
                timeout_seconds=120
            )
            return {"type": "user_input", "result": input_result}
            
        elif interrupt_type == "approval_required":
            # Handle approval request
            approval_result = await self.interrupt_processor.process_approval_interrupt(
                interrupt_data["data"],
                timeout_seconds=300
            )
            return {"type": "approval", "result": approval_result}
        
        else:
            # Mock interrupt resolution for demo
            await asyncio.sleep(0.1)  # Simulate processing time
            return {
                "type": "mock",
                "result": {"status": "resolved", "user_choice": "yes"}
            }
    
    async def _generate_metrics_report(self, metrics: Any) -> Dict[str, Any]:
        """Generate comprehensive metrics report."""
        report = self.usage_exporter.generate_usage_report(
            metrics_list=[metrics],
            report_type="detailed"
        )
        
        # Add security metrics
        security_stats = {
            "policy_enforcement": self.policy_enforcer.get_policy_summary(),
            "permission_checks": len(self.permission_manager.user_permissions),
            "audit_events": self.audit_logger.get_audit_statistics(days_back=1)
        }
        
        report["security_metrics"] = security_stats
        
        return report
    
    async def validate_and_execute_tools(
        self,
        tool_calls: List[Dict[str, Any]],
        user_id: str,
        session_id: str
    ) -> Dict[str, Any]:
        """Validate and execute tools with advanced security."""
        # Advanced validation with security
        valid_calls, security_results = await self.advanced_validator.validate_tool_calls(
            tool_calls=tool_calls,
            available_tools={},  # Would be populated with actual tool schemas
            user_id=user_id,
            session_id=session_id,
            strict_mode=True
        )
        
        # Get validation summary
        validation_summary = self.advanced_validator.get_validation_summary(security_results)
        
        # Execute valid tools (mock execution)
        execution_results = []
        for tool_call in valid_calls:
            # Mock tool execution
            await asyncio.sleep(0.1)
            execution_results.append({
                "tool_name": tool_call.get("name"),
                "status": "success",
                "result": {"mock": "result"}
            })
            
            # Track execution
            self.metrics_tracker.track_tool_execution(
                session_id=session_id,
                tool_name=tool_call.get("name", "unknown"),
                execution_time_ms=100,
                success=True
            )
        
        return {
            "valid_calls": len(valid_calls),
            "total_calls": len(tool_calls),
            "validation_summary": validation_summary,
            "execution_results": execution_results,
            "security_results": [r.__dict__ for r in security_results]
        }


async def main():
    """Demonstrate Phase 3 production agent features."""
    print("🚀 Phase 3 Production Agent Demo")
    print("=" * 50)
    
    # Configuration
    config = {
        "user_id": "demo_user",
        "assistant_name": "ProductionBot",
        "persona_template": (
            "You are {{assistant_name}}, an advanced AI assistant with production capabilities. "
            "Current time: {{current_time}}. User: {{user_name}}. "
            "I have access to weather data, calculations, web search, and file operations. "
            "I follow strict security policies and track all interactions for compliance."
        ),
        "available_tools": [
            {
                "name": "weather_get",
                "description": "Get current weather information for any location worldwide",
                "category": "weather",
                "keywords": ["weather", "temperature", "forecast", "climate", "conditions"]
            },
            {
                "name": "calculator",
                "description": "Perform mathematical calculations and solve equations",
                "category": "math", 
                "keywords": ["calculate", "math", "compute", "arithmetic", "equation"]
            },
            {
                "name": "web_search",
                "description": "Search the internet for current information and news",
                "category": "search",
                "keywords": ["search", "find", "lookup", "web", "internet", "news"]
            }
        ],
        "pricing_config": {
            "gpt-4o-mini": {
                "input_cost_per_1k": 0.00015,
                "output_cost_per_1k": 0.0006
            }
        }
    }
    
    # User input
    user_input = {
        "query": "What's the weather like in San Francisco and can you calculate the temperature difference from yesterday?",
        "session_id": "demo_session_001",
        "user_id": "demo_user",
        "user_name": "Demo User",
        "conversation_context": {
            "turn_count": 1
        }
    }
    
    try:
        # Initialize agent
        print("🔧 Initializing production agent...")
        agent = ProductionReActAgent(config)
        
        # Execute workflow
        print("\n📋 Executing agent workflow...")
        result = await agent.execute_agent_workflow(user_input)
        
        # Display results
        print("\n✅ Execution completed successfully!")
        print(f"Session ID: {result['session_id']}")
        print(f"Checkpoint ID: {result['checkpoint']['checkpoint_id']}")
        
        # Metrics summary
        metrics = result['metrics']['usage_metrics']
        print(f"\n📊 Usage Metrics:")
        print(f"  - Total tokens: {metrics['tokens_used']}")
        print(f"  - Cost: ${metrics['cost_usd']:.4f}")
        print(f"  - Execution time: {metrics['execution_time_ms']}ms")
        print(f"  - Model calls: {metrics['model_calls_count']}")
        print(f"  - Tool calls: {metrics['tool_calls_count']}")
        
        # Security summary
        security_metrics = result['metrics']['report']['security_metrics']
        print(f"\n🔒 Security Summary:")
        print(f"  - Active policies: {security_metrics['policy_enforcement']['enabled_policies']}")
        print(f"  - Permission checks: {security_metrics['permission_checks']}")
        print(f"  - Audit events: {security_metrics['audit_events']['total_events']}")
        
        # Files generated
        files = result['metrics']['exported_files']
        print(f"\n📁 Generated files:")
        print(f"  - Metrics: {files['metrics']}")
        print(f"  - Report: {files['report']}")
        
        # Demonstrate tool validation
        print("\n🛠️ Demonstrating advanced tool validation...")
        tool_calls = [
            {
                "name": "weather_get",
                "arguments": {"location": "San Francisco"}
            },
            {
                "name": "calculator", 
                "arguments": {"expression": "75 - 68"}
            }
        ]
        
        validation_result = await agent.validate_and_execute_tools(
            tool_calls=tool_calls,
            user_id=user_input["user_id"],
            session_id=user_input["session_id"]
        )
        
        print(f"  - Valid tools: {validation_result['valid_calls']}/{validation_result['total_calls']}")
        print(f"  - Security risk: {validation_result['validation_summary']['security_risk_level']}")
        print(f"  - Executed successfully: {len(validation_result['execution_results'])}")
        
        print("\n🎉 Phase 3 production features demonstrated successfully!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        logger.error(f"Demo failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())