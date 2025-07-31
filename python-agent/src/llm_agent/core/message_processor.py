"""Message processing and event handling for agent execution."""

import asyncio
from typing import Any, AsyncGenerator, Dict, List, Optional

from llm_agent.events.agent_events import AgentEvent, EventType, ToolCall, ToolResult
from llm_agent.core.agent_state import AgentState
from llm_agent.utils.exceptions import AgentError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class MessageProcessor:
    """
    Handles event processing and message routing for agent execution.
    
    Processes different types of events during agent execution including
    function calls, tool responses, model answers, and streaming deltas.
    """
    
    def __init__(self) -> None:
        """Initialize message processor."""
        logger.debug("Initialized MessageProcessor")
    
    async def process_function_call(
        self, 
        event: AgentEvent, 
        agent_state: AgentState
    ) -> None:
        """
        Process function call events from the LLM.
        
        Updates agent state with tool calls and prepares for tool execution.
        
        Args:
            event: Function call event containing tool calls
            agent_state: Current agent state
            
        Raises:
            AgentError: If event processing fails
        """
        try:
            if not event.tool_calls:
                raise AgentError("Function call event missing tool calls")
            
            # Add tool calls to agent state
            agent_state.set_tool_calls(event.tool_calls)
            
            # Add assistant message with tool calls
            agent_state.add_assistant_message(
                content="",  # No content for function calls
                tool_calls=event.tool_calls,
                metadata=event.metadata or {}
            )
            
            # Add event to execution history
            agent_state.add_event(event)
            
            logger.debug(f"Processed function call with {len(event.tool_calls)} tool calls")
            
        except Exception as e:
            error_msg = f"Failed to process function call: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)
    
    async def process_tool_response(
        self, 
        event: AgentEvent, 
        agent_state: AgentState
    ) -> None:
        """
        Process tool response events after tool execution.
        
        Updates agent state with tool results and prepares for LLM continuation.
        
        Args:
            event: Tool response event containing tool results
            agent_state: Current agent state
            
        Raises:
            AgentError: If event processing fails
        """
        try:
            if not event.tool_results:
                raise AgentError("Tool response event missing tool results")
            
            # Add tool response messages for each result
            for result in event.tool_results:
                agent_state.add_tool_message(
                    content=result.content,
                    tool_call_id=result.tool_call_id,
                    metadata={
                        "success": result.success,
                        "error": result.error,
                        **(result.metadata or {})
                    }
                )
            
            # Clear current tool calls
            agent_state.clear_tool_calls()
            
            # Add event to execution history
            agent_state.add_event(event)
            
            logger.debug(f"Processed tool response with {len(event.tool_results)} results")
            
        except Exception as e:
            error_msg = f"Failed to process tool response: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)
    
    async def process_model_answer(
        self, 
        event: AgentEvent, 
        agent_state: AgentState
    ) -> None:
        """
        Process model answer events from LLM text responses.
        
        Updates agent state with the LLM's text response.
        
        Args:
            event: Model answer event containing text response
            agent_state: Current agent state
            
        Raises:
            AgentError: If event processing fails
        """
        try:
            if not event.content:
                logger.warning("Model answer event has empty content")
                return
            
            # Add assistant message with the response
            agent_state.add_assistant_message(
                content=event.content,
                metadata=event.metadata or {}
            )
            
            # Add event to execution history
            agent_state.add_event(event)
            
            logger.debug(f"Processed model answer with {len(event.content)} characters")
            
        except Exception as e:
            error_msg = f"Failed to process model answer: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)
    
    async def process_knowledge_event(
        self, 
        event: AgentEvent, 
        agent_state: AgentState
    ) -> None:
        """
        Process knowledge retrieval events.
        
        Updates agent state with retrieved knowledge documents.
        
        Args:
            event: Knowledge event containing retrieved documents
            agent_state: Current agent state
            
        Raises:
            AgentError: If event processing fails
        """
        try:
            if not event.knowledge:
                logger.warning("Knowledge event has no documents")
                return
            
            # Update context variables with knowledge
            agent_state.update_context_variable(
                "retrieved_knowledge", 
                [doc.to_dict() for doc in event.knowledge]
            )
            
            # Add event to execution history
            agent_state.add_event(event)
            
            logger.debug(f"Processed knowledge event with {len(event.knowledge)} documents")
            
        except Exception as e:
            error_msg = f"Failed to process knowledge event: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)
    
    async def process_stream_delta(
        self, 
        event: AgentEvent, 
        agent_state: AgentState
    ) -> str:
        """
        Process streaming delta events.
        
        Handles incremental content updates during streaming responses.
        
        Args:
            event: Stream delta event containing partial content
            agent_state: Current agent state
            
        Returns:
            The delta content for immediate output
            
        Raises:
            AgentError: If event processing fails
        """
        try:
            if not event.content:
                return ""
            
            # Update context variable with accumulated content
            current_content = agent_state.get_context_variable("streaming_content", "")
            updated_content = current_content + event.content
            agent_state.update_context_variable("streaming_content", updated_content)
            
            logger.debug(f"Processed stream delta with {len(event.content)} characters")
            
            return event.content
            
        except Exception as e:
            error_msg = f"Failed to process stream delta: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)
    
    async def process_error_event(
        self, 
        event: AgentEvent, 
        agent_state: AgentState
    ) -> None:
        """
        Process error events.
        
        Updates agent state with error information.
        
        Args:
            event: Error event containing error details
            agent_state: Current agent state
        """
        try:
            # Add error to metadata
            agent_state.update_metadata("last_error", {
                "message": event.content,
                "metadata": event.metadata,
                "timestamp": event.timestamp.isoformat() if event.timestamp else None
            })
            
            # Add event to execution history
            agent_state.add_event(event)
            
            logger.error(f"Processed error event: {event.content}")
            
        except Exception as e:
            logger.error(f"Failed to process error event: {e}")
    
    async def handle_streaming_response(
        self, 
        stream: AsyncGenerator[str, None]
    ) -> AsyncGenerator[str, None]:
        """
        Handle streaming response processing.
        
        Processes streaming content and yields formatted chunks.
        
        Args:
            stream: Async generator of response chunks
            
        Yields:
            Processed response chunks
            
        Raises:
            AgentError: If streaming processing fails
        """
        try:
            accumulated_content = ""
            
            async for chunk in stream:
                if chunk:
                    accumulated_content += chunk
                    yield chunk
            
            logger.debug(f"Completed streaming response with {len(accumulated_content)} total characters")
            
        except Exception as e:
            error_msg = f"Failed to handle streaming response: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)
    
    async def process_event(
        self, 
        event: AgentEvent, 
        agent_state: AgentState
    ) -> Optional[str]:
        """
        Process any type of agent event.
        
        Routes events to appropriate processing methods based on event type.
        
        Args:
            event: Agent event to process
            agent_state: Current agent state
            
        Returns:
            Optional content for immediate output (for stream deltas)
            
        Raises:
            AgentError: If event processing fails
        """
        try:
            if event.event_type == EventType.FUNCTION_CALL:
                await self.process_function_call(event, agent_state)
                
            elif event.event_type == EventType.TOOL_RESPONSE:
                await self.process_tool_response(event, agent_state)
                
            elif event.event_type == EventType.MODEL_ANSWER:
                await self.process_model_answer(event, agent_state)
                
            elif event.event_type == EventType.KNOWLEDGE:
                await self.process_knowledge_event(event, agent_state)
                
            elif event.event_type == EventType.STREAM_DELTA:
                return await self.process_stream_delta(event, agent_state)
                
            elif event.event_type == EventType.ERROR:
                await self.process_error_event(event, agent_state)
                
            else:
                logger.warning(f"Unknown event type: {event.event_type}")
            
            return None
            
        except Exception as e:
            error_msg = f"Failed to process event {event.event_type.value}: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)
    
    async def batch_process_events(
        self, 
        events: List[AgentEvent], 
        agent_state: AgentState
    ) -> List[Optional[str]]:
        """
        Process multiple events in batch.
        
        Efficiently processes multiple events while maintaining order.
        
        Args:
            events: List of events to process
            agent_state: Current agent state
            
        Returns:
            List of optional content outputs from processed events
            
        Raises:
            AgentError: If batch processing fails
        """
        try:
            results = []
            
            for event in events:
                result = await self.process_event(event, agent_state)
                results.append(result)
            
            logger.debug(f"Batch processed {len(events)} events")
            return results
            
        except Exception as e:
            error_msg = f"Failed to batch process events: {e}"
            logger.error(error_msg)
            raise AgentError(error_msg, cause=e)