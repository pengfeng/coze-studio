"""Stream processing utilities for agent responses."""

import asyncio
from typing import Any, AsyncGenerator, Dict, List, Optional, Callable

from llm_agent.events.agent_events import AgentEvent, EventType
from llm_agent.utils.exceptions import StreamingError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class StreamProcessor:
    """
    Processes streaming events and manages event flow.
    
    Handles streaming event processing, buffering, and transformation
    for real-time agent responses.
    """
    
    def __init__(
        self,
        buffer_size: int = 100,
        flush_interval: float = 0.1,
        event_handlers: Optional[Dict[EventType, Callable]] = None
    ) -> None:
        """
        Initialize stream processor.
        
        Args:
            buffer_size: Maximum number of events to buffer
            flush_interval: Time interval for buffer flushing (seconds)
            event_handlers: Optional custom event handlers
        """
        self.buffer_size = buffer_size
        self.flush_interval = flush_interval
        self.event_handlers = event_handlers or {}
        
        # Processing state
        self._event_buffer: List[AgentEvent] = []
        self._is_processing = False
        self._flush_task: Optional[asyncio.Task] = None
        
        logger.debug(f"Initialized StreamProcessor with buffer_size={buffer_size}")
    
    async def process_stream(
        self,
        event_stream: AsyncGenerator[AgentEvent, None]
    ) -> AsyncGenerator[AgentEvent, None]:
        """
        Process streaming events with buffering and transformation.
        
        Args:
            event_stream: Input stream of agent events
            
        Yields:
            Processed agent events
            
        Raises:
            StreamingError: If stream processing fails
        """
        try:
            self._is_processing = True
            
            # Start buffer flush task
            self._flush_task = asyncio.create_task(self._flush_buffer_periodically())
            
            async for event in event_stream:
                processed_event = await self._process_event(event)
                if processed_event:
                    yield processed_event
            
            # Flush remaining events
            await self._flush_buffer()
            
        except Exception as e:
            error_msg = f"Failed to process stream: {e}"
            logger.error(error_msg)
            raise StreamingError(error_msg, cause=e)
        finally:
            self._is_processing = False
            if self._flush_task:
                self._flush_task.cancel()
    
    async def _process_event(self, event: AgentEvent) -> Optional[AgentEvent]:
        """
        Process a single event.
        
        Args:
            event: Event to process
            
        Returns:
            Processed event or None if filtered out
        """
        try:
            # Apply custom event handler if available
            if event.event_type in self.event_handlers:
                handler = self.event_handlers[event.event_type]
                return await handler(event)
            
            # Default processing based on event type
            if event.event_type == EventType.STREAM_DELTA:
                return await self._process_stream_delta(event)
            elif event.event_type == EventType.FUNCTION_CALL:
                return await self._process_function_call(event)
            elif event.event_type == EventType.TOOL_RESPONSE:
                return await self._process_tool_response(event)
            elif event.event_type == EventType.MODEL_ANSWER:
                return await self._process_model_answer(event)
            else:
                return event
                
        except Exception as e:
            logger.error(f"Failed to process event {event.event_type.value}: {e}")
            return event  # Return original event on error
    
    async def _process_stream_delta(self, event: AgentEvent) -> AgentEvent:
        """Process streaming delta events."""
        # Add to buffer for potential batching
        self._event_buffer.append(event)
        
        # If buffer is full, flush immediately
        if len(self._event_buffer) >= self.buffer_size:
            await self._flush_buffer()
        
        return event
    
    async def _process_function_call(self, event: AgentEvent) -> AgentEvent:
        """Process function call events."""
        # Function calls should be processed immediately
        logger.debug(f"Processing function call with {len(event.tool_calls or [])} tools")
        return event
    
    async def _process_tool_response(self, event: AgentEvent) -> AgentEvent:
        """Process tool response events."""
        # Tool responses should be processed immediately
        logger.debug(f"Processing tool response with {len(event.tool_results or [])} results")
        return event
    
    async def _process_model_answer(self, event: AgentEvent) -> AgentEvent:
        """Process model answer events."""
        # Model answers can be processed immediately
        content_length = len(event.content) if event.content else 0
        logger.debug(f"Processing model answer with {content_length} characters")
        return event
    
    async def _flush_buffer(self) -> None:
        """Flush the event buffer."""
        if not self._event_buffer:
            return
        
        try:
            # Process buffered events
            buffer_size = len(self._event_buffer)
            logger.debug(f"Flushing buffer with {buffer_size} events")
            
            # For now, just clear the buffer
            # In a more sophisticated implementation, you might:
            # - Batch similar events
            # - Compress repeated deltas
            # - Apply rate limiting
            
            self._event_buffer.clear()
            
        except Exception as e:
            logger.error(f"Failed to flush buffer: {e}")
    
    async def _flush_buffer_periodically(self) -> None:
        """Periodically flush the event buffer."""
        try:
            while self._is_processing:
                await asyncio.sleep(self.flush_interval)
                await self._flush_buffer()
        except asyncio.CancelledError:
            # Task was cancelled, flush one last time
            await self._flush_buffer()
        except Exception as e:
            logger.error(f"Error in periodic buffer flush: {e}")
    
    async def batch_events(
        self,
        events: List[AgentEvent],
        batch_size: int = 10
    ) -> AsyncGenerator[List[AgentEvent], None]:
        """
        Batch events for more efficient processing.
        
        Args:
            events: List of events to batch
            batch_size: Size of each batch
            
        Yields:
            Batches of events
        """
        try:
            for i in range(0, len(events), batch_size):
                batch = events[i:i + batch_size]
                yield batch
                
        except Exception as e:
            error_msg = f"Failed to batch events: {e}"
            logger.error(error_msg)
            raise StreamingError(error_msg, cause=e)
    
    async def filter_events(
        self,
        event_stream: AsyncGenerator[AgentEvent, None],
        event_types: List[EventType]
    ) -> AsyncGenerator[AgentEvent, None]:
        """
        Filter events by type.
        
        Args:
            event_stream: Input stream of events
            event_types: List of event types to include
            
        Yields:
            Filtered events
        """
        try:
            async for event in event_stream:
                if event.event_type in event_types:
                    yield event
                    
        except Exception as e:
            error_msg = f"Failed to filter events: {e}"
            logger.error(error_msg)
            raise StreamingError(error_msg, cause=e)
    
    async def transform_events(
        self,
        event_stream: AsyncGenerator[AgentEvent, None],
        transformer: Callable[[AgentEvent], AgentEvent]
    ) -> AsyncGenerator[AgentEvent, None]:
        """
        Transform events using a custom function.
        
        Args:
            event_stream: Input stream of events
            transformer: Function to transform events
            
        Yields:
            Transformed events
        """
        try:
            async for event in event_stream:
                transformed_event = transformer(event)
                if transformed_event:
                    yield transformed_event
                    
        except Exception as e:
            error_msg = f"Failed to transform events: {e}"
            logger.error(error_msg)
            raise StreamingError(error_msg, cause=e)
    
    async def merge_streams(
        self,
        *streams: AsyncGenerator[AgentEvent, None]
    ) -> AsyncGenerator[AgentEvent, None]:
        """
        Merge multiple event streams.
        
        Args:
            *streams: Event streams to merge
            
        Yields:
            Events from all streams in order of arrival
        """
        try:
            # Create tasks for each stream
            tasks = []
            for i, stream in enumerate(streams):
                task = asyncio.create_task(self._stream_to_queue(stream, i))
                tasks.append(task)
            
            # Use a queue to merge streams
            queue = asyncio.Queue()
            
            # Start all streams
            for task in tasks:
                asyncio.create_task(self._queue_events(task, queue))
            
            # Yield events as they arrive
            active_streams = len(streams)
            while active_streams > 0:
                try:
                    event, stream_id = await asyncio.wait_for(queue.get(), timeout=1.0)
                    if event is None:  # Stream ended
                        active_streams -= 1
                    else:
                        yield event
                except asyncio.TimeoutError:
                    continue
                    
        except Exception as e:
            error_msg = f"Failed to merge streams: {e}"
            logger.error(error_msg)
            raise StreamingError(error_msg, cause=e)
    
    async def _stream_to_queue(
        self,
        stream: AsyncGenerator[AgentEvent, None],
        stream_id: int
    ) -> AsyncGenerator[tuple, None]:
        """Convert stream to (event, stream_id) tuples."""
        try:
            async for event in stream:
                yield (event, stream_id)
            yield (None, stream_id)  # End marker
        except Exception as e:
            logger.error(f"Error in stream {stream_id}: {e}")
            yield (None, stream_id)
    
    async def _queue_events(self, task: asyncio.Task, queue: asyncio.Queue) -> None:
        """Queue events from a task."""
        try:
            async for item in task:
                await queue.put(item)
        except Exception as e:
            logger.error(f"Error queuing events: {e}")
    
    def add_event_handler(self, event_type: EventType, handler: Callable) -> None:
        """Add a custom event handler."""
        self.event_handlers[event_type] = handler
        logger.debug(f"Added handler for {event_type.value}")
    
    def remove_event_handler(self, event_type: EventType) -> None:
        """Remove an event handler."""
        if event_type in self.event_handlers:
            del self.event_handlers[event_type]
            logger.debug(f"Removed handler for {event_type.value}")
    
    def get_buffer_size(self) -> int:
        """Get current buffer size."""
        return len(self._event_buffer)
    
    def is_processing(self) -> bool:
        """Check if processor is currently processing."""
        return self._is_processing