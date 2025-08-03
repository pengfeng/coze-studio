"""Core interrupt handling system for agent execution."""

import asyncio
from enum import Enum
from typing import Any, Dict, List, Optional, AsyncGenerator, Callable, Union
from datetime import datetime, timedelta
from dataclasses import dataclass

from llm_agent.utils.exceptions import InterruptError, InterruptTimeoutError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class InterruptType(Enum):
    """Types of interrupts that can occur during agent execution."""
    
    OAUTH_REQUIRED = "oauth_required"
    USER_INPUT_NEEDED = "user_input_needed"
    APPROVAL_REQUIRED = "approval_required"
    ERROR_RECOVERY = "error_recovery"


class InterruptReason(Enum):
    """Specific reasons for interrupts."""
    
    OAUTH_FLOW = "oauth_flow"
    USER_CONFIRMATION = "user_confirmation"
    PERMISSION_REQUEST = "permission_request"
    ERROR_RECOVERY = "error_recovery"
    RATE_LIMIT = "rate_limit"
    MANUAL_INTERVENTION = "manual_intervention"


@dataclass
class InterruptStatus:
    """Status of an interrupt request."""
    
    interrupt_id: str
    reason: InterruptReason
    status: str  # "pending", "in_progress", "resolved", "timeout", "failed"
    created_at: datetime
    updated_at: datetime
    data: Dict[str, Any]
    resolution_data: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "interrupt_id": self.interrupt_id,
            "reason": self.reason.value,
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "data": self.data,
            "resolution_data": self.resolution_data,
            "error_message": self.error_message
        }


class InterruptHandler:
    """Handles interactive flows requiring user intervention during agent execution."""
    
    def __init__(self):
        """Initialize interrupt handler."""
        self._pending_interrupts: Dict[str, InterruptStatus] = {}
        self._resolution_callbacks: Dict[str, asyncio.Event] = {}
        self._lock = asyncio.Lock()
        
    async def create_interrupt(
        self,
        interrupt_id: str,
        reason: InterruptReason,
        data: Dict[str, Any],
        timeout_seconds: int = 300
    ) -> InterruptStatus:
        """
        Create a new interrupt request.
        
        Args:
            interrupt_id: Unique identifier for the interrupt
            reason: Reason for the interrupt
            data: Context data for the interrupt
            timeout_seconds: Maximum time to wait for resolution
            
        Returns:
            InterruptStatus object
        """
        async with self._lock:
            now = datetime.utcnow()
            
            status = InterruptStatus(
                interrupt_id=interrupt_id,
                reason=reason,
                status="pending",
                created_at=now,
                updated_at=now,
                data=data
            )
            
            self._pending_interrupts[interrupt_id] = status
            self._resolution_callbacks[interrupt_id] = asyncio.Event()
            
            logger.info(f"Created interrupt {interrupt_id} ({reason.value})")
            return status
    
    async def resolve_interrupt(
        self,
        interrupt_id: str,
        resolution_data: Dict[str, Any]
    ) -> None:
        """
        Resolve a pending interrupt.
        
        Args:
            interrupt_id: Interrupt to resolve
            resolution_data: Data from interrupt resolution
        """
        async with self._lock:
            if interrupt_id not in self._pending_interrupts:
                raise InterruptError(f"Interrupt {interrupt_id} not found")
            
            status = self._pending_interrupts[interrupt_id]
            status.status = "resolved"
            status.updated_at = datetime.utcnow()
            status.resolution_data = resolution_data
            
            # Signal waiting coroutines
            if interrupt_id in self._resolution_callbacks:
                self._resolution_callbacks[interrupt_id].set()
            
            logger.info(f"Resolved interrupt {interrupt_id}")
    
    async def fail_interrupt(
        self,
        interrupt_id: str,
        error_message: str
    ) -> None:
        """
        Mark an interrupt as failed.
        
        Args:
            interrupt_id: Interrupt to fail
            error_message: Error description
        """
        async with self._lock:
            if interrupt_id not in self._pending_interrupts:
                raise InterruptError(f"Interrupt {interrupt_id} not found")
            
            status = self._pending_interrupts[interrupt_id]
            status.status = "failed"
            status.updated_at = datetime.utcnow()
            status.error_message = error_message
            
            # Signal waiting coroutines
            if interrupt_id in self._resolution_callbacks:
                self._resolution_callbacks[interrupt_id].set()
            
            logger.warning(f"Failed interrupt {interrupt_id}: {error_message}")
    
    async def wait_for_resolution(
        self,
        interrupt_id: str,
        timeout_seconds: int = 300
    ) -> Dict[str, Any]:
        """
        Wait for an interrupt to be resolved.
        
        Args:
            interrupt_id: Interrupt to wait for
            timeout_seconds: Maximum time to wait
            
        Returns:
            Resolution data
            
        Raises:
            InterruptTimeoutError: If timeout occurs
            InterruptError: If interrupt fails
        """
        if interrupt_id not in self._pending_interrupts:
            raise InterruptError(f"Interrupt {interrupt_id} not found")
        
        try:
            # Wait for resolution with timeout
            event = self._resolution_callbacks.get(interrupt_id)
            if not event:
                raise InterruptError(f"No callback event for interrupt {interrupt_id}")
            
            await asyncio.wait_for(event.wait(), timeout=timeout_seconds)
            
            # Check final status
            status = self._pending_interrupts[interrupt_id]
            
            if status.status == "resolved":
                return status.resolution_data or {}
            elif status.status == "failed":
                raise InterruptError(f"Interrupt failed: {status.error_message}")
            else:
                raise InterruptError(f"Interrupt in unexpected state: {status.status}")
                
        except asyncio.TimeoutError:
            # Mark as timeout
            async with self._lock:
                status = self._pending_interrupts[interrupt_id]
                status.status = "timeout"
                status.updated_at = datetime.utcnow()
            
            raise InterruptTimeoutError(f"Interrupt {interrupt_id} timed out after {timeout_seconds}s")
        
        finally:
            # Cleanup
            async with self._lock:
                self._pending_interrupts.pop(interrupt_id, None)
                self._resolution_callbacks.pop(interrupt_id, None)
    
    async def get_interrupt_status(self, interrupt_id: str) -> Optional[InterruptStatus]:
        """Get status of an interrupt."""
        return self._pending_interrupts.get(interrupt_id)
    
    async def list_pending_interrupts(self) -> List[InterruptStatus]:
        """List all pending interrupts."""
        return [
            status for status in self._pending_interrupts.values()
            if status.status in ["pending", "in_progress"]
        ]
    
    async def cleanup_old_interrupts(self, max_age_minutes: int = 60) -> int:
        """Clean up old resolved/failed interrupts."""
        cutoff_time = datetime.utcnow() - timedelta(minutes=max_age_minutes)
        cleanup_count = 0
        
        async with self._lock:
            to_remove = []
            
            for interrupt_id, status in self._pending_interrupts.items():
                if (status.status in ["resolved", "failed", "timeout"] and 
                    status.updated_at < cutoff_time):
                    to_remove.append(interrupt_id)
            
            for interrupt_id in to_remove:
                self._pending_interrupts.pop(interrupt_id, None)
                self._resolution_callbacks.pop(interrupt_id, None)
                cleanup_count += 1
        
        if cleanup_count > 0:
            logger.info(f"Cleaned up {cleanup_count} old interrupts")
        
        return cleanup_count


async def interrupt_handler(
    interrupt_reason: InterruptReason,
    context_data: Dict[str, Any],
    callback_url: Optional[str] = None,
    timeout_seconds: int = 300,
    notification_callback: Optional[Callable] = None
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Handle OAuth flows, user input requests, and other execution interrupts.
    
    Manages complex interrupt scenarios that require external interaction
    or user intervention. Provides status updates and handles timeout
    scenarios gracefully.
    
    Args:
        interrupt_reason: Type of interrupt requiring handling
        context_data: Relevant context and state data for the interrupt
        callback_url: Optional URL for external callback handling
        timeout_seconds: Maximum time to wait for interrupt resolution
        notification_callback: Optional function to call for status updates
        
    Yields:
        Status updates and progress information during interrupt handling
        
    Returns:
        Final resolution data when interrupt is successfully handled
        
    Raises:
        InterruptTimeoutError: If interrupt isn't resolved within timeout
        InterruptError: If interrupt handling fails
    """
    handler = InterruptHandler()
    
    # Generate unique interrupt ID
    import uuid
    interrupt_id = str(uuid.uuid4())
    
    try:
        # Create interrupt
        status = await handler.create_interrupt(
            interrupt_id=interrupt_id,
            reason=interrupt_reason,
            data=context_data,
            timeout_seconds=timeout_seconds
        )
        
        # Yield initial status
        yield {
            "type": "interrupt_created",
            "interrupt_id": interrupt_id,
            "reason": interrupt_reason.value,
            "status": status.to_dict(),
            "callback_url": callback_url
        }
        
        # Notify callback if provided
        if notification_callback:
            try:
                await notification_callback({
                    "event": "interrupt_created",
                    "interrupt_id": interrupt_id,
                    "data": context_data
                })
            except Exception as e:
                logger.warning(f"Notification callback failed: {e}")
        
        # Yield periodic status updates while waiting
        start_time = datetime.utcnow()
        update_interval = min(30, timeout_seconds // 10)  # Update every 30s or 10% of timeout
        
        while True:
            try:
                # Wait for resolution with shorter timeout for updates
                resolution_data = await handler.wait_for_resolution(
                    interrupt_id, 
                    timeout_seconds=update_interval
                )
                
                # Successfully resolved
                yield {
                    "type": "interrupt_resolved",
                    "interrupt_id": interrupt_id,
                    "resolution_data": resolution_data,
                    "duration_seconds": (datetime.utcnow() - start_time).total_seconds()
                }
                
                # End of generator - no explicit return needed for async generators
                
            except InterruptTimeoutError:
                # Check if we've exceeded the total timeout
                elapsed = (datetime.utcnow() - start_time).total_seconds()
                
                if elapsed >= timeout_seconds:
                    yield {
                        "type": "interrupt_timeout",
                        "interrupt_id": interrupt_id,
                        "timeout_seconds": timeout_seconds
                    }
                    raise InterruptTimeoutError(f"Interrupt {interrupt_id} timed out")
                
                # Yield status update
                current_status = await handler.get_interrupt_status(interrupt_id)
                if current_status:
                    yield {
                        "type": "interrupt_status_update",
                        "interrupt_id": interrupt_id,
                        "status": current_status.to_dict(),
                        "elapsed_seconds": elapsed,
                        "remaining_seconds": timeout_seconds - elapsed
                    }
            
            except InterruptError as e:
                yield {
                    "type": "interrupt_failed",
                    "interrupt_id": interrupt_id,
                    "error": str(e)
                }
                raise
                
    except Exception as e:
        logger.error(f"Interrupt handling failed: {e}")
        yield {
            "type": "interrupt_error",
            "interrupt_id": interrupt_id,
            "error": str(e)
        }
        raise InterruptError(f"Interrupt handling failed: {e}", cause=e)