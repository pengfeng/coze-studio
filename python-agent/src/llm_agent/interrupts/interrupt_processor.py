"""Interrupt processing for agent execution flows."""

import asyncio
from typing import Any, Dict, Optional, AsyncGenerator, List
from datetime import datetime
from enum import Enum

from llm_agent.core.agent_state import AgentState
from llm_agent.interrupts.interrupt_handler import InterruptHandler, InterruptReason, InterruptStatus
from llm_agent.interrupts.oauth_handler import OAuthHandler
from llm_agent.interrupts.user_input_handler import UserInputHandler
from llm_agent.utils.exceptions import InterruptError, InterruptTimeoutError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class InterruptProcessor:
    """
    Processes various types of interrupts during agent execution.
    
    Coordinates different interrupt handlers and manages the overall
    interrupt resolution workflow.
    """
    
    def __init__(self):
        """Initialize interrupt processor."""
        self.interrupt_handler = InterruptHandler()
        self.oauth_handler = OAuthHandler()
        self.user_input_handler = UserInputHandler()
        
    async def process_oauth_interrupt(
        self,
        interrupt_data: Dict[str, Any],
        timeout_seconds: int = 300
    ) -> Dict[str, Any]:
        """
        Process OAuth flow interrupt.
        
        Args:
            interrupt_data: OAuth flow context data
            timeout_seconds: Maximum time to wait for OAuth completion
            
        Returns:
            OAuth tokens and user information
        """
        try:
            interrupt_id = f"oauth_{datetime.utcnow().timestamp()}"
            
            # Create interrupt
            status = await self.interrupt_handler.create_interrupt(
                interrupt_id=interrupt_id,
                reason=InterruptReason.OAUTH_FLOW,
                data=interrupt_data,
                timeout_seconds=timeout_seconds
            )
            
            # Start OAuth flow
            oauth_result = await self.oauth_handler.start_oauth_flow(
                provider=interrupt_data.get("provider", "oauth2"),
                scopes=interrupt_data.get("scopes", []),
                redirect_uri=interrupt_data.get("redirect_uri"),
                state=interrupt_id
            )
            
            # Update interrupt with OAuth URL
            await self.interrupt_handler.resolve_interrupt(
                interrupt_id,
                {
                    "oauth_url": oauth_result["authorization_url"],
                    "state": oauth_result["state"],
                    "expires_at": oauth_result.get("expires_at")
                }
            )
            
            logger.info(f"OAuth interrupt processed: {interrupt_id}")
            return oauth_result
            
        except Exception as e:
            logger.error(f"OAuth interrupt processing failed: {e}")
            raise InterruptError(f"OAuth interrupt failed: {e}", cause=e)
    
    async def process_user_input_interrupt(
        self,
        interrupt_data: Dict[str, Any],
        timeout_seconds: int = 300
    ) -> Dict[str, Any]:
        """
        Process user input request interrupt.
        
        Args:
            interrupt_data: User input request context
            timeout_seconds: Maximum time to wait for user response
            
        Returns:
            User input data
        """
        try:
            interrupt_id = f"input_{datetime.utcnow().timestamp()}"
            
            # Create interrupt
            status = await self.interrupt_handler.create_interrupt(
                interrupt_id=interrupt_id,
                reason=InterruptReason.USER_CONFIRMATION,
                data=interrupt_data,
                timeout_seconds=timeout_seconds
            )
            
            # Process user input request
            input_result = await self.user_input_handler.request_user_input(
                prompt=interrupt_data.get("prompt", "Please provide input"),
                input_type=interrupt_data.get("input_type", "text"),
                validation_rules=interrupt_data.get("validation", {}),
                timeout_seconds=timeout_seconds
            )
            
            # Resolve interrupt
            await self.interrupt_handler.resolve_interrupt(interrupt_id, input_result)
            
            logger.info(f"User input interrupt processed: {interrupt_id}")
            return input_result
            
        except Exception as e:
            logger.error(f"User input interrupt processing failed: {e}")
            raise InterruptError(f"User input interrupt failed: {e}", cause=e)
    
    async def process_approval_interrupt(
        self,
        interrupt_data: Dict[str, Any],
        timeout_seconds: int = 300
    ) -> Dict[str, Any]:
        """
        Process approval request interrupt.
        
        Args:
            interrupt_data: Approval request context
            timeout_seconds: Maximum time to wait for approval
            
        Returns:
            Approval decision and metadata
        """
        try:
            interrupt_id = f"approval_{datetime.utcnow().timestamp()}"
            
            # Create interrupt
            status = await self.interrupt_handler.create_interrupt(
                interrupt_id=interrupt_id,
                reason=InterruptReason.PERMISSION_REQUEST,
                data=interrupt_data,
                timeout_seconds=timeout_seconds
            )
            
            # Process approval request
            approval_result = await self.user_input_handler.request_approval(
                title=interrupt_data.get("title", "Approval Required"),
                description=interrupt_data.get("description", "Please approve this action"),
                action_details=interrupt_data.get("action_details", {}),
                timeout_seconds=timeout_seconds
            )
            
            # Resolve interrupt
            await self.interrupt_handler.resolve_interrupt(interrupt_id, approval_result)
            
            logger.info(f"Approval interrupt processed: {interrupt_id}")
            return approval_result
            
        except Exception as e:
            logger.error(f"Approval interrupt processing failed: {e}")
            raise InterruptError(f"Approval interrupt failed: {e}", cause=e)
    
    async def process_error_recovery_interrupt(
        self,
        interrupt_data: Dict[str, Any],
        timeout_seconds: int = 300
    ) -> Dict[str, Any]:
        """
        Process error recovery interrupt.
        
        Args:
            interrupt_data: Error context and recovery options
            timeout_seconds: Maximum time to wait for recovery action
            
        Returns:
            Recovery action decision
        """
        try:
            interrupt_id = f"recovery_{datetime.utcnow().timestamp()}"
            
            # Create interrupt
            status = await self.interrupt_handler.create_interrupt(
                interrupt_id=interrupt_id,
                reason=InterruptReason.ERROR_RECOVERY,
                data=interrupt_data,
                timeout_seconds=timeout_seconds
            )
            
            # Process error recovery
            recovery_options = interrupt_data.get("recovery_options", [
                {"id": "retry", "label": "Retry", "description": "Retry the failed operation"},
                {"id": "skip", "label": "Skip", "description": "Skip this step and continue"},
                {"id": "abort", "label": "Abort", "description": "Stop execution"}
            ])
            
            recovery_result = await self.user_input_handler.request_choice(
                prompt=f"Error occurred: {interrupt_data.get('error_message', 'Unknown error')}",
                choices=recovery_options,
                timeout_seconds=timeout_seconds
            )
            
            # Resolve interrupt
            await self.interrupt_handler.resolve_interrupt(interrupt_id, recovery_result)
            
            logger.info(f"Error recovery interrupt processed: {interrupt_id}")
            return recovery_result
            
        except Exception as e:
            logger.error(f"Error recovery interrupt processing failed: {e}")
            raise InterruptError(f"Error recovery interrupt failed: {e}", cause=e)
    
    async def get_pending_interrupts(self) -> List[InterruptStatus]:
        """Get list of pending interrupts."""
        return await self.interrupt_handler.list_pending_interrupts()
    
    async def resolve_interrupt_by_id(
        self,
        interrupt_id: str,
        resolution_data: Dict[str, Any]
    ) -> None:
        """Resolve a specific interrupt by ID."""
        await self.interrupt_handler.resolve_interrupt(interrupt_id, resolution_data)
    
    async def fail_interrupt_by_id(
        self,
        interrupt_id: str,
        error_message: str
    ) -> None:
        """Fail a specific interrupt by ID."""
        await self.interrupt_handler.fail_interrupt(interrupt_id, error_message)


async def process_interrupts(
    interrupt_event: Dict[str, Any],
    agent_state: AgentState,
    timeout_seconds: int = 300
) -> AsyncGenerator[Dict[str, Any], None]:
    """
    Handle interactive flows requiring user intervention during agent execution.
    
    Manages OAuth flows, user input requests, approval dialogs, and error
    recovery scenarios. Supports resumable execution after interrupt resolution.
    
    Args:
        interrupt_event: Event data containing interrupt type and context
        agent_state: Current agent execution state for context preservation
        timeout_seconds: Maximum time to wait for user response
        
    Yields:
        Status updates and user interface events during interrupt handling
        
    Returns:
        Final resolution data when interrupt is resolved
        
    Raises:
        TimeoutError: If user doesn't respond within timeout
        InterruptError: If interrupt cannot be resolved
    """
    processor = InterruptProcessor()
    
    interrupt_type = interrupt_event.get("type")
    interrupt_data = interrupt_event.get("data", {})
    
    # Add agent context to interrupt data
    interrupt_data["agent_session_id"] = agent_state.session_id
    interrupt_data["agent_user_id"] = agent_state.user_id
    interrupt_data["conversation_context"] = {
        "message_count": agent_state.get_message_count(),
        "turn_count": agent_state.turn_count,
        "last_message": agent_state.get_last_message().to_dict() if agent_state.get_last_message() else None
    }
    
    try:
        yield {
            "type": "interrupt_started",
            "interrupt_type": interrupt_type,
            "agent_session": agent_state.session_id,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        # Route to appropriate interrupt handler
        if interrupt_type == "oauth_required":
            result = await processor.process_oauth_interrupt(interrupt_data, timeout_seconds)
            
        elif interrupt_type == "user_input_needed":
            result = await processor.process_user_input_interrupt(interrupt_data, timeout_seconds)
            
        elif interrupt_type == "approval_required":
            result = await processor.process_approval_interrupt(interrupt_data, timeout_seconds)
            
        elif interrupt_type == "error_recovery":
            result = await processor.process_error_recovery_interrupt(interrupt_data, timeout_seconds)
            
        else:
            raise InterruptError(f"Unknown interrupt type: {interrupt_type}")
        
        yield {
            "type": "interrupt_resolved",
            "interrupt_type": interrupt_type,
            "result": result,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        # Update agent state with interrupt resolution
        agent_state.update_metadata("last_interrupt", {
            "type": interrupt_type,
            "resolved_at": datetime.utcnow().isoformat(),
            "result": result
        })
        
        # End of generator - no explicit return needed for async generators
        
    except InterruptTimeoutError as e:
        yield {
            "type": "interrupt_timeout",
            "interrupt_type": interrupt_type,
            "timeout_seconds": timeout_seconds,
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }
        raise
        
    except Exception as e:
        yield {
            "type": "interrupt_failed",
            "interrupt_type": interrupt_type,
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }
        
        # Update agent state with interrupt failure
        agent_state.update_metadata("last_interrupt", {
            "type": interrupt_type,
            "failed_at": datetime.utcnow().isoformat(),
            "error": str(e)
        })
        
        raise InterruptError(f"Interrupt processing failed: {e}", cause=e)