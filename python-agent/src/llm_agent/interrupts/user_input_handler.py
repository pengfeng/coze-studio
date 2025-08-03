"""User input handling for agent interrupts."""

import asyncio
import uuid
from typing import Any, Dict, Optional, List
from datetime import datetime, timedelta
from enum import Enum

from llm_agent.utils.exceptions import InterruptError, InterruptTimeoutError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class InputType(Enum):
    """Types of user input requests."""
    
    TEXT = "text"
    NUMBER = "number"
    BOOLEAN = "boolean"
    CHOICE = "choice"
    MULTI_CHOICE = "multi_choice"
    FILE = "file"
    DATE = "date"
    EMAIL = "email"
    URL = "url"


class UserInputHandler:
    """Handles user input requests during agent execution."""
    
    def __init__(self):
        """Initialize user input handler."""
        self._pending_requests: Dict[str, Dict[str, Any]] = {}
        self._responses: Dict[str, Any] = {}
        self._completion_events: Dict[str, asyncio.Event] = {}
        self._lock = asyncio.Lock()
        
    async def request_user_input(
        self,
        prompt: str,
        input_type: str = "text",
        validation_rules: Optional[Dict[str, Any]] = None,
        default_value: Optional[Any] = None,
        timeout_seconds: int = 300
    ) -> Dict[str, Any]:
        """
        Request input from user.
        
        Args:
            prompt: Prompt message for the user
            input_type: Type of input expected (text, number, choice, etc.)
            validation_rules: Optional validation rules
            default_value: Optional default value
            timeout_seconds: Maximum time to wait for input
            
        Returns:
            Dictionary with user input and metadata
            
        Raises:
            InterruptTimeoutError: If user doesn't respond within timeout
        """
        request_id = str(uuid.uuid4())
        
        try:
            # Create input request
            request_data = {
                "request_id": request_id,
                "prompt": prompt,
                "input_type": input_type,
                "validation_rules": validation_rules or {},
                "default_value": default_value,
                "created_at": datetime.utcnow(),
                "status": "pending"
            }
            
            async with self._lock:
                self._pending_requests[request_id] = request_data
                self._completion_events[request_id] = asyncio.Event()
            
            logger.info(f"Created user input request {request_id}: {prompt[:50]}...")
            
            # Wait for user response
            try:
                await asyncio.wait_for(
                    self._completion_events[request_id].wait(),
                    timeout=timeout_seconds
                )
            except asyncio.TimeoutError:
                raise InterruptTimeoutError(f"User input request {request_id} timed out")
            
            # Get response
            async with self._lock:
                if request_id not in self._responses:
                    raise InterruptError(f"No response found for request {request_id}")
                
                response = self._responses[request_id]
                
                # Validate response
                if validation_rules:
                    validation_result = self._validate_input(response["value"], input_type, validation_rules)
                    if not validation_result["valid"]:
                        raise InterruptError(f"Invalid input: {validation_result['error']}")
                
                logger.info(f"Completed user input request {request_id}")
                return response
                
        finally:
            # Cleanup
            async with self._lock:
                self._pending_requests.pop(request_id, None)
                self._responses.pop(request_id, None)
                self._completion_events.pop(request_id, None)
    
    async def request_approval(
        self,
        title: str,
        description: str,
        action_details: Dict[str, Any],
        timeout_seconds: int = 300
    ) -> Dict[str, Any]:
        """
        Request approval from user for an action.
        
        Args:
            title: Title of the approval request
            description: Description of what needs approval
            action_details: Details about the action requiring approval
            timeout_seconds: Maximum time to wait for approval
            
        Returns:
            Dictionary with approval decision and metadata
        """
        return await self.request_choice(
            prompt=f"{title}\n\n{description}",
            choices=[
                {"id": "approve", "label": "Approve", "description": "Approve this action"},
                {"id": "deny", "label": "Deny", "description": "Deny this action"},
                {"id": "modify", "label": "Modify", "description": "Request modifications"}
            ],
            context={"action_details": action_details},
            timeout_seconds=timeout_seconds
        )
    
    async def request_choice(
        self,
        prompt: str,
        choices: List[Dict[str, Any]],
        allow_multiple: bool = False,
        context: Optional[Dict[str, Any]] = None,
        timeout_seconds: int = 300
    ) -> Dict[str, Any]:
        """
        Request user to choose from a list of options.
        
        Args:
            prompt: Prompt message for the user
            choices: List of choice options with id, label, description
            allow_multiple: Whether multiple choices can be selected
            context: Optional context information
            timeout_seconds: Maximum time to wait for choice
            
        Returns:
            Dictionary with selected choice(s) and metadata
        """
        input_type = "multi_choice" if allow_multiple else "choice"
        validation_rules = {
            "choices": choices,
            "allow_multiple": allow_multiple
        }
        
        request_data = {
            "prompt": prompt,
            "choices": choices,
            "context": context or {}
        }
        
        response = await self.request_user_input(
            prompt=prompt,
            input_type=input_type,
            validation_rules=validation_rules,
            timeout_seconds=timeout_seconds
        )
        
        # Format choice response
        if allow_multiple:
            selected_ids = response["value"] if isinstance(response["value"], list) else [response["value"]]
            selected_choices = [
                choice for choice in choices 
                if choice["id"] in selected_ids
            ]
        else:
            selected_id = response["value"]
            selected_choices = [
                choice for choice in choices 
                if choice["id"] == selected_id
            ]
        
        return {
            "selected_choices": selected_choices,
            "selected_ids": [choice["id"] for choice in selected_choices],
            "prompt": prompt,
            "all_choices": choices,
            "context": context,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    async def provide_user_response(
        self,
        request_id: str,
        response_value: Any,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Provide response to a pending user input request.
        
        Args:
            request_id: ID of the request to respond to
            response_value: The user's response value
            metadata: Optional response metadata
        """
        async with self._lock:
            if request_id not in self._pending_requests:
                raise InterruptError(f"No pending request found with ID {request_id}")
            
            # Store response
            self._responses[request_id] = {
                "value": response_value,
                "metadata": metadata or {},
                "responded_at": datetime.utcnow().isoformat()
            }
            
            # Update request status
            self._pending_requests[request_id]["status"] = "completed"
            
            # Signal completion
            if request_id in self._completion_events:
                self._completion_events[request_id].set()
            
            logger.info(f"Received response for user input request {request_id}")
    
    def _validate_input(
        self,
        value: Any,
        input_type: str,
        validation_rules: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Validate user input against rules.
        
        Args:
            value: Input value to validate
            input_type: Expected input type
            validation_rules: Validation rules to apply
            
        Returns:
            Dictionary with validation result
        """
        try:
            # Type validation
            if input_type == "number":
                try:
                    float(value)
                except (ValueError, TypeError):
                    return {"valid": False, "error": "Value must be a number"}
            
            elif input_type == "boolean":
                if not isinstance(value, bool):
                    if str(value).lower() not in ["true", "false", "yes", "no", "1", "0"]:
                        return {"valid": False, "error": "Value must be true/false or yes/no"}
            
            elif input_type == "email":
                import re
                email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
                if not re.match(email_pattern, str(value)):
                    return {"valid": False, "error": "Invalid email format"}
            
            elif input_type == "url":
                from urllib.parse import urlparse
                try:
                    result = urlparse(str(value))
                    if not all([result.scheme, result.netloc]):
                        return {"valid": False, "error": "Invalid URL format"}
                except Exception:
                    return {"valid": False, "error": "Invalid URL format"}
            
            elif input_type == "choice":
                choices = validation_rules.get("choices", [])
                valid_ids = [choice["id"] for choice in choices]
                if value not in valid_ids:
                    return {"valid": False, "error": f"Choice must be one of: {valid_ids}"}
            
            elif input_type == "multi_choice":
                choices = validation_rules.get("choices", [])
                valid_ids = [choice["id"] for choice in choices]
                value_list = value if isinstance(value, list) else [value]
                for v in value_list:
                    if v not in valid_ids:
                        return {"valid": False, "error": f"All choices must be from: {valid_ids}"}
            
            # Length validation
            if "min_length" in validation_rules:
                if len(str(value)) < validation_rules["min_length"]:
                    return {"valid": False, "error": f"Minimum length is {validation_rules['min_length']}"}
            
            if "max_length" in validation_rules:
                if len(str(value)) > validation_rules["max_length"]:
                    return {"valid": False, "error": f"Maximum length is {validation_rules['max_length']}"}
            
            # Range validation for numbers
            if input_type == "number":
                num_value = float(value)
                if "min_value" in validation_rules and num_value < validation_rules["min_value"]:
                    return {"valid": False, "error": f"Minimum value is {validation_rules['min_value']}"}
                if "max_value" in validation_rules and num_value > validation_rules["max_value"]:
                    return {"valid": False, "error": f"Maximum value is {validation_rules['max_value']}"}
            
            # Pattern validation
            if "pattern" in validation_rules:
                import re
                if not re.match(validation_rules["pattern"], str(value)):
                    return {"valid": False, "error": "Value doesn't match required pattern"}
            
            return {"valid": True}
            
        except Exception as e:
            return {"valid": False, "error": f"Validation error: {e}"}
    
    async def get_pending_requests(self) -> List[Dict[str, Any]]:
        """Get list of pending user input requests."""
        async with self._lock:
            return [
                {
                    "request_id": request_id,
                    "prompt": request["prompt"],
                    "input_type": request["input_type"],
                    "created_at": request["created_at"].isoformat(),
                    "status": request["status"]
                }
                for request_id, request in self._pending_requests.items()
                if request["status"] == "pending"
            ]
    
    async def cancel_request(self, request_id: str) -> None:
        """Cancel a pending user input request."""
        async with self._lock:
            if request_id in self._pending_requests:
                self._pending_requests[request_id]["status"] = "cancelled"
                
                # Signal completion with cancellation
                if request_id in self._completion_events:
                    self._completion_events[request_id].set()
                
                logger.info(f"Cancelled user input request {request_id}")
    
    async def cleanup_old_requests(self, max_age_minutes: int = 60) -> int:
        """Clean up old completed/cancelled requests."""
        cutoff_time = datetime.utcnow() - timedelta(minutes=max_age_minutes)
        cleanup_count = 0
        
        async with self._lock:
            to_remove = []
            
            for request_id, request in self._pending_requests.items():
                if (request["status"] in ["completed", "cancelled", "timeout"] and 
                    request["created_at"] < cutoff_time):
                    to_remove.append(request_id)
            
            for request_id in to_remove:
                self._pending_requests.pop(request_id, None)
                self._responses.pop(request_id, None)
                self._completion_events.pop(request_id, None)
                cleanup_count += 1
        
        if cleanup_count > 0:
            logger.info(f"Cleaned up {cleanup_count} old user input requests")
        
        return cleanup_count