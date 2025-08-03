"""OAuth flow handling for agent interrupts."""

import asyncio
import uuid
import hashlib
import base64
from typing import Any, Dict, Optional, List
from datetime import datetime, timedelta
from urllib.parse import urlencode, parse_qs, urlparse

from llm_agent.utils.exceptions import InterruptError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class OAuthHandler:
    """Handles OAuth flows for agent tool authentication."""
    
    def __init__(self):
        """Initialize OAuth handler."""
        self._pending_flows: Dict[str, Dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        
    async def start_oauth_flow(
        self,
        provider: str,
        scopes: List[str],
        redirect_uri: Optional[str] = None,
        state: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Start an OAuth authorization flow.
        
        Args:
            provider: OAuth provider identifier
            scopes: List of requested scopes
            redirect_uri: OAuth redirect URI
            state: Optional state parameter for security
            
        Returns:
            Dictionary with authorization URL and flow metadata
        """
        try:
            # Generate state if not provided
            if not state:
                state = str(uuid.uuid4())
            
            # Generate PKCE challenge for enhanced security
            code_verifier = self._generate_code_verifier()
            code_challenge = self._generate_code_challenge(code_verifier)
            
            # Store flow metadata
            flow_data = {
                "provider": provider,
                "scopes": scopes,
                "redirect_uri": redirect_uri,
                "state": state,
                "code_verifier": code_verifier,
                "code_challenge": code_challenge,
                "created_at": datetime.utcnow(),
                "status": "authorization_pending"
            }
            
            async with self._lock:
                self._pending_flows[state] = flow_data
            
            # Build authorization URL based on provider
            auth_url = self._build_authorization_url(
                provider=provider,
                scopes=scopes,
                redirect_uri=redirect_uri,
                state=state,
                code_challenge=code_challenge
            )
            
            logger.info(f"Started OAuth flow for {provider} with state {state}")
            
            return {
                "authorization_url": auth_url,
                "state": state,
                "provider": provider,
                "expires_at": (datetime.utcnow() + timedelta(minutes=10)).isoformat(),
                "instructions": f"Please visit the authorization URL to authenticate with {provider}"
            }
            
        except Exception as e:
            raise InterruptError(f"Failed to start OAuth flow: {e}", cause=e)
    
    async def handle_oauth_callback(
        self,
        callback_url: str,
        state: str
    ) -> Dict[str, Any]:
        """
        Handle OAuth callback and exchange code for tokens.
        
        Args:
            callback_url: Full callback URL with authorization code
            state: State parameter to validate the flow
            
        Returns:
            Token response with access token and metadata
        """
        try:
            # Validate state
            async with self._lock:
                if state not in self._pending_flows:
                    raise InterruptError(f"Invalid or expired OAuth state: {state}")
                
                flow_data = self._pending_flows[state]
            
            # Parse callback URL
            parsed_url = urlparse(callback_url)
            query_params = parse_qs(parsed_url.query)
            
            # Check for authorization code
            if "code" not in query_params:
                error = query_params.get("error", ["unknown_error"])[0]
                error_description = query_params.get("error_description", [""])[0]
                raise InterruptError(f"OAuth authorization failed: {error} - {error_description}")
            
            authorization_code = query_params["code"][0]
            
            # Exchange code for tokens
            token_response = await self._exchange_code_for_tokens(
                provider=flow_data["provider"],
                authorization_code=authorization_code,
                code_verifier=flow_data["code_verifier"],
                redirect_uri=flow_data["redirect_uri"]
            )
            
            # Update flow status
            async with self._lock:
                flow_data["status"] = "completed"
                flow_data["completed_at"] = datetime.utcnow()
                flow_data["token_response"] = token_response
            
            logger.info(f"Completed OAuth flow for {flow_data['provider']}")
            
            return {
                "access_token": token_response.get("access_token"),
                "refresh_token": token_response.get("refresh_token"),
                "token_type": token_response.get("token_type", "Bearer"),
                "expires_in": token_response.get("expires_in"),
                "scope": token_response.get("scope"),
                "provider": flow_data["provider"],
                "user_info": await self._get_user_info(
                    provider=flow_data["provider"],
                    access_token=token_response.get("access_token")
                )
            }
            
        except InterruptError:
            raise
        except Exception as e:
            raise InterruptError(f"OAuth callback handling failed: {e}", cause=e)
        
        finally:
            # Cleanup completed flow
            async with self._lock:
                self._pending_flows.pop(state, None)
    
    def _generate_code_verifier(self) -> str:
        """Generate PKCE code verifier."""
        return base64.urlsafe_b64encode(uuid.uuid4().bytes).decode('utf-8').rstrip('=')
    
    def _generate_code_challenge(self, code_verifier: str) -> str:
        """Generate PKCE code challenge."""
        digest = hashlib.sha256(code_verifier.encode('utf-8')).digest()
        return base64.urlsafe_b64encode(digest).decode('utf-8').rstrip('=')
    
    def _build_authorization_url(
        self,
        provider: str,
        scopes: List[str],
        redirect_uri: Optional[str],
        state: str,
        code_challenge: str
    ) -> str:
        """Build provider-specific authorization URL."""
        
        # Provider configurations
        provider_configs = {
            "google": {
                "auth_url": "https://accounts.google.com/o/oauth2/v2/auth",
                "client_id": "your-google-client-id",  # Should be configurable
            },
            "github": {
                "auth_url": "https://github.com/login/oauth/authorize",
                "client_id": "your-github-client-id",  # Should be configurable
            },
            "microsoft": {
                "auth_url": "https://login.microsoftonline.com/common/oauth2/v2.0/authorize",
                "client_id": "your-microsoft-client-id",  # Should be configurable
            },
            "oauth2": {
                "auth_url": "https://oauth.example.com/authorize",  # Generic OAuth2
                "client_id": "your-oauth2-client-id",  # Should be configurable
            }
        }
        
        config = provider_configs.get(provider, provider_configs["oauth2"])
        
        params = {
            "response_type": "code",
            "client_id": config["client_id"],
            "scope": " ".join(scopes),
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256"
        }
        
        if redirect_uri:
            params["redirect_uri"] = redirect_uri
        
        return f"{config['auth_url']}?{urlencode(params)}"
    
    async def _exchange_code_for_tokens(
        self,
        provider: str,
        authorization_code: str,
        code_verifier: str,
        redirect_uri: Optional[str]
    ) -> Dict[str, Any]:
        """Exchange authorization code for tokens."""
        
        # This is a simplified mock implementation
        # In production, this would make HTTP requests to the token endpoint
        
        # Simulate token response
        await asyncio.sleep(0.1)  # Simulate network delay
        
        return {
            "access_token": f"mock_access_token_{uuid.uuid4().hex[:16]}",
            "refresh_token": f"mock_refresh_token_{uuid.uuid4().hex[:16]}",
            "token_type": "Bearer",
            "expires_in": 3600,
            "scope": "read write"
        }
    
    async def _get_user_info(
        self,
        provider: str,
        access_token: str
    ) -> Dict[str, Any]:
        """Get user information using access token."""
        
        # This is a simplified mock implementation
        # In production, this would make HTTP requests to the user info endpoint
        
        await asyncio.sleep(0.1)  # Simulate network delay
        
        return {
            "id": f"user_{uuid.uuid4().hex[:8]}",
            "name": "Mock User",
            "email": "user@example.com",
            "provider": provider,
            "verified": True
        }
    
    async def refresh_token(
        self,
        provider: str,
        refresh_token: str
    ) -> Dict[str, Any]:
        """Refresh an expired access token."""
        
        # Mock implementation
        await asyncio.sleep(0.1)
        
        return {
            "access_token": f"refreshed_access_token_{uuid.uuid4().hex[:16]}",
            "refresh_token": refresh_token,  # Usually the same or new
            "token_type": "Bearer",
            "expires_in": 3600
        }
    
    async def revoke_token(
        self,
        provider: str,
        token: str,
        token_type: str = "access_token"
    ) -> bool:
        """Revoke an access or refresh token."""
        
        # Mock implementation
        await asyncio.sleep(0.1)
        logger.info(f"Revoked {token_type} for {provider}")
        return True
    
    async def get_pending_flows(self) -> List[Dict[str, Any]]:
        """Get list of pending OAuth flows."""
        async with self._lock:
            return [
                {
                    "state": state,
                    "provider": flow["provider"],
                    "created_at": flow["created_at"].isoformat(),
                    "status": flow["status"]
                }
                for state, flow in self._pending_flows.items()
            ]
    
    async def cleanup_expired_flows(self, max_age_minutes: int = 10) -> int:
        """Clean up expired OAuth flows."""
        cutoff_time = datetime.utcnow() - timedelta(minutes=max_age_minutes)
        cleanup_count = 0
        
        async with self._lock:
            expired_states = [
                state for state, flow in self._pending_flows.items()
                if flow["created_at"] < cutoff_time
            ]
            
            for state in expired_states:
                self._pending_flows.pop(state, None)
                cleanup_count += 1
        
        if cleanup_count > 0:
            logger.info(f"Cleaned up {cleanup_count} expired OAuth flows")
        
        return cleanup_count