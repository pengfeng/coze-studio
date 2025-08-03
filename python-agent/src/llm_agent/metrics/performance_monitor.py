"""Performance monitoring for agent execution."""

import time
import psutil
from typing import Any, Dict, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass, field

from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PerformanceSnapshot:
    """Performance metrics snapshot."""
    
    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    memory_mb: float
    active_sessions: int
    concurrent_requests: int
    
    # Latency metrics
    avg_response_time_ms: float = 0.0
    p95_response_time_ms: float = 0.0
    p99_response_time_ms: float = 0.0
    
    # Throughput metrics
    requests_per_second: float = 0.0
    tokens_per_second: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "cpu_percent": self.cpu_percent,
            "memory_percent": self.memory_percent,
            "memory_mb": self.memory_mb,
            "active_sessions": self.active_sessions,
            "concurrent_requests": self.concurrent_requests,
            "avg_response_time_ms": self.avg_response_time_ms,
            "p95_response_time_ms": self.p95_response_time_ms,
            "p99_response_time_ms": self.p99_response_time_ms,
            "requests_per_second": self.requests_per_second,
            "tokens_per_second": self.tokens_per_second
        }


@dataclass
class RequestMetrics:
    """Metrics for individual requests."""
    
    request_id: str
    start_time: float
    end_time: Optional[float] = None
    model_calls: int = 0
    tool_calls: int = 0
    tokens_processed: int = 0
    success: bool = True
    error_message: Optional[str] = None
    
    def get_duration_ms(self) -> float:
        """Get request duration in milliseconds."""
        if self.end_time is None:
            return (time.time() - self.start_time) * 1000
        return (self.end_time - self.start_time) * 1000


class PerformanceMonitor:
    """Monitors system performance and agent execution metrics."""
    
    def __init__(self, snapshot_interval_seconds: int = 60):
        """
        Initialize performance monitor.
        
        Args:
            snapshot_interval_seconds: How often to take performance snapshots
        """
        self.snapshot_interval = snapshot_interval_seconds
        self._active_requests: Dict[str, RequestMetrics] = {}
        self._completed_requests: List[RequestMetrics] = []
        self._performance_history: List[PerformanceSnapshot] = []
        self._last_snapshot_time = 0
        self._session_count = 0
        
        # System monitoring
        self._process = psutil.Process()
        
        logger.debug(f"Initialized performance monitor with {snapshot_interval_seconds}s intervals")
    
    def start_request(
        self,
        request_id: str
    ) -> RequestMetrics:
        """Start monitoring a request."""
        request_metrics = RequestMetrics(
            request_id=request_id,
            start_time=time.time()
        )
        
        self._active_requests[request_id] = request_metrics
        logger.debug(f"Started monitoring request {request_id}")
        return request_metrics
    
    def update_request(
        self,
        request_id: str,
        model_calls: Optional[int] = None,
        tool_calls: Optional[int] = None,
        tokens_processed: Optional[int] = None
    ) -> None:
        """Update request metrics."""
        if request_id not in self._active_requests:
            logger.warning(f"Request {request_id} not found for update")
            return
        
        request_metrics = self._active_requests[request_id]
        
        if model_calls is not None:
            request_metrics.model_calls = model_calls
        if tool_calls is not None:
            request_metrics.tool_calls = tool_calls
        if tokens_processed is not None:
            request_metrics.tokens_processed = tokens_processed
    
    def finish_request(
        self,
        request_id: str,
        success: bool = True,
        error_message: Optional[str] = None
    ) -> RequestMetrics:
        """Finish monitoring a request."""
        if request_id not in self._active_requests:
            logger.warning(f"Request {request_id} not found for completion")
            return None
        
        request_metrics = self._active_requests[request_id]
        request_metrics.end_time = time.time()
        request_metrics.success = success
        request_metrics.error_message = error_message
        
        # Move to completed requests
        self._completed_requests.append(request_metrics)
        del self._active_requests[request_id]
        
        # Keep only recent completed requests (last hour)
        cutoff_time = time.time() - 3600
        self._completed_requests = [
            req for req in self._completed_requests
            if req.start_time > cutoff_time
        ]
        
        duration_ms = request_metrics.get_duration_ms()
        logger.debug(f"Finished monitoring request {request_id}: {duration_ms:.1f}ms")
        
        return request_metrics
    
    def take_snapshot(self) -> PerformanceSnapshot:
        """Take a performance snapshot."""
        now = time.time()
        
        # System metrics
        try:
            cpu_percent = self._process.cpu_percent()
            memory_info = self._process.memory_info()
            memory_percent = self._process.memory_percent()
            memory_mb = memory_info.rss / 1024 / 1024
        except Exception as e:
            logger.warning(f"Error getting system metrics: {e}")
            cpu_percent = 0.0
            memory_percent = 0.0
            memory_mb = 0.0
        
        # Calculate performance metrics
        recent_requests = [
            req for req in self._completed_requests
            if req.start_time > (now - 60)  # Last minute
        ]
        
        # Response time metrics
        if recent_requests:
            durations = [req.get_duration_ms() for req in recent_requests if req.end_time]
            durations.sort()
            
            avg_response_time = sum(durations) / len(durations) if durations else 0.0
            p95_index = int(len(durations) * 0.95)
            p99_index = int(len(durations) * 0.99)
            
            p95_response_time = durations[p95_index] if durations and p95_index < len(durations) else 0.0
            p99_response_time = durations[p99_index] if durations and p99_index < len(durations) else 0.0
        else:
            avg_response_time = p95_response_time = p99_response_time = 0.0
        
        # Throughput metrics
        requests_per_second = len(recent_requests) / 60.0 if recent_requests else 0.0
        
        total_tokens = sum(req.tokens_processed for req in recent_requests)
        tokens_per_second = total_tokens / 60.0 if recent_requests else 0.0
        
        snapshot = PerformanceSnapshot(
            timestamp=datetime.utcnow(),
            cpu_percent=cpu_percent,
            memory_percent=memory_percent,
            memory_mb=memory_mb,
            active_sessions=self._session_count,
            concurrent_requests=len(self._active_requests),
            avg_response_time_ms=avg_response_time,
            p95_response_time_ms=p95_response_time,
            p99_response_time_ms=p99_response_time,
            requests_per_second=requests_per_second,
            tokens_per_second=tokens_per_second
        )
        
        # Store snapshot
        self._performance_history.append(snapshot)
        
        # Keep only recent history (last 24 hours)
        cutoff_time = datetime.utcnow() - timedelta(hours=24)
        self._performance_history = [
            s for s in self._performance_history
            if s.timestamp > cutoff_time
        ]
        
        self._last_snapshot_time = now
        
        logger.debug(f"Performance snapshot: CPU={cpu_percent:.1f}%, "
                    f"Memory={memory_mb:.1f}MB, "
                    f"Active={len(self._active_requests)}")
        
        return snapshot
    
    def should_take_snapshot(self) -> bool:
        """Check if it's time to take a performance snapshot."""
        return (time.time() - self._last_snapshot_time) >= self.snapshot_interval
    
    def get_current_performance(self) -> Dict[str, Any]:
        """Get current performance metrics."""
        # Take snapshot if needed
        if self.should_take_snapshot():
            snapshot = self.take_snapshot()
        else:
            snapshot = self._performance_history[-1] if self._performance_history else None
        
        if not snapshot:
            snapshot = self.take_snapshot()
        
        # Add real-time metrics
        current_time = time.time()
        active_request_durations = [
            (current_time - req.start_time) * 1000
            for req in self._active_requests.values()
        ]
        
        return {
            **snapshot.to_dict(),
            "active_request_durations_ms": active_request_durations,
            "oldest_active_request_ms": max(active_request_durations) if active_request_durations else 0,
            "system_load_avg": list(psutil.getloadavg()) if hasattr(psutil, 'getloadavg') else None
        }
    
    def get_performance_history(
        self,
        hours: int = 1
    ) -> List[PerformanceSnapshot]:
        """Get performance history for the specified time period."""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        
        return [
            snapshot for snapshot in self._performance_history
            if snapshot.timestamp > cutoff_time
        ]
    
    def get_request_stats(self) -> Dict[str, Any]:
        """Get request statistics."""
        now = time.time()
        
        # Recent requests (last hour)
        recent_requests = [
            req for req in self._completed_requests
            if req.start_time > (now - 3600)
        ]
        
        # Success rate
        successful_requests = [req for req in recent_requests if req.success]
        success_rate = len(successful_requests) / len(recent_requests) if recent_requests else 1.0
        
        # Average metrics
        if recent_requests:
            avg_duration = sum(req.get_duration_ms() for req in recent_requests) / len(recent_requests)
            avg_model_calls = sum(req.model_calls for req in recent_requests) / len(recent_requests)
            avg_tool_calls = sum(req.tool_calls for req in recent_requests) / len(recent_requests)
            avg_tokens = sum(req.tokens_processed for req in recent_requests) / len(recent_requests)
        else:
            avg_duration = avg_model_calls = avg_tool_calls = avg_tokens = 0.0
        
        return {
            "total_requests_last_hour": len(recent_requests),
            "active_requests": len(self._active_requests),
            "success_rate": success_rate,
            "avg_duration_ms": avg_duration,
            "avg_model_calls": avg_model_calls,
            "avg_tool_calls": avg_tool_calls,
            "avg_tokens_processed": avg_tokens,
            "oldest_active_request_age_ms": (
                max((now - req.start_time) * 1000 for req in self._active_requests.values())
                if self._active_requests else 0
            )
        }
    
    def increment_session_count(self) -> None:
        """Increment active session count."""
        self._session_count += 1
    
    def decrement_session_count(self) -> None:
        """Decrement active session count."""
        self._session_count = max(0, self._session_count - 1)
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get system health status."""
        current_perf = self.get_current_performance()
        request_stats = self.get_request_stats()
        
        # Determine health status
        health = "healthy"
        issues = []
        
        # Check CPU usage
        if current_perf["cpu_percent"] > 80:
            health = "warning" if health == "healthy" else health
            issues.append(f"High CPU usage: {current_perf['cpu_percent']:.1f}%")
        
        # Check memory usage
        if current_perf["memory_percent"] > 85:
            health = "warning" if health == "healthy" else health
            issues.append(f"High memory usage: {current_perf['memory_percent']:.1f}%")
        
        # Check response times
        if current_perf["avg_response_time_ms"] > 10000:  # 10 seconds
            health = "critical"
            issues.append(f"High response time: {current_perf['avg_response_time_ms']:.0f}ms")
        
        # Check success rate
        if request_stats["success_rate"] < 0.95:
            health = "critical"
            issues.append(f"Low success rate: {request_stats['success_rate']:.1%}")
        
        # Check for stuck requests
        if request_stats["oldest_active_request_age_ms"] > 300000:  # 5 minutes
            health = "warning" if health == "healthy" else health
            issues.append("Potentially stuck requests detected")
        
        return {
            "status": health,
            "issues": issues,
            "performance": current_perf,
            "requests": request_stats,
            "timestamp": datetime.utcnow().isoformat()
        }