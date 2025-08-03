"""Usage metrics export and reporting."""

import json
import csv
from typing import Any, Dict, Optional, List, Union
from datetime import datetime, timedelta
from pathlib import Path

from llm_agent.metrics.metrics_tracker import UsageMetrics
from llm_agent.utils.exceptions import MetricsError
from llm_agent.utils.logging import get_logger

logger = get_logger(__name__)


class UsageExporter:
    """Exports usage metrics to various formats and destinations."""
    
    def __init__(self, output_dir: str = "./metrics"):
        """
        Initialize usage exporter.
        
        Args:
            output_dir: Directory for metric exports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.debug(f"Initialized usage exporter with output dir: {output_dir}")
    
    def export_metrics(
        self,
        metrics: Union[UsageMetrics, List[UsageMetrics]],
        format_type: str = "json",
        filename: Optional[str] = None
    ) -> str:
        """
        Export metrics to file.
        
        Args:
            metrics: Single metrics object or list of metrics
            format_type: Export format ("json", "csv", "yaml")
            filename: Optional custom filename
            
        Returns:
            Path to exported file
        """
        if isinstance(metrics, UsageMetrics):
            metrics_list = [metrics]
        else:
            metrics_list = metrics
        
        if not filename:
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            filename = f"usage_metrics_{timestamp}.{format_type}"
        
        output_path = self.output_dir / filename
        
        try:
            if format_type == "json":
                self._export_json(metrics_list, output_path)
            elif format_type == "csv":
                self._export_csv(metrics_list, output_path)
            elif format_type == "yaml":
                self._export_yaml(metrics_list, output_path)
            else:
                raise MetricsError(f"Unsupported export format: {format_type}")
            
            logger.info(f"Exported {len(metrics_list)} metrics to {output_path}")
            return str(output_path)
            
        except Exception as e:
            raise MetricsError(f"Failed to export metrics: {e}", cause=e)
    
    def _export_json(self, metrics_list: List[UsageMetrics], output_path: Path) -> None:
        """Export metrics to JSON format."""
        data = {
            "export_timestamp": datetime.utcnow().isoformat(),
            "metrics_count": len(metrics_list),
            "metrics": [metrics.to_dict() for metrics in metrics_list]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _export_csv(self, metrics_list: List[UsageMetrics], output_path: Path) -> None:
        """Export metrics to CSV format."""
        if not metrics_list:
            return
        
        # Define CSV columns
        columns = [
            'timestamp', 'session_id', 'user_id', 'agent_type',
            'tokens_used', 'input_tokens', 'output_tokens', 'cached_tokens',
            'cost_usd', 'execution_time_ms', 'model_calls_count', 'tool_calls_count',
            'model_name', 'first_token_latency_ms', 'tokens_per_second',
            'context_length', 'context_truncated'
        ]
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            
            for metrics in metrics_list:
                row = {
                    'timestamp': metrics.timestamp.isoformat(),
                    'session_id': metrics.session_id,
                    'user_id': metrics.user_id,
                    'agent_type': metrics.agent_type,
                    'tokens_used': metrics.tokens_used,
                    'input_tokens': metrics.input_tokens,
                    'output_tokens': metrics.output_tokens,
                    'cached_tokens': metrics.cached_tokens,
                    'cost_usd': metrics.cost_usd,
                    'execution_time_ms': metrics.execution_time_ms,
                    'model_calls_count': metrics.model_calls_count,
                    'tool_calls_count': metrics.tool_calls_count,
                    'model_name': metrics.model_name,
                    'first_token_latency_ms': metrics.first_token_latency_ms,
                    'tokens_per_second': metrics.tokens_per_second,
                    'context_length': metrics.context_length,
                    'context_truncated': metrics.context_truncated
                }
                writer.writerow(row)
    
    def _export_yaml(self, metrics_list: List[UsageMetrics], output_path: Path) -> None:
        """Export metrics to YAML format."""
        try:
            import yaml
        except ImportError:
            raise MetricsError("PyYAML not installed. Install with: pip install pyyaml")
        
        data = {
            "export_timestamp": datetime.utcnow().isoformat(),
            "metrics_count": len(metrics_list),
            "metrics": [metrics.to_dict() for metrics in metrics_list]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    
    def generate_usage_report(
        self,
        metrics_list: List[UsageMetrics],
        report_type: str = "summary"
    ) -> Dict[str, Any]:
        """
        Generate usage report from metrics.
        
        Args:
            metrics_list: List of usage metrics
            report_type: Type of report ("summary", "detailed", "cost_analysis")
            
        Returns:
            Report dictionary
        """
        if not metrics_list:
            return {"error": "No metrics provided"}
        
        try:
            if report_type == "summary":
                return self._generate_summary_report(metrics_list)
            elif report_type == "detailed":
                return self._generate_detailed_report(metrics_list)
            elif report_type == "cost_analysis":
                return self._generate_cost_analysis_report(metrics_list)
            else:
                raise MetricsError(f"Unknown report type: {report_type}")
                
        except Exception as e:
            raise MetricsError(f"Failed to generate report: {e}", cause=e)
    
    def _generate_summary_report(self, metrics_list: List[UsageMetrics]) -> Dict[str, Any]:
        """Generate summary usage report."""
        # Aggregate metrics
        total_tokens = sum(m.tokens_used for m in metrics_list)
        total_cost = sum(m.cost_usd for m in metrics_list)
        total_time = sum(m.execution_time_ms for m in metrics_list)
        total_model_calls = sum(m.model_calls_count for m in metrics_list)
        total_tool_calls = sum(m.tool_calls_count for m in metrics_list)
        
        # Calculate averages
        avg_tokens_per_session = total_tokens / len(metrics_list)
        avg_cost_per_session = total_cost / len(metrics_list)
        avg_execution_time = total_time / len(metrics_list)
        
        # Get unique users and sessions
        unique_users = len(set(m.user_id for m in metrics_list if m.user_id))
        unique_sessions = len(set(m.session_id for m in metrics_list if m.session_id))
        
        # Time range
        timestamps = [m.timestamp for m in metrics_list]
        time_range = {
            "start": min(timestamps).isoformat(),
            "end": max(timestamps).isoformat(),
            "duration_hours": (max(timestamps) - min(timestamps)).total_seconds() / 3600
        }
        
        return {
            "report_type": "summary",
            "generated_at": datetime.utcnow().isoformat(),
            "time_range": time_range,
            "overview": {
                "total_sessions": len(metrics_list),
                "unique_users": unique_users,
                "unique_sessions": unique_sessions,
                "total_tokens": total_tokens,
                "total_cost_usd": total_cost,
                "total_execution_time_ms": total_time,
                "total_model_calls": total_model_calls,
                "total_tool_calls": total_tool_calls
            },
            "averages": {
                "tokens_per_session": avg_tokens_per_session,
                "cost_per_session_usd": avg_cost_per_session,
                "execution_time_per_session_ms": avg_execution_time,
                "model_calls_per_session": total_model_calls / len(metrics_list),
                "tool_calls_per_session": total_tool_calls / len(metrics_list)
            }
        }
    
    def _generate_detailed_report(self, metrics_list: List[UsageMetrics]) -> Dict[str, Any]:
        """Generate detailed usage report."""
        summary = self._generate_summary_report(metrics_list)
        
        # Model usage breakdown
        model_usage = {}
        for metrics in metrics_list:
            if metrics.model_name:
                if metrics.model_name not in model_usage:
                    model_usage[metrics.model_name] = {
                        "sessions": 0,
                        "total_tokens": 0,
                        "total_cost": 0.0,
                        "calls": 0
                    }
                
                model_usage[metrics.model_name]["sessions"] += 1
                model_usage[metrics.model_name]["total_tokens"] += metrics.tokens_used
                model_usage[metrics.model_name]["total_cost"] += metrics.cost_usd
                model_usage[metrics.model_name]["calls"] += metrics.model_calls_count
        
        # Tool usage breakdown
        tool_usage = {}
        for metrics in metrics_list:
            for tool_exec in metrics.tool_executions:
                tool_name = tool_exec["tool_name"]
                if tool_name not in tool_usage:
                    tool_usage[tool_name] = {
                        "executions": 0,
                        "total_time_ms": 0,
                        "success_count": 0,
                        "failure_count": 0
                    }
                
                tool_usage[tool_name]["executions"] += 1
                tool_usage[tool_name]["total_time_ms"] += tool_exec["execution_time_ms"]
                
                if tool_exec["success"]:
                    tool_usage[tool_name]["success_count"] += 1
                else:
                    tool_usage[tool_name]["failure_count"] += 1
        
        # Performance metrics
        execution_times = [m.execution_time_ms for m in metrics_list if m.execution_time_ms > 0]
        token_rates = [m.tokens_per_second for m in metrics_list if m.tokens_per_second]
        
        performance = {
            "avg_execution_time_ms": sum(execution_times) / len(execution_times) if execution_times else 0,
            "min_execution_time_ms": min(execution_times) if execution_times else 0,
            "max_execution_time_ms": max(execution_times) if execution_times else 0,
            "avg_tokens_per_second": sum(token_rates) / len(token_rates) if token_rates else 0,
            "sessions_with_context_truncation": sum(1 for m in metrics_list if m.context_truncated)
        }
        
        return {
            **summary,
            "report_type": "detailed",
            "model_usage": model_usage,
            "tool_usage": tool_usage,
            "performance": performance
        }
    
    def _generate_cost_analysis_report(self, metrics_list: List[UsageMetrics]) -> Dict[str, Any]:
        """Generate cost analysis report."""
        # Cost breakdown by model
        model_costs = {}
        for metrics in metrics_list:
            for model_call in metrics.model_calls:
                model = model_call["model"]
                if model not in model_costs:
                    model_costs[model] = {
                        "total_cost": 0.0,
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0
                    }
                
                model_costs[model]["total_cost"] += model_call["cost"]
                model_costs[model]["calls"] += 1
                model_costs[model]["input_tokens"] += model_call["input_tokens"]
                model_costs[model]["output_tokens"] += model_call["output_tokens"]
        
        # Cost distribution
        total_cost = sum(m.cost_usd for m in metrics_list)
        costs = [m.cost_usd for m in metrics_list]
        costs.sort()
        
        cost_distribution = {
            "min_cost": min(costs) if costs else 0,
            "max_cost": max(costs) if costs else 0,
            "median_cost": costs[len(costs) // 2] if costs else 0,
            "p95_cost": costs[int(len(costs) * 0.95)] if costs else 0,
            "total_cost": total_cost
        }
        
        # Daily cost trends
        daily_costs = {}
        for metrics in metrics_list:
            day = metrics.timestamp.date().isoformat()
            if day not in daily_costs:
                daily_costs[day] = 0.0
            daily_costs[day] += metrics.cost_usd
        
        return {
            "report_type": "cost_analysis",
            "generated_at": datetime.utcnow().isoformat(),
            "total_cost_usd": total_cost,
            "cost_distribution": cost_distribution,
            "model_costs": model_costs,
            "daily_costs": daily_costs,
            "avg_cost_per_session": total_cost / len(metrics_list),
            "cost_per_1k_tokens": (total_cost / sum(m.tokens_used for m in metrics_list)) * 1000 if sum(m.tokens_used for m in metrics_list) > 0 else 0
        }
    
    def export_report(
        self,
        report: Dict[str, Any],
        format_type: str = "json",
        filename: Optional[str] = None
    ) -> str:
        """
        Export report to file.
        
        Args:
            report: Report dictionary
            format_type: Export format ("json", "yaml", "html")
            filename: Optional custom filename
            
        Returns:
            Path to exported file
        """
        if not filename:
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            report_type = report.get("report_type", "report")
            filename = f"{report_type}_{timestamp}.{format_type}"
        
        output_path = self.output_dir / filename
        
        try:
            if format_type == "json":
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(report, f, indent=2, ensure_ascii=False)
            
            elif format_type == "yaml":
                try:
                    import yaml
                except ImportError:
                    raise MetricsError("PyYAML not installed. Install with: pip install pyyaml")
                
                with open(output_path, 'w', encoding='utf-8') as f:
                    yaml.dump(report, f, default_flow_style=False, allow_unicode=True)
            
            elif format_type == "html":
                self._export_html_report(report, output_path)
            
            else:
                raise MetricsError(f"Unsupported report format: {format_type}")
            
            logger.info(f"Exported report to {output_path}")
            return str(output_path)
            
        except Exception as e:
            raise MetricsError(f"Failed to export report: {e}", cause=e)
    
    def _export_html_report(self, report: Dict[str, Any], output_path: Path) -> None:
        """Export report as HTML."""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Usage Report - {report.get('report_type', 'Report')}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1, h2 {{ color: #333; }}
                table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .metric {{ background-color: #f9f9f9; padding: 10px; margin: 5px 0; border-radius: 4px; }}
                .timestamp {{ color: #666; font-size: 0.9em; }}
            </style>
        </head>
        <body>
            <h1>Usage Report: {report.get('report_type', 'Report').title()}</h1>
            <p class="timestamp">Generated: {report.get('generated_at', 'Unknown')}</p>
            
            <h2>Overview</h2>
            <div class="metric">
                <pre>{json.dumps(report.get('overview', {}), indent=2)}</pre>
            </div>
            
            <h2>Details</h2>
            <div class="metric">
                <pre>{json.dumps({k: v for k, v in report.items() if k not in ['overview', 'report_type', 'generated_at']}, indent=2)}</pre>
            </div>
        </body>
        </html>
        """
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)