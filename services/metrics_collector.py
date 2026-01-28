"""
Performance metrics and monitoring for moderation system
Tracks latency, throughput, decision distribution, and cache performance
"""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from collections import defaultdict
import json
from pathlib import Path
from datetime import datetime

from utils.logger import logger


@dataclass
class RequestMetrics:
    """Metrics for a single moderation request"""
    request_id: str
    endpoint: str
    start_time: float
    end_time: Optional[float] = None
    decision: Optional[str] = None
    confidence: Optional[float] = None
    cache_hit: bool = False
    edge_prefilter_used: bool = False
    adversarial_detected: bool = False
    error: Optional[str] = None
    
    @property
    def latency_ms(self) -> float:
        """Calculate latency in milliseconds"""
        if self.end_time:
            return (self.end_time - self.start_time) * 1000
        return 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "request_id": self.request_id,
            "endpoint": self.endpoint,
            "latency_ms": self.latency_ms,
            "decision": self.decision,
            "confidence": self.confidence,
            "cache_hit": self.cache_hit,
            "edge_prefilter_used": self.edge_prefilter_used,
            "adversarial_detected": self.adversarial_detected,
            "error": self.error,
            "timestamp": datetime.fromtimestamp(self.start_time).isoformat()
        }


class MetricsCollector:
    """Collect and aggregate system performance metrics"""
    
    def __init__(self, metrics_dir: str = "./metrics"):
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(exist_ok=True)
        
        # In-memory metrics
        self.requests: List[RequestMetrics] = []
        self.decision_counts = defaultdict(int)
        self.endpoint_counts = defaultdict(int)
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_latency_ms = 0.0
        self.adversarial_detections = 0
        self.errors = 0
        
        logger.info("MetricsCollector initialized")
    
    def start_request(self, request_id: str, endpoint: str) -> RequestMetrics:
        """Start tracking a new request"""
        metrics = RequestMetrics(
            request_id=request_id,
            endpoint=endpoint,
            start_time=time.time()
        )
        self.requests.append(metrics)
        self.endpoint_counts[endpoint] += 1
        return metrics
    
    def end_request(
        self, 
        metrics: RequestMetrics,
        decision: str,
        confidence: float,
        cache_hit: bool = False,
        edge_prefilter_used: bool = False,
        adversarial_detected: bool = False,
        error: Optional[str] = None
    ):
        """Complete request tracking"""
        metrics.end_time = time.time()
        metrics.decision = decision
        metrics.confidence = confidence
        metrics.cache_hit = cache_hit
        metrics.edge_prefilter_used = edge_prefilter_used
        metrics.adversarial_detected = adversarial_detected
        metrics.error = error
        
        # Update aggregates
        self.decision_counts[decision] += 1
        self.total_latency_ms += metrics.latency_ms
        
        if cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
        
        if adversarial_detected:
            self.adversarial_detections += 1
        
        if error:
            self.errors += 1
        
        # Persist to file
        self._save_request_log(metrics)
    
    def get_summary(self) -> Dict:
        """Get current metrics summary"""
        total_requests = len(self.requests)
        
        if total_requests == 0:
            return {
                "status": "no_data",
                "total_requests": 0
            }
        
        # Calculate averages
        avg_latency_ms = self.total_latency_ms / total_requests if total_requests > 0 else 0.0
        cache_hit_rate = self.cache_hits / (self.cache_hits + self.cache_misses) if (self.cache_hits + self.cache_misses) > 0 else 0.0
        error_rate = self.errors / total_requests
        
        # Latency percentiles
        latencies = sorted([r.latency_ms for r in self.requests if r.end_time])
        p50 = latencies[len(latencies) // 2] if latencies else 0.0
        p95 = latencies[int(len(latencies) * 0.95)] if latencies else 0.0
        p99 = latencies[int(len(latencies) * 0.99)] if latencies else 0.0
        
        return {
            "status": "active",
            "total_requests": total_requests,
            "latency": {
                "avg_ms": round(avg_latency_ms, 2),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "p99_ms": round(p99, 2)
            },
            "decisions": dict(self.decision_counts),
            "endpoints": dict(self.endpoint_counts),
            "cache": {
                "hits": self.cache_hits,
                "misses": self.cache_misses,
                "hit_rate": round(cache_hit_rate * 100, 2)
            },
            "adversarial_detections": self.adversarial_detections,
            "errors": {
                "count": self.errors,
                "rate": round(error_rate * 100, 2)
            },
            "performance_targets": {
                "target_latency_ms": 5000,
                "meets_target": avg_latency_ms < 5000,
                "real_time_capable": p95 < 1000
            }
        }
    
    def get_recent_requests(self, limit: int = 100) -> List[Dict]:
        """Get recent request logs"""
        recent = self.requests[-limit:]
        return [r.to_dict() for r in recent if r.end_time]
    
    def _save_request_log(self, metrics: RequestMetrics):
        """Persist request metrics to file"""
        try:
            log_file = self.metrics_dir / f"requests_{datetime.now().strftime('%Y%m%d')}.jsonl"
            
            with open(log_file, 'a') as f:
                f.write(json.dumps(metrics.to_dict()) + '\n')
        
        except Exception as e:
            logger.error(f"Failed to save request log: {e}")
    
    def export_summary(self) -> str:
        """Export summary to file"""
        try:
            summary = self.get_summary()
            export_file = self.metrics_dir / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
            with open(export_file, 'w') as f:
                json.dump(summary, f, indent=2)
            
            logger.info(f"Metrics summary exported to {export_file}")
            return str(export_file)
        
        except Exception as e:
            logger.error(f"Failed to export summary: {e}")
            return ""
    
    def reset(self):
        """Reset all metrics (for testing)"""
        self.requests = []
        self.decision_counts = defaultdict(int)
        self.endpoint_counts = defaultdict(int)
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_latency_ms = 0.0
        self.adversarial_detections = 0
        self.errors = 0
        logger.info("Metrics reset")


# Global metrics collector instance
metrics_collector = MetricsCollector()
