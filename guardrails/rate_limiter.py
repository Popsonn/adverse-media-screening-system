"""
Rate Limiter for Free-Tier API Services

Prevents rate limit errors for:
- Groq: 30 requests/min, 100k tokens/min
- Together AI: 60 requests/min
- Brave Search: 1 request/sec, 2000 requests/month

Usage:
    from guardrails.rate_limiter import get_limiter
    
    limiter = get_limiter()
    
    # Automatic rate limiting with retry
    @limiter.rate_limit('groq', estimate_tokens=True)
    def my_llm_call(prompt):
        return llm.generate(prompt)
    
    # Manual usage
    with limiter.limit('brave'):
        results = brave_search.search(query)
"""

import time
import threading
import logging
from collections import deque
from datetime import datetime
from typing import Dict, Optional, Callable, Any
from dataclasses import dataclass
from functools import wraps

logger = logging.getLogger(__name__)


# ============================================================================
# SERVICE LIMITS (Free Tier)
# ============================================================================

@dataclass
class ServiceLimits:
    """Rate limits for a service"""
    requests_per_minute: Optional[int] = None
    requests_per_second: Optional[int] = None
    tokens_per_minute: Optional[int] = None
    requests_per_month: Optional[int] = None
    
    def __repr__(self):
        parts = []
        if self.requests_per_second:
            parts.append(f"{self.requests_per_second} req/sec")
        if self.requests_per_minute:
            parts.append(f"{self.requests_per_minute} req/min")
        if self.tokens_per_minute:
            parts.append(f"{self.tokens_per_minute} tokens/min")
        if self.requests_per_month:
            parts.append(f"{self.requests_per_month} req/month")
        return " | ".join(parts)


FREE_TIER_LIMITS = {
    'groq': ServiceLimits(
        requests_per_minute=30,
        tokens_per_minute=100000
    ),
    'together': ServiceLimits(
        requests_per_minute=60
    ),
    'brave': ServiceLimits(
        requests_per_second=1,      # NEW: 1 req/sec limit
        requests_per_month=2000
    ),
    'tavily': ServiceLimits(
        requests_per_month=1000
    )
}


# ============================================================================
# EXCEPTIONS
# ============================================================================

class RateLimitError(Exception):
    """Raised when rate limit is exceeded and retries exhausted"""
    def __init__(self, service: str, wait_time: float):
        self.service = service
        self.wait_time = wait_time
        super().__init__(
            f"Rate limit exceeded for {service}. Retry after {wait_time:.1f}s"
        )


# ============================================================================
# RATE LIMITER
# ============================================================================

class RateLimiter:
    """
    Thread-safe rate limiter with retry logic for free-tier APIs.
    """
    
    def __init__(self, limits: Optional[Dict[str, ServiceLimits]] = None):
        self.limits = limits or FREE_TIER_LIMITS
        self._lock = threading.RLock()
        
        # Request timestamps: service -> deque of timestamps
        self._requests: Dict[str, deque] = {
            service: deque() for service in self.limits.keys()
        }
        
        # Token usage: service -> deque of (timestamp, tokens)
        self._tokens: Dict[str, deque] = {
            service: deque() for service in self.limits.keys()
        }
        
        # Monthly tracking
        self._current_month = datetime.now().month
        self._monthly_counts: Dict[str, int] = {
            service: 0 for service in self.limits.keys()
        }
    
    def can_call(self, service: str, tokens: Optional[int] = None) -> bool:
        """Check if API call can be made without exceeding limits"""
        with self._lock:
            if service not in self.limits:
                return True
            
            limits = self.limits[service]
            self._clean_old_entries(service)
            self._check_month_rollover()
            
            # Check per-second limit (for Brave)
            if limits.requests_per_second:
                if not self._check_per_second_requests(service, limits.requests_per_second):
                    return False
            
            # Check per-minute requests
            if limits.requests_per_minute:
                if not self._check_per_minute_requests(service, limits.requests_per_minute):
                    return False
            
            # Check tokens per minute
            if tokens and limits.tokens_per_minute:
                if not self._check_per_minute_tokens(service, tokens, limits.tokens_per_minute):
                    return False
            
            # Check monthly limit
            if limits.requests_per_month:
                if not self._check_monthly_requests(service, limits.requests_per_month):
                    return False
            
            return True
    
    def record(self, service: str, tokens: Optional[int] = None):
        """Record an API call"""
        with self._lock:
            now = time.time()
            
            if service in self._requests:
                self._requests[service].append(now)
                self._monthly_counts[service] += 1
            
            if tokens and service in self._tokens:
                self._tokens[service].append((now, tokens))
            
            # Warn if approaching limits
            self._check_and_warn(service)
    
    def wait_if_needed(self, service: str, tokens: Optional[int] = None, 
                    timeout: float = 60.0) -> float:
        """
        Wait until API call can be made.
        
        Returns:
            Time waited in seconds
            
        Raises:
            RateLimitError: If timeout exceeded before call can be made
        """
        start = time.time()
        total_waited = 0.0
        
        while not self.can_call(service, tokens):
            wait_time = self.get_wait_time(service)
            elapsed = time.time() - start
            
            # Check if we've exceeded timeout
            if elapsed >= timeout:
                raise RateLimitError(service, wait_time)
            
            # Calculate remaining timeout budget
            remaining_timeout = timeout - elapsed
            
            # Sleep for minimum of: wait_time, 0.5s, or remaining timeout
            sleep_time = min(wait_time, 0.5, remaining_timeout)
            
            # If no time left to sleep, raise error
            if sleep_time <= 0:
                raise RateLimitError(service, wait_time)
            
            time.sleep(sleep_time)
            total_waited += sleep_time
        
        return total_waited
    
    def get_wait_time(self, service: str) -> float:
        """Get seconds to wait before next call"""
        with self._lock:
            if service not in self.limits:
                return 0.0
            
            limits = self.limits[service]
            self._clean_old_entries(service)
            
            wait_times = []
            
            # Per-second limit
            if limits.requests_per_second:
                wait = self._calculate_wait_time(
                    service, limits.requests_per_second, 1
                )
                if wait > 0:
                    wait_times.append(wait)
            
            # Per-minute limit
            if limits.requests_per_minute:
                wait = self._calculate_wait_time(
                    service, limits.requests_per_minute, 60
                )
                if wait > 0:
                    wait_times.append(wait)
            
            return max(wait_times) if wait_times else 0.0
    
    def get_usage(self, service: Optional[str] = None) -> Dict:
        """Get usage statistics"""
        with self._lock:
            if service:
                return self._get_service_usage(service)
            return {
                svc: self._get_service_usage(svc)
                for svc in self.limits.keys()
            }
    
    def reset(self, service: Optional[str] = None):
        """Reset usage tracking"""
        with self._lock:
            services = [service] if service else list(self.limits.keys())
            for svc in services:
                self._requests[svc].clear()
                self._tokens[svc].clear()
                self._monthly_counts[svc] = 0
    
    # ========================================================================
    # CONTEXT MANAGER & DECORATOR
    # ========================================================================
    
    def limit(self, service: str, tokens: Optional[int] = None, 
              timeout: float = 60.0):
        """Context manager for rate-limited operations"""
        return _RateLimitContext(self, service, tokens, timeout)
    
    def rate_limit(self, service: str, estimate_tokens: bool = False, 
                timeout: float = 60.0, max_retries: int = 3):
        """
        Decorator for automatic rate limiting with retries.
        
        Usage:
            @limiter.rate_limit('groq', estimate_tokens=True)
            def my_llm_call(prompt):
                return llm.generate(prompt)
        """
        def decorator(func: Callable) -> Callable:
            @wraps(func)
            def wrapper(*args, **kwargs) -> Any:
                tokens = None
                if estimate_tokens and args:
                    # Estimate tokens from first argument (usually prompt)
                    tokens = self._estimate_tokens(str(args[0]))
                
                # Retry loop
                last_error = None
                for attempt in range(max_retries):
                    try:
                        # Wait if needed (will raise RateLimitError if timeout exceeded)
                        waited = self.wait_if_needed(service, tokens, timeout)
                        if waited > 0:
                            logger.info(f"Rate limit: waited {waited:.2f}s for {service}")
                        
                        # Execute function
                        result = func(*args, **kwargs)
                        
                        # Record successful call
                        self.record(service, tokens)
                        return result
                        
                    except RateLimitError as e:
                        last_error = e
                        if attempt < max_retries - 1:  # ← FIXED: Continue on early attempts
                            logger.warning(
                                f"Rate limit hit for {service}, "
                                f"retry {attempt + 1}/{max_retries}"
                            )
                            # Retry immediately, no additional backoff
                            # (wait_if_needed already waited as long as timeout allowed)
                        else:  # ← FIXED: Raise only on last attempt
                            # Last attempt failed, re-raise
                            raise
                
                # Should never reach here
                raise last_error
        
            return wrapper
        return decorator
    
    # ========================================================================
    # INTERNAL METHODS
    # ========================================================================
    
    def _check_per_second_requests(self, service: str, limit: int) -> bool:
        """Check per-second request limit"""
        now = time.time()
        second_ago = now - 1.0
        count = sum(1 for ts in self._requests[service] if ts > second_ago)
        return count < limit
    
    def _check_per_minute_requests(self, service: str, limit: int) -> bool:
        """Check per-minute request limit"""
        now = time.time()
        minute_ago = now - 60
        count = sum(1 for ts in self._requests[service] if ts > minute_ago)
        return count < limit
    
    def _check_per_minute_tokens(self, service: str, tokens: int, limit: int) -> bool:
        """Check per-minute token limit"""
        now = time.time()
        minute_ago = now - 60
        token_count = sum(
            tkns for ts, tkns in self._tokens[service]
            if ts > minute_ago
        )
        return (token_count + tokens) < limit
    
    def _check_monthly_requests(self, service: str, limit: int) -> bool:
        """Check monthly request limit"""
        return self._monthly_counts[service] < limit
    
    def _calculate_wait_time(self, service: str, limit: int, window: float) -> float:
        """Calculate wait time for a given limit and window"""
        now = time.time()
        window_start = now - window
        
        requests = [ts for ts in self._requests[service] if ts > window_start]
        
        if len(requests) < limit:
            return 0.0
        
        # Wait until oldest request expires
        oldest = min(requests)
        return (oldest + window) - now
    
    def _clean_old_entries(self, service: str):
        """Remove entries older than 1 hour"""
        now = time.time()
        hour_ago = now - 3600
        
        while self._requests[service] and self._requests[service][0] < hour_ago:
            self._requests[service].popleft()
        
        while self._tokens[service] and self._tokens[service][0][0] < hour_ago:
            self._tokens[service].popleft()
    
    def _check_month_rollover(self):
        """Reset monthly counters if month changed"""
        current_month = datetime.now().month
        if current_month != self._current_month:
            logger.info("Month rolled over, resetting monthly counters")
            self._current_month = current_month
            for service in self._monthly_counts:
                self._monthly_counts[service] = 0
    
    def _check_and_warn(self, service: str):
        """Warn if approaching limits"""
        if service not in self.limits:
            return  # Unknown services have no limits to check
        limits = self.limits[service]
        # Warn at 80% monthly usage
        if limits.requests_per_month:
            usage_pct = (self._monthly_counts[service] / limits.requests_per_month) * 100
            if usage_pct >= 80:
                logger.warning(
                    f"{service}: Monthly usage at {usage_pct:.1f}% "
                    f"({self._monthly_counts[service]}/{limits.requests_per_month})"
                )
    
    def _get_service_usage(self, service: str) -> Dict:
        """Get usage stats for a service"""
        self._clean_old_entries(service)
        
        now = time.time()
        second_ago = now - 1
        minute_ago = now - 60
        
        limits = self.limits[service]
        
        requests_last_second = sum(1 for ts in self._requests[service] if ts > second_ago)
        requests_last_minute = sum(1 for ts in self._requests[service] if ts > minute_ago)
        requests_this_month = self._monthly_counts[service]
        
        tokens_last_minute = sum(
            tkns for ts, tkns in self._tokens[service]
            if ts > minute_ago
        )
        
        stats = {
            "requests_last_second": requests_last_second,
            "requests_last_minute": requests_last_minute,
            "requests_this_month": requests_this_month,
            "tokens_last_minute": tokens_last_minute,
            "limits": str(limits)
        }
        
        # Add utilization percentages
        if limits.requests_per_second:
            stats["utilization_per_second"] = f"{(requests_last_second / limits.requests_per_second) * 100:.0f}%"
        
        if limits.requests_per_minute:
            stats["utilization_per_minute"] = f"{(requests_last_minute / limits.requests_per_minute) * 100:.0f}%"
        
        if limits.requests_per_month:
            stats["utilization_per_month"] = f"{(requests_this_month / limits.requests_per_month) * 100:.1f}%"
        
        if limits.tokens_per_minute:
            stats["utilization_tokens"] = f"{(tokens_last_minute / limits.tokens_per_minute) * 100:.0f}%"
        
        return stats
    
    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """
        Rough token estimation for LLM calls.
        Heuristic: ~4 characters per token (works for most models)
        """
        return max(len(text) // 4, 1)


# ============================================================================
# CONTEXT MANAGER
# ============================================================================

class _RateLimitContext:
    """Internal context manager for rate-limited operations"""
    
    def __init__(self, limiter: RateLimiter, service: str, 
                 tokens: Optional[int], timeout: float):
        self.limiter = limiter
        self.service = service
        self.tokens = tokens
        self.timeout = timeout
    
    def __enter__(self):
        self.limiter.wait_if_needed(self.service, self.tokens, self.timeout)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self.limiter.record(self.service, self.tokens)
        return False


# ============================================================================
# GLOBAL INSTANCE
# ============================================================================

_global_limiter: Optional[RateLimiter] = None


def get_limiter() -> RateLimiter:
    """Get or create global rate limiter instance"""
    global _global_limiter
    if _global_limiter is None:
        _global_limiter = RateLimiter()
    return _global_limiter


def set_limiter(limiter: RateLimiter):
    """Set custom global rate limiter"""
    global _global_limiter
    _global_limiter = limiter