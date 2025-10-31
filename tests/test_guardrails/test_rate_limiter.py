"""
Complete Tests for guardrails/rate_limiter.py

Covers all critical functionality with proper edge cases and thread safety.
Run with: pytest tests/test_guardrails/test_rate_limiter.py -v
"""

import pytest
import time
import threading
from guardrails.rate_limiter import (
    RateLimiter,
    ServiceLimits,
    RateLimitError,
    FREE_TIER_LIMITS,
    get_limiter,
    set_limiter
)


class TestRateLimiterBasics:
    """Test basic rate limiter functionality"""
    
    def setup_method(self):
        """Create fresh rate limiter for each test"""
        self.limiter = RateLimiter()
    
    def test_initialization(self):
        """Test rate limiter initializes with correct services"""
        assert 'groq' in self.limiter._requests
        assert 'brave' in self.limiter._requests
        assert 'together' in self.limiter._requests
        assert 'tavily' in self.limiter._requests
    
    def test_custom_limits(self):
        """Test rate limiter accepts custom limits"""
        custom_limits = {
            'test_service': ServiceLimits(requests_per_minute=10)
        }
        limiter = RateLimiter(limits=custom_limits)
        assert 'test_service' in limiter._requests
        assert limiter.can_call('test_service')
    
    def test_unknown_service_always_allowed(self):
        """Test unknown services don't cause errors"""
        assert self.limiter.can_call('unknown_service')
        self.limiter.record('unknown_service')  # Should not raise


class TestPerMinuteLimits:
    """Test per-minute rate limiting (Groq/Together)"""
    
    def setup_method(self):
        """Create rate limiter with low limit for fast testing"""
        self.limiter = RateLimiter({
            'test': ServiceLimits(requests_per_minute=3)
        })
    
    def test_allows_requests_under_limit(self):
        """Test requests allowed when under limit"""
        assert self.limiter.can_call('test')
        self.limiter.record('test')
        
        assert self.limiter.can_call('test')
        self.limiter.record('test')
        
        assert self.limiter.can_call('test')
    
    def test_blocks_requests_over_limit(self):
        """Test requests blocked when limit exceeded"""
        # Use up the limit (3 requests)
        for _ in range(3):
            assert self.limiter.can_call('test')
            self.limiter.record('test')
        
        # 4th request should be blocked
        assert not self.limiter.can_call('test')
    
    def test_wait_time_calculated_correctly(self):
        """Test wait time is reasonable"""
        for _ in range(3):
            self.limiter.record('test')
        
        wait_time = self.limiter.get_wait_time('test')
        assert wait_time > 0
        assert wait_time <= 60


class TestPerSecondLimits:
    """Test per-second rate limiting (Brave)"""
    
    def setup_method(self):
        """Create rate limiter matching Brave's 1 req/sec"""
        self.limiter = RateLimiter({
            'brave': ServiceLimits(requests_per_second=1)
        })
    
    def test_brave_one_request_per_second(self):
        """Test Brave's 1 req/sec limit enforced"""
        # First request allowed
        assert self.limiter.can_call('brave')
        self.limiter.record('brave')
        
        # Immediate second request blocked
        assert not self.limiter.can_call('brave')
        
        # Wait 1 second
        time.sleep(1.1)
        
        # Now allowed again
        assert self.limiter.can_call('brave')


class TestTokenLimits:
    """Test token-based rate limiting (LLM services)"""
    
    def setup_method(self):
        """Create rate limiter with token limits"""
        self.limiter = RateLimiter({
            'groq': ServiceLimits(
                requests_per_minute=100,  # High enough to not interfere
                tokens_per_minute=1000
            )
        })
    
    def test_allows_requests_under_token_limit(self):
        """Test requests allowed when tokens under limit"""
        assert self.limiter.can_call('groq', tokens=300)
        self.limiter.record('groq', tokens=300)
        
        assert self.limiter.can_call('groq', tokens=300)
        self.limiter.record('groq', tokens=300)
        
        # Still under limit (600/1000 used)
        assert self.limiter.can_call('groq', tokens=300)
    
    def test_blocks_requests_over_token_limit(self):
        """Test requests blocked when tokens would exceed limit"""
        # Use 800 tokens
        self.limiter.record('groq', tokens=800)
        
        # Requesting 300 more would exceed 1000
        assert not self.limiter.can_call('groq', tokens=300)
    
    def test_blocks_requests_at_exact_token_limit(self):
        """Test requests blocked at exact token limit boundary"""
        # Use 700 tokens
        self.limiter.record('groq', tokens=700)
        
        # Requesting 300 more would equal 1000 exactly - should be blocked
        assert not self.limiter.can_call('groq', tokens=300)
        
        # But requesting 299 should work (total = 999)
        assert self.limiter.can_call('groq', tokens=299)
    
    def test_token_estimation_from_text(self):
        """Test token estimation helper works"""
        text = "This is a test prompt with multiple words in it"
        tokens = self.limiter._estimate_tokens(text)
        
        # Should be roughly len(text) / 4
        expected = len(text) // 4
        assert tokens >= expected - 5
        assert tokens <= expected + 5


class TestMonthlyLimits:
    """Test monthly rate limiting (Brave/Tavily)"""
    
    def setup_method(self):
        """Create rate limiter with low monthly limit"""
        self.limiter = RateLimiter({
            'brave': ServiceLimits(requests_per_month=5)
        })
    
    def test_tracks_monthly_requests(self):
        """Test monthly limit enforced"""
        # Make 5 requests (the limit)
        for i in range(5):
            assert self.limiter.can_call('brave')
            self.limiter.record('brave')
        
        # 6th request should be blocked
        assert not self.limiter.can_call('brave')
    
    def test_monthly_usage_in_statistics(self):
        """Test monthly count appears in usage stats"""
        for _ in range(3):
            self.limiter.record('brave')
        
        usage = self.limiter.get_usage('brave')
        assert usage['requests_this_month'] == 3
        assert 'utilization_per_month' in usage


class TestContextManager:
    """Test context manager (with limiter.limit())"""
    
    def setup_method(self):
        """Create rate limiter for testing"""
        self.limiter = RateLimiter({
            'test': ServiceLimits(requests_per_minute=10)
        })
    
    def test_context_manager_records_successful_calls(self):
        """Test context manager records call on success"""
        with self.limiter.limit('test'):
            result = "success"
        
        usage = self.limiter.get_usage('test')
        assert usage['requests_last_minute'] == 1
    
    def test_context_manager_skips_record_on_exception(self):
        """Test context manager doesn't record on exception"""
        try:
            with self.limiter.limit('test'):
                raise ValueError("Test error")
        except ValueError:
            pass
        
        usage = self.limiter.get_usage('test')
        assert usage['requests_last_minute'] == 0
    
    def test_context_manager_waits_automatically(self):
        """Test context manager waits when needed"""
        limiter = RateLimiter({
            'test': ServiceLimits(requests_per_second=1)
        })
        
        # First call immediate
        with limiter.limit('test'):
            pass
        
        # Second call should wait ~1 second
        start = time.time()
        with limiter.limit('test', timeout=5):
            pass
        elapsed = time.time() - start
        
        assert elapsed >= 0.9  # Waited roughly 1 second


class TestDecorator:
    """Test @rate_limit decorator"""
    
    def setup_method(self):
        """Create rate limiter for testing"""
        self.limiter = RateLimiter({
            'test': ServiceLimits(requests_per_minute=10)
        })
    
    def test_decorator_wraps_function(self):
        """Test decorator wraps function correctly"""
        @self.limiter.rate_limit('test')
        def my_function():
            return "success"
        
        result = my_function()
        assert result == "success"
        
        usage = self.limiter.get_usage('test')
        assert usage['requests_last_minute'] == 1
    
    def test_decorator_estimates_tokens(self):
        """Test decorator can estimate tokens from prompt"""
        @self.limiter.rate_limit('test', estimate_tokens=True)
        def llm_call(prompt):
            return f"Response to: {prompt}"
        
        result = llm_call("This is a test prompt")
        assert "Response to:" in result
        
        usage = self.limiter.get_usage('test')
        assert usage['tokens_last_minute'] > 0
    
    def test_decorator_waits_and_retries(self):
        """Test decorator automatically waits when rate limited"""
        limiter = RateLimiter({
            'test': ServiceLimits(requests_per_second=1)
        })
        
        @limiter.rate_limit('test', max_retries=2)
        def my_function():
            return "success"
        
        # First call succeeds immediately
        my_function()
        
        # Second call should wait ~1 second
        start = time.time()
        my_function()
        elapsed = time.time() - start
        
        assert elapsed >= 0.9
    
    def test_decorator_raises_after_max_retries(self):
        """Test decorator raises RateLimitError after retries exhausted"""
        limiter = RateLimiter({
            'test': ServiceLimits(requests_per_second=1)
        })
        
        @limiter.rate_limit('test', max_retries=2, timeout=0.3)
        def my_function():
            return "success"
        
        # Use up the limit
        my_function()
        
        # Block and exhaust retries quickly (low timeout)
        with pytest.raises(RateLimitError):
            my_function()


class TestEdgeCases:
    """Test edge cases and boundary conditions"""
    
    def test_wait_time_accuracy(self):
        """Test wait time is approximately correct"""
        limiter = RateLimiter({
            'test': ServiceLimits(requests_per_second=1)
        })
        
        # Record request
        limiter.record('test')
        
        # Check wait time immediately
        wait_time = limiter.get_wait_time('test')
        
        # Should be close to 1 second
        assert 0.9 <= wait_time <= 1.1
    
    def test_reset_functionality(self):
        """Test reset clears usage"""
        limiter = RateLimiter({
            'test': ServiceLimits(requests_per_minute=10)
        })
        
        for _ in range(5):
            limiter.record('test')
        
        assert limiter.get_usage('test')['requests_last_minute'] == 5
        
        limiter.reset('test')
        assert limiter.get_usage('test')['requests_last_minute'] == 0
    
    def test_reset_all_services(self):
        """Test reset without service parameter clears all"""
        limiter = RateLimiter({
            'test1': ServiceLimits(requests_per_minute=10),
            'test2': ServiceLimits(requests_per_minute=10)
        })
        
        limiter.record('test1')
        limiter.record('test2')
        
        limiter.reset()  # Reset all
        
        assert limiter.get_usage('test1')['requests_last_minute'] == 0
        assert limiter.get_usage('test2')['requests_last_minute'] == 0


class TestConcurrency:
    """Test thread safety"""
    
    def test_concurrent_requests(self):
        """Test rate limiter handles concurrent requests safely"""
        limiter = RateLimiter({
            'test': ServiceLimits(requests_per_minute=100)
        })
        
        results = []
        lock = threading.Lock()
        
        def make_requests():
            for _ in range(10):
                if limiter.can_call('test'):
                    limiter.record('test')
                    with lock:
                        results.append(1)
        
        # Run 5 threads concurrently
        threads = [threading.Thread(target=make_requests) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # All requests should have been recorded
        usage = limiter.get_usage('test')
        assert usage['requests_last_minute'] == len(results)
        assert len(results) <= 100  # Shouldn't exceed limit


class TestGlobalLimiter:
    """Test global limiter singleton"""
    
    def test_global_limiter_singleton(self):
        """Test get_limiter returns same instance"""
        limiter1 = get_limiter()
        limiter2 = get_limiter()
        
        assert limiter1 is limiter2
    
    def test_set_global_limiter(self):
        """Test set_limiter updates global instance"""
        original = get_limiter()
        
        # Create and set custom limiter
        custom = RateLimiter({
            'custom': ServiceLimits(requests_per_minute=99)
        })
        set_limiter(custom)
        
        # Verify it's now the global instance
        assert get_limiter() is custom
        assert 'custom' in get_limiter()._requests
        
        # Restore original
        set_limiter(original)


class TestFreeTierLimits:
    """Test that free tier limits match actual service limits"""
    
    def test_groq_free_tier_limits(self):
        """Test Groq limits: 30 req/min, 100k tokens/min"""
        limits = FREE_TIER_LIMITS['groq']
        assert limits.requests_per_minute == 30
        assert limits.tokens_per_minute == 100000
    
    def test_together_free_tier_limits(self):
        """Test Together AI limits: 60 req/min"""
        limits = FREE_TIER_LIMITS['together']
        assert limits.requests_per_minute == 60
    
    def test_brave_free_tier_limits(self):
        """Test Brave limits: 1 req/sec, 2000 req/month"""
        limits = FREE_TIER_LIMITS['brave']
        assert limits.requests_per_second == 1
        assert limits.requests_per_month == 2000
    
    def test_tavily_free_tier_limits(self):
        """Test Tavily limits: 1000 req/month"""
        limits = FREE_TIER_LIMITS['tavily']
        assert limits.requests_per_month == 1000
    
    def test_all_services_present(self):
        """Test all expected services are configured"""
        expected_services = {'groq', 'together', 'brave', 'tavily'}
        actual_services = set(FREE_TIER_LIMITS.keys())
        assert expected_services == actual_services


class TestUsageStatistics:
    """Test usage statistics and reporting"""
    
    def test_usage_stats_structure(self):
        """Test usage stats have all expected fields"""
        limiter = RateLimiter()
        limiter.record('groq', tokens=100)
        
        usage = limiter.get_usage('groq')
        
        # Check all expected fields present
        assert 'requests_last_second' in usage
        assert 'requests_last_minute' in usage
        assert 'requests_this_month' in usage
        assert 'tokens_last_minute' in usage
        assert 'limits' in usage
    
    def test_get_all_usage(self):
        """Test getting usage for all services"""
        limiter = RateLimiter()
        limiter.record('groq')
        limiter.record('brave')
        
        all_usage = limiter.get_usage()
        
        assert 'groq' in all_usage
        assert 'brave' in all_usage
        assert all_usage['groq']['requests_last_minute'] == 1
        assert all_usage['brave']['requests_last_minute'] == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])