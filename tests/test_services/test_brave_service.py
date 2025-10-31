"""
Comprehensive tests for BraveSearchService
Tests cover API integration, content extraction, error handling, and edge cases
"""
import pytest
import os
from unittest.mock import MagicMock, patch, Mock
import requests
from bs4 import BeautifulSoup
import time
from services.brave_search_service import BraveSearchService
from models.search import SearchResult
from core.exceptions import SearchError, ErrorSeverity

class TestBraveSearchServiceInitialization:
    """Test service initialization and configuration"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_initialization_success(self):
        """Test successful initialization with API key"""
        service = BraveSearchService()
        
        assert service.api_key == 'test-api-key'
        assert service.endpoint == "https://api.search.brave.com/res/v1/web/search"
        assert service.extract_content is True
        assert service.request_delay == 1.0
        assert service.max_content_length == 50000
        assert "X-Subscription-Token" in service.headers
        assert service.headers["X-Subscription-Token"] == 'test-api-key'
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_initialization_with_logger(self):
        """Test initialization with custom logger"""
        mock_logger = MagicMock()
        service = BraveSearchService(logger=mock_logger, extract_content=False)
        
        assert service.logger == mock_logger
        assert service.extract_content is False
    
    @patch.dict(os.environ, {}, clear=True)
    def test_initialization_missing_api_key(self):
        """Test initialization fails without API key"""
        with pytest.raises(ValueError, match="BRAVE_SEARCH_API_KEY environment variable not set"):
            BraveSearchService()
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': ''})
    def test_initialization_empty_api_key(self):
        """Test initialization fails with empty API key"""
        with pytest.raises(ValueError, match="BRAVE_SEARCH_API_KEY environment variable not set"):
            BraveSearchService()


class TestBraveSearchAPI:
    """Test the main search functionality"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_success_without_content_extraction(self, mock_get):
        """Test successful search without content extraction"""
        # Mock API response
        mock_response = Mock()
        mock_response.json.return_value = {
            'web': {
                'results': [
                    {
                        'title': 'Test Article 1',
                        'url': 'https://example.com/article1',
                        'snippet': 'This is a test article snippet',
                        'published_date': '2024-01-15',
                        'source': 'Example News'
                    },
                    {
                        'title': 'Test Article 2', 
                        'url': 'https://example.com/article2',
                        'snippet': 'Another test snippet',
                        'published_date': '2024-01-10'
                    }
                ]
            }
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        results = service.search("John Smith fraud", count=2)
        
        # Verify API call
        mock_get.assert_called_once()
        call_args = mock_get.call_args
        assert call_args[0][0] == service.endpoint
        assert call_args[1]['params']['q'] == "John Smith fraud"
        assert call_args[1]['params']['count'] == 2
        
        # Verify results
        assert len(results) == 2
        assert isinstance(results[0], SearchResult)
        assert results[0].title == 'Test Article 1'
        assert results[0].url == 'https://example.com/article1'
        assert results[0].content == ""  # No content extraction
        assert results[0].published_date == '2024-01-15'
        assert results[0].source_domain == 'example.com'
        assert results[0].metadata['content_extracted'] is False
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    @patch('services.brave_search_service.time.sleep')
    def test_search_success_with_content_extraction(self, mock_sleep, mock_get):
        """Test successful search with content extraction"""
        # Mock API response
        api_response = Mock()
        api_response.json.return_value = {
            'web': {
                'results': [
                    {
                        'title': 'Test Article',
                        'url': 'https://example.com/article',
                        'snippet': 'Test snippet',
                        'published_date': '2024-01-15'
                    }
                ]
            }
        }
        api_response.raise_for_status.return_value = None
        
        # Mock content extraction response
        content_response = Mock()
        content_response.content = b'''
        <html>
            <body>
                <article>
                    <h1>Test Article Title</h1>
                    <p>This is the main content of the article.</p>
                    <p>More content here.</p>
                </article>
            </body>
        </html>
        '''
        content_response.raise_for_status.return_value = None
        
        mock_get.side_effect = [api_response, content_response]
        
        service = BraveSearchService(extract_content=True)
        results = service.search("test query", count=1)
        
        # Verify rate limiting was applied
        mock_sleep.assert_called_once_with(1.0)
        
        # Verify results
        assert len(results) == 1
        assert results[0].content != ""  # Content was extracted
        assert "main content" in results[0].content
        assert results[0].metadata['content_extracted'] is True
        assert results[0].metadata['content_length'] > 0
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_search_empty_query(self):
        """Test search with empty query"""
        mock_logger = MagicMock()
        service = BraveSearchService(logger=mock_logger)
        
        results = service.search("")
        
        assert results == []
        mock_logger.warning.assert_called_once_with("Empty search query provided. Skipping search.")
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_search_whitespace_query(self):
        """Test search with whitespace-only query"""
        mock_logger = MagicMock()
        service = BraveSearchService(logger=mock_logger)
        
        results = service.search("   ")
        
        # Should proceed with the query (not filtered as empty)
        # This tests that we don't over-filter valid queries
        assert isinstance(results, list)
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_api_request_error(self, mock_get):
        """Test handling of API request errors"""
        mock_get.side_effect = requests.exceptions.RequestException("Network error")
        
        service = BraveSearchService()
        
        with pytest.raises(SearchError) as exc_info:
            service.search("test query")
        
        error = exc_info.value
        assert "Request error during Brave Search API call" in str(error)
        assert error.query == "test query"
        assert error.severity == ErrorSeverity.MEDIUM
        assert error.context["api_endpoint"] == service.endpoint
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_api_http_error(self, mock_get):
        """Test handling of HTTP errors (4xx, 5xx)"""
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("404 Not Found")
        mock_get.return_value = mock_response
        
        service = BraveSearchService()
        
        with pytest.raises(SearchError) as exc_info:
            service.search("test query")
        
        error = exc_info.value
        assert "Request error during Brave Search API call" in str(error)
        assert error.severity == ErrorSeverity.MEDIUM
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_json_decode_error(self, mock_get):
        """Test handling of JSON decode errors"""
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.side_effect = ValueError("Invalid JSON")
        mock_get.return_value = mock_response
        
        service = BraveSearchService()
        
        with pytest.raises(SearchError) as exc_info:
            service.search("test query")
        
        error = exc_info.value
        assert "JSON decoding error from Brave Search API" in str(error)
        assert error.severity == ErrorSeverity.MEDIUM
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_unexpected_error(self, mock_get):
        """Test handling of unexpected errors"""
        mock_get.side_effect = Exception("Unexpected error")
        
        service = BraveSearchService()
        
        with pytest.raises(SearchError) as exc_info:
            service.search("test query")
        
        error = exc_info.value
        assert "Unexpected error in BraveSearchService" in str(error)
        assert error.severity == ErrorSeverity.MEDIUM
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_empty_results(self, mock_get):
        """Test handling of empty search results"""
        mock_response = Mock()
        mock_response.json.return_value = {'web': {'results': []}}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        results = service.search("nonexistent query")
        
        assert results == []
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_malformed_results(self, mock_get):
        """Test handling of malformed API results"""
        mock_response = Mock()
        mock_response.json.return_value = {
            'web': {
                'results': [
                    {
                        # Missing required fields
                        'url': 'https://example.com'
                        # No title, snippet, etc.
                    }
                ]
            }
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        results = service.search("test query")
        
        assert len(results) == 1
        assert results[0].title == "No Title"  # Default value
        assert results[0].snippet == "No Snippet"  # Default value
        assert results[0].url == 'https://example.com'


class TestContentExtraction:
    """Test content extraction functionality"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_extract_domain_success(self):
        """Test successful domain extraction"""
        service = BraveSearchService()
        
        assert service._extract_domain("https://www.example.com/path/page") == "www.example.com"
        assert service._extract_domain("http://subdomain.test.org:8080/") == "subdomain.test.org:8080"
        assert service._extract_domain("https://news.bbc.co.uk/article") == "news.bbc.co.uk"
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_extract_domain_invalid_url(self):
        """Test domain extraction with invalid URLs"""
        service = BraveSearchService()
        
        assert service._extract_domain("not-a-url") == "unknown"
        assert service._extract_domain("") == "unknown"
        assert service._extract_domain("invalid://url") == "unknown"
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_extract_content_success(self, mock_get):
        """Test successful content extraction"""
        mock_response = Mock()
        mock_response.content = b'''
        <html>
            <head><title>Test Page</title></head>
            <body>
                <nav>Navigation menu</nav>
                <article>
                    <h1>Article Title</h1>
                    <p>This is the main article content.</p>
                    <p>Second paragraph of content.</p>
                </article>
                <footer>Footer content</footer>
                <script>console.log('ads');</script>
            </body>
        </html>
        '''
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService()
        content = service._extract_content("https://example.com/article")
        
        # Should extract article content and remove unwanted elements
        assert "Article Title" in content
        assert "main article content" in content
        assert "Second paragraph" in content
        assert "Navigation menu" not in content  # nav removed
        assert "Footer content" not in content   # footer removed
        assert "console.log" not in content      # script removed
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_extract_content_multiple_strategies(self, mock_get):
        """Test content extraction with multiple fallback strategies"""
        # Test with content that doesn't have article tag
        mock_response = Mock()
        mock_response.content = b'''
        <html>
            <body>
                <div class="content">
                    <h1>Main Content</h1>
                    <p>This is paragraph 1 with substantial content that should be extracted.</p>
                    <p>This is paragraph 2 with more substantial content for testing.</p>
                </div>
                <div class="sidebar">Short sidebar text</div>
            </body>
        </html>
        '''
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService()
        content = service._extract_content("https://example.com/page")
        
        assert "Main Content" in content
        assert "substantial content" in content
        assert "paragraph 1" in content
        assert "paragraph 2" in content
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_extract_content_empty_url(self):
        """Test content extraction with empty/invalid URLs"""
        service = BraveSearchService()
        
        assert service._extract_content("") == ""
        assert service._extract_content("#") == ""
        assert service._extract_content(None) == ""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_extract_content_request_error(self, mock_get):
        """Test content extraction with request errors"""
        mock_get.side_effect = requests.exceptions.RequestException("Network error")
        
        mock_logger = MagicMock()
        service = BraveSearchService(logger=mock_logger)
        
        content = service._extract_content("https://example.com/article")
        
        assert content == ""
        mock_logger.warning.assert_called_once()
        assert "Failed to fetch content" in mock_logger.warning.call_args[0][0]
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_extract_content_http_error(self, mock_get):
        """Test content extraction with HTTP errors"""
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("404")
        mock_get.return_value = mock_response
        
        service = BraveSearchService()
        content = service._extract_content("https://example.com/notfound")
        
        assert content == ""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_extract_content_parsing_error(self, mock_get):
        """Test content extraction with HTML parsing errors"""
        mock_response = Mock()
        mock_response.content = b'<html><body>Invalid HTML structure without closing tags'
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService()
        content = service._extract_content("https://example.com/malformed")
        
        # Should handle gracefully and extract what it can
        assert isinstance(content, str)
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_extract_content_length_limit(self, mock_get):
        """Test content extraction respects length limits"""
        # Create very long content
        long_content = "<p>" + "A" * 100000 + "</p>"
        mock_response = Mock()
        mock_response.content = f'<html><body><article>{long_content}</article></body></html>'.encode()
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService()
        content = service._extract_content("https://example.com/long")
        
        assert len(content) <= service.max_content_length
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_remove_unwanted_elements(self):
        """Test removal of unwanted HTML elements"""
        html = '''
        <html>
            <body>
                <article>Main content</article>
                <script>alert('ad');</script>
                <style>body{color:red;}</style>
                <nav>Navigation</nav>
                <div class="advertisement">Buy this!</div>
                <div id="ads">Advertisement</div>
                <footer>Footer</footer>
            </body>
        </html>
        '''
        
        service = BraveSearchService()
        soup = BeautifulSoup(html, 'html.parser')
        service._remove_unwanted_elements(soup)
        
        remaining_text = soup.get_text()
        assert "Main content" in remaining_text
        assert "alert('ad')" not in remaining_text
        assert "color:red" not in remaining_text
        assert "Navigation" not in remaining_text
        assert "Buy this!" not in remaining_text
        assert "Advertisement" not in remaining_text
        assert "Footer" not in remaining_text
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_clean_content(self):
        """Test content cleaning functionality"""
        service = BraveSearchService()
        
        # Test whitespace normalization
        messy_content = "This   has    excessive\n\n\nwhitespace\t\tand\r\nline breaks"
        cleaned = service._clean_content(messy_content)
        assert "excessive whitespace and line breaks" in cleaned
        
        # Test noise pattern removal
        noisy_content = "Article content Cookie Policy Accept all cookies More article content"
        cleaned = service._clean_content(noisy_content)
        assert "Article content" in cleaned
        assert "More article content" in cleaned
        # Cookie policy should be removed or reduced
        
        # Test punctuation normalization
        punctuation_content = "Text with.... excessive dots --- and dashes"
        cleaned = service._clean_content(punctuation_content)
        assert "..." in cleaned  # Normalized
        assert "---" in cleaned  # Normalized
        assert "...." not in cleaned
        assert "----" not in cleaned
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_extract_main_content_strategies(self):
        """Test different main content extraction strategies"""
        service = BraveSearchService()
        
        # Strategy 1: Article tag
        html1 = '<html><body><article><h1>Title</h1><p>Article content here.</p></article></body></html>'
        soup1 = BeautifulSoup(html1, 'html.parser')
        content1 = service._extract_main_content(soup1)
        assert "Title" in content1
        assert "Article content" in content1
        
        # Strategy 2: Main tag
        html2 = '<html><body><main><h1>Main Title</h1><p>Main content here.</p></main></body></html>'
        soup2 = BeautifulSoup(html2, 'html.parser')
        content2 = service._extract_main_content(soup2)
        assert "Main Title" in content2
        assert "Main content" in content2
        
        # Strategy 3: Class-based selection
        html3 = '<html><body><div class="article-content"><p>Class-based content extraction.</p></div></body></html>'
        soup3 = BeautifulSoup(html3, 'html.parser')
        content3 = service._extract_main_content(soup3)
        assert "Class-based content" in content3


class TestRateLimitingAndPerformance:
    """Test rate limiting and performance considerations"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.time.sleep')
    @patch('services.brave_search_service.requests.get')
    def test_rate_limiting_applied(self, mock_get, mock_sleep):
        """Test that rate limiting is properly applied during content extraction"""
        # Mock API response with multiple results
        api_response = Mock()
        api_response.json.return_value = {
            'web': {
                'results': [
                    {'title': 'Article 1', 'url': 'https://example.com/1', 'snippet': 'Snippet 1'},
                    {'title': 'Article 2', 'url': 'https://example.com/2', 'snippet': 'Snippet 2'}
                ]
            }
        }
        api_response.raise_for_status.return_value = None
        
        # Mock content responses
        content_response = Mock()
        content_response.content = b'<html><body><p>Content</p></body></html>'
        content_response.raise_for_status.return_value = None
        
        mock_get.side_effect = [api_response, content_response, content_response]
        
        service = BraveSearchService(extract_content=True)
        results = service.search("test query", count=2)
        
        # Should call sleep twice (once per content extraction)
        assert mock_sleep.call_count == 2
        mock_sleep.assert_called_with(1.0)
        assert len(results) == 2
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_no_rate_limiting_without_content_extraction(self, mock_get):
        """Test no rate limiting when content extraction is disabled"""
        api_response = Mock()
        api_response.json.return_value = {
            'web': {
                'results': [
                    {'title': 'Article 1', 'url': 'https://example.com/1', 'snippet': 'Snippet 1'}
                ]
            }
        }
        api_response.raise_for_status.return_value = None
        mock_get.return_value = api_response
        
        service = BraveSearchService(extract_content=False)
        
        with patch('services.brave_search_service.time.sleep') as mock_sleep:
            results = service.search("test query")
        
        # Should not call sleep when content extraction is disabled
        mock_sleep.assert_not_called()
        assert len(results) == 1


class TestEdgeCasesAndRobustness:
    """Test edge cases and robustness scenarios"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_unicode_query_handling(self, mock_get):
        """Test handling of Unicode characters in search queries"""
        mock_response = Mock()
        mock_response.json.return_value = {'web': {'results': []}}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        
        # Test various Unicode queries
        unicode_queries = [
            "José María fraud",
            "北京 corruption",
            "🔍 search test",
            "café naïve résumé"
        ]
        
        for query in unicode_queries:
            results = service.search(query)
            assert isinstance(results, list)
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_very_long_query_handling(self, mock_get):
        """Test handling of very long search queries"""
        mock_response = Mock()
        mock_response.json.return_value = {'web': {'results': []}}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        
        # Very long query
        long_query = "fraud investigation " * 100  # ~1800 characters
        results = service.search(long_query)
        
        assert isinstance(results, list)
        # Verify the query was passed through properly
        mock_get.assert_called_once()
        call_params = mock_get.call_args[1]['params']
        assert call_params['q'] == long_query.strip()
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_special_characters_in_urls(self, mock_get):
        """Test handling of URLs with special characters"""
        mock_response = Mock()
        mock_response.json.return_value = {
            'web': {
                'results': [
                    {
                        'title': 'Article with Special URL',
                        'url': 'https://example.com/path?query=test&param=value#anchor',
                        'snippet': 'Test snippet'
                    }
                ]
            }
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        results = service.search("test")
        
        assert len(results) == 1
        assert results[0].url == 'https://example.com/path?query=test&param=value#anchor'
        assert results[0].source_domain == 'example.com'
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_service_with_custom_parameters(self):
        """Test service initialization with custom parameters"""
        mock_logger = MagicMock()
        service = BraveSearchService(
            logger=mock_logger,
            extract_content=True
        )
        
        # Test that custom parameters are set
        assert service.logger == mock_logger
        assert service.extract_content is True
        
        # Test that defaults can be overridden by modifying attributes
        service.request_delay = 0.5
        service.max_content_length = 25000
        
        assert service.request_delay == 0.5
        assert service.max_content_length == 25000


class TestSearchResultCreation:
    """Test SearchResult object creation and metadata"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_result_metadata_complete(self, mock_get):
        """Test that SearchResult objects have complete metadata"""
        mock_response = Mock()
        mock_response.json.return_value = {
            'web': {
                'results': [
                    {
                        'title': 'Complete Article',
                        'url': 'https://example.com/complete',
                        'snippet': 'Complete snippet',
                        'published_date': '2024-01-15',
                        'source': 'Example Source'
                    }
                ]
            }
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        results = service.search("test query")
        
        result = results[0]
        
        # Test all SearchResult fields
        assert result.title == 'Complete Article'
        assert result.url == 'https://example.com/complete'
        assert result.content == ""  # No content extraction
        assert result.published_date == '2024-01-15'
        assert result.source_domain == 'example.com'
        assert result.search_strategy_used == 'test query'
        assert result.snippet == 'Complete snippet'
        assert result.relevance_score is None  # Not provided by Brave API
        
        # Test metadata
        metadata = result.metadata
        assert metadata['brave_source'] == 'Example Source'
        assert metadata['content_extracted'] is False
        assert metadata['content_length'] == 0
        assert 'raw_item' in metadata
        assert metadata['raw_item']['title'] == 'Complete Article'
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_search_result_with_missing_fields(self, mock_get):
        """Test SearchResult creation with missing API fields"""
        mock_response = Mock()
        mock_response.json.return_value = {
            'web': {
                'results': [
                    {
                        'url': 'https://example.com/minimal',
                        # Missing title, snippet, published_date, source
                    }
                ]
            }
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        results = service.search("test query")
        
        result = results[0]
        
        # Should have sensible defaults
        assert result.title == "No Title"
        assert result.url == 'https://example.com/minimal'
        assert result.snippet == "No Snippet"
        assert result.published_date is None
        assert result.source_domain == 'example.com'
        assert result.metadata['brave_source'] == 'Brave Search'  # Default


class TestLoggingIntegration:
    """Test logging integration and debug information"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_logging_during_search(self, mock_get):
        """Test that appropriate log messages are generated during search"""
        mock_response = Mock()
        mock_response.json.return_value = {'web': {'results': []}}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        mock_logger = MagicMock()
        service = BraveSearchService(logger=mock_logger, extract_content=False)
        
        service.search("test query")
        
        # Should log debug message about performing search
        mock_logger.debug.assert_called_with("Performing Brave Search for query: 'test query'")
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_logging_during_content_extraction(self, mock_get):
        """Test logging during content extraction"""
        # Mock API response
        api_response = Mock()
        api_response.json.return_value = {
            'web': {
                'results': [
                    {'title': 'Test', 'url': 'https://example.com/test', 'snippet': 'Test'}
                ]
            }
        }
        api_response.raise_for_status.return_value = None
        
        # Mock content response
        content_response = Mock()
        content_response.content = b'<html><body><p>Test content</p></body></html>'
        content_response.raise_for_status.return_value = None
        
        mock_get.side_effect = [api_response, content_response]
        
        mock_logger = MagicMock()
        service = BraveSearchService(logger=mock_logger, extract_content=True)
        
        with patch('services.brave_search_service.time.sleep'):
            service.search("test query")
        
        # Should log content extraction attempts
        debug_calls = [call[0][0] for call in mock_logger.debug.call_args_list]
        assert any("Extracting content from:" in call for call in debug_calls)
        assert any("Extracted" in call and "characters from" in call for call in debug_calls)
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_error_logging(self, mock_get):
        """Test error logging for various failure scenarios"""
        mock_get.side_effect = requests.exceptions.RequestException("Network error")
        
        mock_logger = MagicMock()
        service = BraveSearchService(logger=mock_logger)
        
        with pytest.raises(SearchError):
            service.search("test query")
        
        # Should log error message
        mock_logger.error.assert_called_once()
        error_message = mock_logger.error.call_args[0][0]
        assert "Request error during Brave Search API call" in error_message
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_content_extraction_warning_logging(self, mock_get):
        """Test warning logging for content extraction failures"""
        # Mock API response
        api_response = Mock()
        api_response.json.return_value = {
            'web': {
                'results': [
                    {'title': 'Test', 'url': 'https://example.com/test', 'snippet': 'Test'}
                ]
            }
        }
        api_response.raise_for_status.return_value = None
        
        mock_get.side_effect = [
            api_response,  # Successful API call
            requests.exceptions.RequestException("Content fetch failed")  # Failed content extraction
        ]
        
        mock_logger = MagicMock()
        service = BraveSearchService(logger=mock_logger, extract_content=True)
        
        with patch('services.brave_search_service.time.sleep'):
            results = service.search("test query")
        
        # Should complete search successfully despite content extraction failure
        assert len(results) == 1
        assert results[0].content == ""  # Empty due to extraction failure
        
        # Should log warning about content extraction failure
        mock_logger.warning.assert_called_once()
        warning_message = mock_logger.warning.call_args[0][0]
        assert "Failed to fetch content from" in warning_message


class TestPerformanceAndLimits:
    """Test performance considerations and limits"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_large_search_results_handling(self, mock_get):
        """Test handling of large numbers of search results"""
        # Create many mock results
        large_results = []
        for i in range(50):  # More than typical API response
            large_results.append({
                'title': f'Article {i}',
                'url': f'https://example{i}.com/article',
                'snippet': f'Snippet for article {i}',
                'published_date': '2024-01-15'
            })
        
        mock_response = Mock()
        mock_response.json.return_value = {'web': {'results': large_results}}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        results = service.search("test query", count=50)
        
        assert len(results) == 50
        assert all(isinstance(r, SearchResult) for r in results)
        
        # Verify all results have proper structure
        for i, result in enumerate(results):
            assert result.title == f'Article {i}'
            assert result.url == f'https://example{i}.com/article'
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_request_timeout_handling(self, mock_get):
        """Test handling of request timeouts"""
        mock_get.side_effect = requests.exceptions.Timeout("Request timeout")
        
        service = BraveSearchService()
        
        with pytest.raises(SearchError) as exc_info:
            service.search("test query")
        
        error = exc_info.value
        assert "Request error during Brave Search API call" in str(error)
        assert error.severity == ErrorSeverity.MEDIUM
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_content_extraction_timeout(self, mock_get):
        """Test content extraction timeout handling"""
        # Mock successful API response
        api_response = Mock()
        api_response.json.return_value = {
            'web': {
                'results': [
                    {'title': 'Test', 'url': 'https://slow-website.com/article', 'snippet': 'Test'}
                ]
            }
        }
        api_response.raise_for_status.return_value = None
        
        mock_get.side_effect = [
            api_response,  # Successful API call
            requests.exceptions.Timeout("Content extraction timeout")  # Timeout during content fetch
        ]
        
        service = BraveSearchService(extract_content=True)
        
        with patch('services.brave_search_service.time.sleep'):
            results = service.search("test query")
        
        # Should handle timeout gracefully
        assert len(results) == 1
        assert results[0].content == ""  # Empty due to timeout
        assert results[0].metadata['content_extracted'] is False


class TestSecurityConsiderations:
    """Test security-related functionality"""
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    def test_user_agent_headers_set(self):
        """Test that proper User-Agent headers are set"""
        service = BraveSearchService()
        
        # Check API headers
        assert "User-Agent" in service.headers
        assert "Mozilla" in service.headers["User-Agent"]
        assert "Chrome" in service.headers["User-Agent"]
        
        # Check content extraction headers
        assert "User-Agent" in service.content_headers
        assert service.content_headers["User-Agent"] == service.headers["User-Agent"]
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_malicious_url_handling(self, mock_get):
        """Test handling of potentially malicious URLs"""
        mock_response = Mock()
        mock_response.json.return_value = {
            'web': {
                'results': [
                    {
                        'title': 'Suspicious Article',
                        'url': 'javascript:alert("xss")',  # Potentially malicious URL
                        'snippet': 'Test snippet'
                    },
                    {
                        'title': 'File URL',
                        'url': 'file:///etc/passwd',  # Local file URL
                        'snippet': 'Another snippet'
                    }
                ]
            }
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        service = BraveSearchService(extract_content=False)
        results = service.search("test query")
        
        # Should still create SearchResult objects but handle URLs safely
        assert len(results) == 2
        assert results[0].url == 'javascript:alert("xss")'  # Preserved as-is
        assert results[1].url == 'file:///etc/passwd'  # Preserved as-is
        
        # Domain extraction should handle these safely
        assert results[0].source_domain == "unknown"  # Invalid scheme
        assert results[1].source_domain == "unknown"  # Local file
    
    @patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': 'test-api-key'})
    @patch('services.brave_search_service.requests.get')
    def test_redirect_handling_in_content_extraction(self, mock_get):
        """Test that redirects are handled safely in content extraction"""
        # Mock API response
        api_response = Mock()
        api_response.json.return_value = {
            'web': {
                'results': [
                    {'title': 'Test', 'url': 'https://example.com/redirect', 'snippet': 'Test'}
                ]
            }
        }
        api_response.raise_for_status.return_value = None
        
        # Mock content response (simulates redirect)
        content_response = Mock()
        content_response.content = b'<html><body><p>Final content</p></body></html>'
        content_response.raise_for_status.return_value = None
        
        mock_get.side_effect = [api_response, content_response]
        
        service = BraveSearchService(extract_content=True)
        
        with patch('services.brave_search_service.time.sleep'):
            results = service.search("test query")
        
        # Verify that allow_redirects=True was used in content extraction
        content_call = mock_get.call_args_list[1]
        assert content_call[1]['allow_redirects'] is True
        
        assert len(results) == 1
        assert "Final content" in results[0].content


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "--cov=services.brave_search_service"])