"""
Shared fixtures for testing the adverse media system
"""

import sys
from pathlib import Path

# Add project root to path - MUST BE FIRST
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


import pytest
import os
from unittest.mock import MagicMock, patch
from datetime import datetime
import uuid
from services.llm_service import LLMConfigProvider

@pytest.fixture
def mock_brave_search_service():
    """Mock Brave Search service with realistic results for conflict resolution"""
    mock = MagicMock()
    mock.search.return_value = [
        {
            "title": "John Smith Acquitted in Fraud Case",
            "url": "https://brave.com/john-smith-legal",
            "content": "Court found John Smith not guilty after new evidence emerged.",
            "published_date": "2024-03-20",
            "score": 0.78
        },
        {
            "title": "John Smith Fraud Allegations Explained",
            "url": "https://legalnews.com/john-smith-case",
            "content": "While John Smith was accused of fraud, no charges were filed.",
            "published_date": "2024-02-10",
            "score": 0.72
        }
    ]
    return mock

@pytest.fixture
def mock_llm_service():
    mock = MagicMock()
    mock.get_model.return_value = "mocked-llama3"
    mock.list_models.return_value = {'primary': 'llama-70b', 'secondary': 'gpt-4'}
    
    # ✅ ADD THIS: Mock the models dictionary that ClassificationAgent tries to access
    mock.models = {
        'primary': MagicMock(name='primary_model'),
        'secondary': MagicMock(name='secondary_model'),
        'arbitration': MagicMock(name='arbitration_model')
    }

    # Mock generate() with prompt-based side effects
    def mock_generate(prompt, **kwargs):
        if 'disambiguation' in prompt.lower():
            return {
                'entities': [{'name': 'John Smith', 'confidence': 0.85, 'context': 'Software Engineer'}],
                'disambiguation_confidence': 0.85
            }
        elif 'classification' in prompt.lower():
            return {
                'involvement_classification': 'perpetrator',
                'fatf_category': 'Fraud & Financial Crime',
                'confidence': 0.9,
                'reasoning': 'Entity is directly involved in financial fraud case'
            }
        else:
            return {"text": "default response"}

    primary_model = MagicMock()
    primary_model.generate.side_effect = mock_generate
    mock.get_model.return_value = primary_model
    return mock

@pytest.fixture
def mock_environment_config():
    """Mock EnvironmentLLMConfig for LLMService tests"""
    mock = MagicMock(spec=LLMConfigProvider)
    
    # Setup return values for get_model_name()
    def get_model_name_side_effect(role):
        models = {
            'primary': 'groq/llama-3.3-70b-versatile',
            'secondary': 'together/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo',
            'arbitration': 'groq/deepseek-r1-distill-llama-70b'
        }
        return models.get(role, models['primary'])
    
    mock.get_model_name.side_effect = get_model_name_side_effect
    
    # Setup return values for get_api_key()
    def get_api_key_side_effect(provider):
        keys = {
            'groq': 'test-groq-key',
            'together': 'test-together-key',
            'openai': 'test-openai-key'
        }
        return keys.get(provider.lower())
    
    mock.get_api_key.side_effect = get_api_key_side_effect
    
    return mock
@pytest.fixture
def mock_embedding_service():
    mock = MagicMock()
    mock.similarity.return_value = 0.75
    mock.embed_text.return_value = [0.1, 0.2, 0.3]
    mock.max_similarity_with_list.return_value = 0.75
    mock.deduplicate_by_similarity.return_value = [0, 1]  # ✅ Add this line
    return mock

@pytest.fixture
def mock_ner_service():
    """Mock NER service that returns proper NEREntity-like objects"""
    from unittest.mock import MagicMock
    
    mock = MagicMock()
    
    # Create mock NER entities with proper attributes (not dicts!)
    person_entity = MagicMock()
    person_entity.text = 'John Smith'
    person_entity.label = 'PERSON'
    person_entity.confidence = 0.99
    
    org_entity = MagicMock()
    org_entity.text = 'TechCorp'
    org_entity.label = 'ORG'
    org_entity.confidence = 0.95
    
    mock.extract_entities.return_value = [person_entity, org_entity]
    mock.get_persons.return_value = ['John Smith']
    
    return mock

@pytest.fixture
def mock_tavily_service():
    """Mock TavilyService with search and extract capabilities"""
    mock = MagicMock()
    
    # Mock search
    mock.search.return_value = [
        {
            'title': 'John Smith Fraud Case',
            'url': 'https://news.com/john-smith-fraud',
            'content': 'John Smith was involved in a major embezzlement scandal.',
            'published_date': '2024-01-15',
            'score': 0.85
        },
        {
            'title': 'John Smith Profile',
            'url': 'https://linkedin.com/john-smith',
            'content': 'John Smith is a software engineer at TechCorp.',
            'published_date': '2024-01-10',
            'score': 0.65
        }
    ]
    
    # Mock extract
    mock.extract.return_value = {
        'https://news.com/john-smith-fraud': 'Full article text about John Smith\'s fraud case...',
        'https://linkedin.com/john-smith': 'Full profile of John Smith...'
    }
    
    return mock

@pytest.fixture
def mock_logger_service():
    """Provide a real logger instance instead of MagicMock"""
    import logging
    logger = logging.getLogger('test_logger')
    logger.setLevel(logging.DEBUG)
    # Add a handler to prevent "No handlers" warnings
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.DEBUG)
        logger.addHandler(handler)
    return logger

@pytest.fixture
def sample_state_dict():
    """Sample state dictionary (mimics AdverseMediaState.to_dict())"""
    return {
        'entity_name': 'John Smith',
        'user_input': 'Software engineer at TechCorp',
        'workflow_id': str(uuid.uuid4()),
        'created_at': datetime.now().isoformat(),
        'updated_at': datetime.now().isoformat(),
        'status': 'in_progress',
        'logs': [],
        'agent_outputs': {},
        'agent_results': {},
        'human_review_required': False,
        'review_reasons': [],
        'agent_errors': [],
        'resolved_entity': None,
        'all_candidates': [],
        'disambiguation_confidence': 0.0,
        'disambiguation_result': None,
        'raw_search_results': [],
        'filtered_search_results': [],
        'search_quality_metrics': {},
        'strategies_attempted': [],
        'skip_to_final_report': False,
        'user_context': None,
        'disambiguation_retry_count': 0,
        'retry_count': 0,
        'classified_articles': [],
        'resolved_articles': [],
        'classification_metrics': {},
        'conflict_resolution_summary': {},
        'classification_errors': 0,
        'conflict_resolution_error': None,
        'additional_context': None,
        'context_request': None,
    }

@pytest.fixture
def mock_config():
    """Mock agent configuration"""
    mock = MagicMock()
    mock.debug_mode = True
    mock.logging_level = 'INFO'
    mock.embedding_model_name = 'all-MiniLM-L6-v2'
    mock.tavily_api_key = 'test-key'
    mock.groq_api_key = 'test-key'
    mock.brave_search_api_key = 'test-key'
    mock.together_api_key = 'test-key'
    mock.retry_attempts = 3
    mock.timeout_seconds = 30
    # Add specific config for disambiguation agent
    mock.confidence_threshold = 0.7
    mock.review_threshold = 0.85
    mock.max_candidates = 10
    mock.ner_model = "dbmdz/bert-large-cased-finetuned-conll03-english"
    return mock

@pytest.fixture
def mock_config_based_config():
    """Mock ConfigBasedLLMConfig for LLMService tests"""
    return MagicMock(spec=LLMConfigProvider)

@pytest.fixture
def mock_classification_config():
    """Mock config specific to ClassificationAgent"""
    mock = MagicMock()
    mock.debug_mode = True
    mock.logging_level = 'INFO'
    mock.primary_llm_role = "primary"
    mock.secondary_llm_role = "secondary"
    mock.require_secondary_llm = True
    mock.confidence_threshold = 0.7
    mock.max_classification_errors = 3
    mock.skip_articles_without_content = True
    return mock

@pytest.fixture
def mock_search_config():
    """Mock config for SearchStrategyAgent"""
    mock = MagicMock()
    mock.debug_mode = True
    mock.logging_level = 'INFO'
    mock.tavily_api_key = 'test-key'
    mock.max_search_attempts = 3
    mock.max_articles = 5
    mock.max_filtered_articles = 3
    mock.days_back = 365
    mock.search_quality_threshold = 0.6
    mock.similarity_threshold = 0.7
    mock.sentence_transformer_model = "all-MiniLM-L6-v2"
    mock.include_domains = None
    mock.exclude_domains = None
    return mock

@pytest.fixture(autouse=True)
def setup_test_env():
    """Set environment variables for all tests"""
    with patch.dict(os.environ, {
        'GROQ_API_KEY': 'test-groq-key',
        'BRAVE_SEARCH_API_KEY': 'test-brave-key',
        'TAVILY_API_KEY': 'test-tavily-key',
        'TOGETHER_API_KEY': 'test-together-key'
    }):
        yield

@pytest.fixture
def realistic_search_results():
    """Search results that mirror what Tavily actually returns"""
    return [
        {
            "title": "John Smith - CEO & Founder at TechCorp | LinkedIn",
            "url": "https://linkedin.com/in/john-smith-techcorp",
            "content": "John Smith is the CEO and Founder of TechCorp, a leading fintech company in Lagos, Nigeria. Previously Senior Software Engineer at InnovateLab. Specializes in blockchain and financial technology solutions. MBA from Lagos Business School.",
            "score": 0.89,
            "published_date": "2024-01-15"
        },
        {
            "title": "TechCorp CEO John Smith Wins Tech Leadership Award",
            "url": "https://techreview.ng/john-smith-award",
            "content": "Nigerian entrepreneur John Smith, CEO of TechCorp, has been recognized with the 2024 Tech Leadership Award for his contributions to blockchain technology in Africa. Smith founded TechCorp in 2020 after his tenure at InnovateLab.",
            "score": 0.82,
            "published_date": "2024-02-20"
        },
        {
            "title": "John Smith Profile - Different Person",
            "url": "https://somesite.com/different-john-smith",
            "content": "John Smith is a real estate agent based in Chicago, specializing in commercial properties. Has over 15 years of experience in the real estate industry.",
            "score": 0.45,
            "published_date": "2024-01-10"
        }
    ]

@pytest.fixture
def realistic_user_context():
    """Real-world user context that mirrors production data"""
    return (
        "John Smith is a Nigerian tech entrepreneur and CEO of TechCorp, a fintech startup "
        "based in Lagos. He previously worked at InnovateLab as a Senior Software Engineer "
        "and holds an MBA from Lagos Business School. He's known for his work in blockchain "
        "technology and has been featured in several technology publications. Also goes by "
        "JS in professional circles."
    )

@pytest.fixture(autouse=True)
def mock_rate_limiter():
    """Mock the rate limiter for all tests to prevent excessive sleep calls"""
    with patch('services.brave_search_service._rate_limiter') as mock_limiter:
        # Create a context manager that does nothing
        mock_context = MagicMock()
        mock_context.__enter__ = MagicMock(return_value=None)
        mock_context.__exit__ = MagicMock(return_value=None)
        
        # Make limiter.limit() return the no-op context manager
        mock_limiter.limit.return_value = mock_context
        
        yield mock_limiter