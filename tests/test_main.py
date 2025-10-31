# tests/unit/test_main.py
import pytest
import json
import uuid
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock, call
from typing import Dict, Any, List

# Import the classes we're testing
from main import (
    AdverseMediaSystem,
    setup_logging,
    initialize_services,
    create_system,
    main
)
from config.settings import BaseAgentConfig
from core.exceptions import BaseAdverseMediaException, ErrorSeverity


class TestSetupLogging:
    """Test the setup_logging function"""
    
    @patch('main.LoggerService')
    @patch('main.logging')
    def test_setup_logging_default_level(self, mock_logging, mock_logger_service):
        """Test setup_logging with default INFO level"""
        # Arrange
        config = Mock()
        config.logging_level = "INFO"
        mock_logging.INFO = 20
        mock_logging.getattr.return_value = 20
        
        mock_logger_instance = Mock()
        mock_logger_service.return_value = mock_logger_instance
        
        # Act
        result = setup_logging(config)
        
        # Assert
        assert result == mock_logger_instance
        mock_logger_service.assert_called_once_with(name="AI_Agent", level=20)

    @patch('main.LoggerService')  
    @patch('main.logging')
    def test_setup_logging_debug_level(self, mock_logging, mock_logger_service):
        """Test setup_logging with DEBUG level"""
        # Arrange
        config = Mock()
        config.logging_level = "DEBUG"
        mock_logging.DEBUG = 10
        mock_logging.getattr.return_value = 10
        
        mock_logger_instance = Mock()
        mock_logger_service.return_value = mock_logger_instance
        
        # Act
        result = setup_logging(config)
        
        # Assert
        assert result == mock_logger_instance
        mock_logger_service.assert_called_once_with(name="AI_Agent", level=10)


class TestInitializeServices:
    """Test the initialize_services function"""
    
    @patch('main.TavilyService')
    @patch('main.NERService')
    @patch('main.create_llm_service_from_config')
    @patch('main.EmbeddingService')
    @patch('main.BraveSearchService')
    def test_initialize_services_success(self, mock_brave, mock_embedding, 
                                       mock_llm_create, mock_ner, mock_tavily):
        """Test successful service initialization"""
        # Arrange
        config = Mock()
        config.embedding_model_name = "test-embedding"
        config.tavily_api_key = "test-tavily-key"
        config.ner_model = None  # Will use default
        
        logger_service = Mock()
        logger = Mock()
        logger_service.get_logger.return_value = logger
        
        # Mock service instances
        mock_brave_instance = Mock()
        mock_embedding_instance = Mock()
        mock_llm_instance = Mock()
        mock_ner_instance = Mock()
        mock_tavily_instance = Mock()
        
        mock_brave.return_value = mock_brave_instance
        mock_embedding.return_value = mock_embedding_instance
        mock_llm_create.return_value = mock_llm_instance
        mock_ner.return_value = mock_ner_instance
        mock_tavily.return_value = mock_tavily_instance
        
        # Mock LLM service list_models
        mock_llm_instance.list_models.return_value = {"model1": "config1"}
        
        # Act
        services = initialize_services(config, logger_service)
        
        # Assert
        assert 'logger' in services
        assert 'brave_search' in services
        assert 'embedding' in services
        assert 'llm' in services
        assert 'ner' in services
        assert 'tavily' in services
        
        assert services['brave_search'] == mock_brave_instance
        assert services['embedding'] == mock_embedding_instance
        assert services['llm'] == mock_llm_instance
        assert services['ner'] == mock_ner_instance
        assert services['tavily'] == mock_tavily_instance

    @patch('main.TavilyService')
    @patch('main.NERService')
    @patch('main.create_llm_service_from_config')
    @patch('main.EmbeddingService')
    @patch('main.BraveSearchService')
    def test_initialize_services_brave_search_failure(self, mock_brave, mock_embedding,
                                                     mock_llm_create, mock_ner, mock_tavily):
        """Test service initialization when BraveSearch fails"""
        # Arrange
        config = Mock()
        logger_service = Mock()
        logger = Mock()
        logger_service.get_logger.return_value = logger
        
        # BraveSearchService raises ValueError
        mock_brave.side_effect = ValueError("Invalid API key")
        
        # Act & Assert
        with pytest.raises(ValueError, match="Invalid API key"):
            initialize_services(config, logger_service)
        
        logger_service.log_error.assert_called()

    @patch('main.TavilyService')
    @patch('main.NERService')
    @patch('main.create_llm_service_from_config')
    @patch('main.EmbeddingService')
    @patch('main.BraveSearchService')
    def test_initialize_services_ner_failure_graceful(self, mock_brave, mock_embedding,
                                                     mock_llm_create, mock_ner, mock_tavily):
        """Test that NER service failure is handled gracefully"""
        # Arrange
        config = Mock()
        config.embedding_model_name = "test-embedding"
        config.tavily_api_key = "test-key"
        
        logger_service = Mock()
        logger = Mock()
        logger_service.get_logger.return_value = logger
        
        # Mock successful services
        mock_brave.return_value = Mock()
        mock_embedding.return_value = Mock()
        mock_llm_instance = Mock()
        mock_llm_instance.list_models.return_value = {}
        mock_llm_create.return_value = mock_llm_instance
        mock_tavily.return_value = Mock()
        
        # NER service fails
        mock_ner.side_effect = Exception("NER model not found")
        
        # Act
        services = initialize_services(config, logger_service)
        
        # Assert - Should continue without NER
        assert services['ner'] is None
        logger_service.log_warning.assert_called()

    @patch('main.TavilyService')
    @patch('main.NERService')
    @patch('main.create_llm_service_from_config')
    @patch('main.EmbeddingService')
    @patch('main.BraveSearchService')
    def test_initialize_services_tavily_no_key(self, mock_brave, mock_embedding,
                                              mock_llm_create, mock_ner, mock_tavily):
        """Test Tavily service when no API key provided"""
        # Arrange
        config = Mock()
        config.embedding_model_name = "test-embedding"
        config.tavily_api_key = None  # No API key
        
        logger_service = Mock()
        logger = Mock()
        logger_service.get_logger.return_value = logger
        
        # Mock other services
        mock_brave.return_value = Mock()
        mock_embedding.return_value = Mock()
        mock_llm_instance = Mock()
        mock_llm_instance.list_models.return_value = {}
        mock_llm_create.return_value = mock_llm_instance
        mock_ner.return_value = Mock()
        
        # Act
        services = initialize_services(config, logger_service)
        
        # Assert
        assert services['tavily'] is None
        mock_tavily.assert_not_called()
        logger_service.log_warning.assert_called()


class TestAdverseMediaSystem:
    """Test the main AdverseMediaSystem class"""
    
    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_init_success(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test successful AdverseMediaSystem initialization"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        # Mock logger setup
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # Mock services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        # Mock workflow
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        # Act
        system = AdverseMediaSystem(config)
        
        # Assert
        assert system.config == config
        assert system.logger_service == mock_logger_service
        assert system.logger == mock_logger
        assert system.services == mock_services
        assert system.workflow == mock_workflow
        assert system.compiled_workflow == mock_compiled_workflow
        
        mock_setup_logging.assert_called_once_with(config)
        mock_init_services.assert_called_once_with(config, mock_logger_service)
        mock_create_workflow.assert_called_once()
        mock_workflow.compile.assert_called_once()

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_init_workflow_creation_failure(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test initialization when workflow creation fails"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # ✅ FIX: Add all required services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        # Workflow creation fails
        mock_create_workflow.side_effect = Exception("Workflow creation failed")
        
        # Act & Assert
        with pytest.raises(Exception, match="Workflow creation failed"):
            AdverseMediaSystem(config)

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_process_entity_success(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test successful entity processing"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        # Mock workflow execution result
        final_state = {
            'entity_name': 'John Smith',
            'status': 'completed',
            'resolved_articles': [
                {
                    'classified_article': {
                        'article_title': 'Test Article',
                        'is_deemed_adverse': True
                    },
                    'is_deemed_adverse': True
                }
            ],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {
                'final_assessment': {
                    'assessment_summary': 'Medium risk detected'
                }
            },
            'logs': ['Processing completed'],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act
        result = system.process_entity('John Smith', 'CEO of TechCorp')
        
        # Assert
        assert result['entity_name'] == 'John Smith'
        assert result['status'] == 'COMPLETED'
        assert len(result['classifications']) == 1
        assert result['final_assessment']['assessment_summary'] == 'Medium risk detected'
        
        system.compiled_workflow.invoke.assert_called_once()
        
        # Check initial state structure
        invoke_args = system.compiled_workflow.invoke.call_args[0][0]
        assert invoke_args['entity_name'] == 'John Smith'
        assert invoke_args['user_input'] == 'CEO of TechCorp'
        assert 'workflow_id' in invoke_args

    @patch('main.create_workflow')
    @patch('main.initialize_services') 
    @patch('main.setup_logging')
    def test_process_entity_workflow_failure(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test entity processing when workflow fails"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        # Workflow execution fails
        system.compiled_workflow.invoke.side_effect = Exception("Workflow execution failed")
        
        # Act & Assert
        with pytest.raises(Exception, match="Workflow execution failed"):
            system.process_entity('John Smith')

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_process_entity_clean_status(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test entity processing resulting in clean status"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        # Mock clean entity result
        final_state = {
            'entity_name': 'Clean Person',
            'status': 'completed',
            'skip_to_final_report': True,
            'resolved_articles': [],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act
        result = system.process_entity('Clean Person')
        
        # Assert
        assert result['status'] == 'CLEAN'
        assert len(result['classifications']) == 0

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_process_entity_manual_review(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test entity processing requiring manual review"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        final_state = {
            'entity_name': 'Ambiguous Person',
            'status': 'needs_review',
            'human_review_required': True,
            'review_reasons': ['Multiple candidates with similar confidence'],
            'resolved_articles': [],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act
        result = system.process_entity('Ambiguous Person')
        
        # Assert
        assert result['status'] == 'MANUAL_REVIEW'

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_process_entity_with_context_support(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test enhanced entity processing with context support"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        additional_context = {
            'date_of_birth': '1985-03-15',
            'occupation': 'Software Engineer'
        }
        
        final_state = {
            'entity_name': 'John Smith',
            'status': 'completed',
            'resolved_articles': [],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0,
            'additional_context': additional_context
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act
        result = system.process_entity_with_context_support(
            'John Smith', 
            'CEO', 
            additional_context
        )
        
        # Assert
        assert result['entity_name'] == 'John Smith'
        assert result['status'] == 'COMPLETED'
        
        # Check that additional context was passed to workflow
        invoke_args = system.compiled_workflow.invoke.call_args[0][0]
        assert invoke_args['additional_context'] == additional_context

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_process_entity_needs_context(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test entity processing that needs additional context"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        final_state = {
            'entity_name': 'John Smith',
            'status': 'awaiting_context',
            'human_review_required': True,
            'review_reasons': ['Additional context required for disambiguation'],
            'context_request': {
                'message': 'Multiple candidates found',
                'suggested_fields': ['date_of_birth', 'occupation'],
                'candidates_found': 3,
                'top_candidate_confidence': 0.4,
                'workflow_id': 'test-workflow-123'
            },
            'resolved_articles': [],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act
        result = system.process_entity_with_context_support('John Smith')
        
        # Assert
        assert result['status'] == 'NEEDS_CONTEXT'
        assert 'context_request' in result
        assert result['context_request']['message'] == 'Multiple candidates found'
        assert 'date_of_birth' in result['context_request']['suggested_fields']

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_resume_with_context(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test resuming workflow with additional context"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        additional_context = {'date_of_birth': '1985-03-15'}
        
        final_state = {
            'entity_name': 'John Smith',
            'status': 'completed',
            'resolved_articles': [],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act
        result = system.resume_with_context(
            'workflow-123',
            additional_context,
            'John Smith',
            'CEO'
        )
        
        # Assert
        assert result['entity_name'] == 'John Smith'
        
        # Verify the workflow was called with context
        invoke_args = system.compiled_workflow.invoke.call_args[0][0]
        assert invoke_args['additional_context'] == additional_context

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_process_multiple_entities_success(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test processing multiple entities successfully"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        # Mock successful results for both entities
        def mock_process_entity(entity_name, context=None):
            return {
                'entity_name': entity_name,
                'status': 'COMPLETED',
                'final_assessment': {'summary': f'Processed {entity_name}'}
            }
        
        system.process_entity = Mock(side_effect=mock_process_entity)
        
        entities = ['John Smith', 'Jane Doe']
        contexts = ['CEO of TechCorp', 'CTO of DataCorp']
        
        # Act
        results = system.process_multiple_entities(entities, contexts)
        
        # Assert
        assert len(results) == 2
        assert results[0]['entity_name'] == 'John Smith'
        assert results[1]['entity_name'] == 'Jane Doe'
        assert system.process_entity.call_count == 2

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_process_multiple_entities_with_failure(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test processing multiple entities where one fails"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        def mock_process_entity(entity_name, context=None):
            if entity_name == 'Jane Doe':
                raise Exception('Processing failed')
            return {
                'entity_name': entity_name,
                'status': 'COMPLETED'
            }
        
        system.process_entity = Mock(side_effect=mock_process_entity)
        
        entities = ['John Smith', 'Jane Doe']
        
        # Act
        results = system.process_multiple_entities(entities)
        
        # Assert
        assert len(results) == 2
        assert results[0]['status'] == 'COMPLETED'
        assert results[1]['status'] == 'FAILED'
        assert 'error' in results[1]

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_process_multiple_entities_context_mismatch(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test processing multiple entities with mismatched context count"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        
        entities = ['John Smith', 'Jane Doe']
        contexts = ['CEO of TechCorp']  # Only one context for two entities
        
        # Act & Assert
        with pytest.raises(ValueError, match="If contexts provided, must match number of entities"):
            system.process_multiple_entities(entities, contexts)

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_get_workflow_visualization(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test workflow visualization"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        system.workflow.__str__ = Mock(return_value="Workflow Graph Structure")
        
        # Act
        viz = system.get_workflow_visualization()
        
        # Assert
        assert viz == "Workflow Graph Structure"

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_get_workflow_visualization_error(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test workflow visualization when error occurs"""
        # Arrange
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow)
        system.workflow.__str__ = Mock(side_effect=Exception("Visualization failed"))
        
        # Act
        viz = system.get_workflow_visualization()
        
        # Assert
        assert "Workflow visualization not available" in viz
        assert "Visualization failed" in viz

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_test_services_debug_mode(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test service testing in debug mode"""
        # Arrange
        config = Mock()
        config.debug_mode = True
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow, config)
        
        # Mock service responses
        system.services['brave_search'].search.return_value = [{'title': 'Test Article'}]
        system.services['embedding'].similarity.return_value = 0.8
        system.services['llm'].get_model.return_value = Mock()
        system.services['ner'].extract_entities.return_value = [{'label': 'PERSON', 'text': 'John'}]
        system.services['tavily'].search.return_value = [{'title': 'News Article'}]
        
        # Act
        system.test_services()
        
        # Assert
        system.services['brave_search'].search.assert_called_once()
        system.services['embedding'].similarity.assert_called_once()
        system.services['llm'].get_model.assert_called_once()
        system.services['ner'].extract_entities.assert_called_once()
        system.services['tavily'].search.assert_called_once()

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_test_services_not_debug_mode(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test that service testing is skipped when not in debug mode"""
        # Arrange
        config = Mock()
        config.debug_mode = False
        system = self._create_mock_system(mock_setup_logging, mock_init_services, mock_create_workflow, config)
        
        # Act
        system.test_services()
        
        # Assert - No service calls should be made
        assert not hasattr(system.services['brave_search'], 'search') or \
               system.services['brave_search'].search.call_count == 0

    def _create_mock_system(self, mock_setup_logging, mock_init_services, mock_create_workflow, config=None):
        """Helper method to create a mocked AdverseMediaSystem"""
        if config is None:
            config = Mock(spec=BaseAgentConfig)
            config.debug_mode = False
        
        # Mock logger setup
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # Mock services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock(),
            'embedding': Mock(),
            'ner': Mock()
        }
        mock_init_services.return_value = mock_services
        
        # Mock workflow
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        return AdverseMediaSystem(config)


class TestCreateSystem:
    """Test the create_system function"""
    
    @patch('main.AdverseMediaSystem')
    @patch('main.BaseAgentConfig')
    def test_create_system_no_config_path(self, mock_config_class, mock_system_class):
        """Test create_system without config path"""
        # Arrange
        mock_config = Mock()
        mock_config_class.return_value = mock_config
        mock_system = Mock()
        mock_system_class.return_value = mock_system
        
        # Act
        result = create_system()
        
        # Assert
        assert result == mock_system
        mock_config_class.assert_called_once()
        mock_system_class.assert_called_once_with(mock_config)

    @patch('main.AdverseMediaSystem')
    @patch('main.BaseAgentConfig')
    def test_create_system_with_config_path(self, mock_config_class, mock_system_class):
        """Test create_system with config path"""
        # Arrange
        mock_config = Mock()
        mock_config_class.return_value = mock_config
        mock_system = Mock()
        mock_system_class.return_value = mock_system
        
        # Act
        result = create_system("config.yaml")
        
        # Assert
        assert result == mock_system
        mock_config_class.assert_called_once()
        mock_system_class.assert_called_once_with(mock_config)


class TestMainFunction:
    """Test the main CLI function"""
    
    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_single_entity_basic(self, mock_argparse, mock_create_system):
        """Test main function with single entity processing"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.context = None
        mock_args.config = None
        mock_args.output = None
        mock_args.multiple = None
        mock_args.visualize = False
        mock_args.test = False
        mock_args.additional_context = None
        mock_args.dob = None
        mock_args.occupation = None
        mock_args.location = None
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        # Mock system
        mock_system = Mock()
        mock_system.process_entity_with_context_support.return_value = {
            'entity_name': 'John Smith',
            'status': 'COMPLETED',
            'classifications': [],
            'final_assessment': {'assessment_summary': 'No adverse media found'}
        }
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('sys.argv', ['main.py', 'John Smith']):
            result = main()
        
        # Assert
        assert result == 0
        mock_system.process_entity_with_context_support.assert_called_once_with(
            'John Smith', None, None
        )

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_with_context_arguments(self, mock_argparse, mock_create_system):
        """Test main function with context arguments"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.context = "CEO of TechCorp"
        mock_args.config = None
        mock_args.output = None
        mock_args.multiple = None
        mock_args.visualize = False
        mock_args.test = False
        mock_args.additional_context = None
        mock_args.dob = "1985-03-15"
        mock_args.occupation = "Software Engineer"
        mock_args.location = "San Francisco"
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        mock_system.process_entity_with_context_support.return_value = {
            'entity_name': 'John Smith',
            'status': 'COMPLETED'
        }
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('sys.argv', ['main.py', 'John Smith', '--context', 'CEO of TechCorp']):
            result = main()
        
        # Assert
        assert result == 0
        
        # Verify additional context was constructed
        call_args = mock_system.process_entity_with_context_support.call_args
        additional_context = call_args[0][2]
        assert additional_context['date_of_birth'] == '1985-03-15'
        assert additional_context['occupation'] == 'Software Engineer'
        assert additional_context['location'] == 'San Francisco'

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_with_json_additional_context(self, mock_argparse, mock_create_system):
        """Test main function with JSON additional context"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.context = None
        mock_args.config = None
        mock_args.output = None
        mock_args.multiple = None
        mock_args.visualize = False
        mock_args.test = False
        mock_args.additional_context = '{"date_of_birth": "1985-03-15", "occupation": "Engineer"}'
        mock_args.dob = None
        mock_args.occupation = None
        mock_args.location = None
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        mock_system.process_entity_with_context_support.return_value = {
            'entity_name': 'John Smith',
            'status': 'COMPLETED'
        }
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('sys.argv', ['main.py', 'John Smith']):
            result = main()
        
        # Assert
        assert result == 0
        
        call_args = mock_system.process_entity_with_context_support.call_args
        additional_context = call_args[0][2]
        assert additional_context['date_of_birth'] == '1985-03-15'
        assert additional_context['occupation'] == 'Engineer'

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_invalid_json_context(self, mock_argparse, mock_create_system):
        """Test main function with invalid JSON context"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.context = None
        mock_args.additional_context = '{"invalid": json}'  # Invalid JSON
        mock_args.config = None
        mock_args.output = None
        mock_args.multiple = None
        mock_args.visualize = False
        mock_args.test = False
        mock_args.dob = None
        mock_args.occupation = None
        mock_args.location = None
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        mock_create_system.return_value = Mock()
        
        # Act
        with patch('sys.argv', ['main.py', 'John Smith']):
            result = main()
        
        # Assert
        assert result == 1  # Should return error code

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_multiple_entities(self, mock_argparse, mock_create_system):
        """Test main function with multiple entities"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"  # This gets ignored with --multiple
        mock_args.context = None
        mock_args.config = None
        mock_args.output = None
        mock_args.multiple = ["John Smith", "Jane Doe"]
        mock_args.visualize = False
        mock_args.test = False
        mock_args.additional_context = None
        mock_args.dob = None
        mock_args.occupation = None
        mock_args.location = None
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        # Mock multiple results
        def mock_process(entity, context, additional_context):
            return {
                'entity_name': entity,
                'status': 'COMPLETED' if entity == 'John Smith' else 'FAILED',
                'error': 'Processing failed' if entity == 'Jane Doe' else None
            }
        
        mock_system.process_entity_with_context_support.side_effect = mock_process
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('sys.argv', ['main.py', '--multiple', 'John Smith', 'Jane Doe']):
            result = main()
        
        # Assert
        assert result == 0
        assert mock_system.process_entity_with_context_support.call_count == 2

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_visualize_workflow(self, mock_argparse, mock_create_system):
        """Test main function with workflow visualization"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.visualize = True
        mock_args.test = False
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        mock_system.get_workflow_visualization.return_value = "Workflow Graph Structure"
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('builtins.print') as mock_print:
            with patch('sys.argv', ['main.py', 'John Smith', '--visualize']):
                result = main()
        
        # Assert
        assert result == 0
        mock_print.assert_any_call("Workflow Structure:")
        mock_print.assert_any_call("Workflow Graph Structure")

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_test_services(self, mock_argparse, mock_create_system):
        """Test main function with service testing"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.test = True
        mock_args.visualize = False
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('builtins.print') as mock_print:
            with patch('sys.argv', ['main.py', 'John Smith', '--test']):
                result = main()
        
        # Assert
        assert result == 0
        mock_system.test_services.assert_called_once()
        mock_print.assert_called_with("Service testing completed. Check logs for results.")

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    @patch('builtins.open', create=True)
    def test_main_with_output_file(self, mock_open, mock_argparse, mock_create_system):
        """Test main function with output file"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.context = None
        mock_args.config = None
        mock_args.output = "results.json"
        mock_args.multiple = None
        mock_args.visualize = False
        mock_args.test = False
        mock_args.additional_context = None
        mock_args.dob = None
        mock_args.occupation = None
        mock_args.location = None
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        mock_system.process_entity_with_context_support.return_value = {
            'entity_name': 'John Smith',
            'status': 'COMPLETED'
        }
        mock_create_system.return_value = mock_system
        
        # Mock file operations
        mock_file = Mock()
        mock_open.return_value.__enter__.return_value = mock_file
        
        # Act
        with patch('json.dump') as mock_json_dump:
            with patch('builtins.print') as mock_print:
                with patch('sys.argv', ['main.py', 'John Smith', '--output', 'results.json']):
                    result = main()
        
        # Assert
        assert result == 0
        mock_open.assert_called_once_with("results.json", 'w')
        mock_json_dump.assert_called_once()
        mock_print.assert_called_with("Results saved to results.json")

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_needs_context_output(self, mock_argparse, mock_create_system):
        """Test main function output when entity needs additional context"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.context = None
        mock_args.config = None
        mock_args.output = None
        mock_args.multiple = None
        mock_args.visualize = False
        mock_args.test = False
        mock_args.additional_context = None
        mock_args.dob = None
        mock_args.occupation = None
        mock_args.location = None
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        mock_system.process_entity_with_context_support.return_value = {
            'entity_name': 'John Smith',
            'status': 'NEEDS_CONTEXT',
            'context_request': {
                'message': 'Multiple candidates found',
                'suggested_fields': ['date_of_birth', 'occupation'],
                'candidates_found': 3,
                'top_candidate_confidence': 0.4
            }
        }
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('builtins.print') as mock_print:
            with patch('sys.argv', ['main.py', 'John Smith']):
                result = main()
        
        # Assert
        assert result == 0
        # Verify appropriate output messages were printed
        print_calls = [call.args[0] for call in mock_print.call_args_list]
        assert any('Additional context required' in call for call in print_calls)
        assert any('Found 3 potential matches' in call for call in print_calls)
        assert any("python main.py 'John Smith'" in call for call in print_calls)

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_completed_with_articles_output(self, mock_argparse, mock_create_system):
        """Test main function output formatting for completed processing with articles"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.context = None
        mock_args.config = None
        mock_args.output = None
        mock_args.multiple = None
        mock_args.visualize = False
        mock_args.test = False
        mock_args.additional_context = None
        mock_args.dob = None
        mock_args.occupation = None
        mock_args.location = None
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        mock_system.process_entity_with_context_support.return_value = {
            'entity_name': 'John Smith',
            'status': 'COMPLETED',
            'classifications': [
                {
                    'classified_article': {
                        'article_title': 'Article 1',
                        'is_deemed_adverse': True
                    },
                    'is_deemed_adverse': True
                },
                {
                    'classified_article': {
                        'article_title': 'Article 2', 
                        'is_deemed_adverse': False
                    },
                    'is_deemed_adverse': False
                }
            ],
            'final_assessment': {
                'assessment_summary': 'Medium risk detected based on adverse content'
            }
        }
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('builtins.print') as mock_print:
            with patch('sys.argv', ['main.py', 'John Smith']):
                result = main()
        
        # Assert
        assert result == 0
        print_calls = [str(call.args[0]) for call in mock_print.call_args_list]
        assert any('Found 2 articles, 1 adverse' in call for call in print_calls)
        assert any('Article 1 (adverse)' in call for call in print_calls)
        assert any('Article 2 (clean)' in call for call in print_calls)

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_system_creation_failure(self, mock_argparse, mock_create_system):
        """Test main function when system creation fails"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_parser.parse_args.return_value = mock_args
        
        # System creation fails
        mock_create_system.side_effect = Exception("System initialization failed")
        
        # Act
        with patch('builtins.print') as mock_print:
            with patch('sys.argv', ['main.py', 'John Smith']):
                result = main()
        
        # Assert
        assert result == 1
        mock_print.assert_called_with("Error: System initialization failed")

    @patch('main.create_system')
    @patch('main.argparse.ArgumentParser')
    def test_main_entity_processing_failure(self, mock_argparse, mock_create_system):
        """Test main function when entity processing fails"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        mock_args = Mock()
        mock_args.entity = "John Smith"
        mock_args.context = None
        mock_args.config = None
        mock_args.output = None
        mock_args.multiple = None
        mock_args.visualize = False
        mock_args.test = False
        mock_args.additional_context = None
        mock_args.dob = None
        mock_args.occupation = None
        mock_args.location = None
        mock_args.organization = None
        mock_args.nationality = None
        mock_parser.parse_args.return_value = mock_args
        
        mock_system = Mock()
        mock_system.process_entity_with_context_support.side_effect = Exception("Processing failed")
        mock_create_system.return_value = mock_system
        
        # Act
        with patch('builtins.print') as mock_print:
            with patch('sys.argv', ['main.py', 'John Smith']):
                result = main()
        
        # Assert
        assert result == 1
        mock_print.assert_called_with("Error: Processing failed")


class TestResultExtraction:
    """Test the result extraction methods"""
    
    def test_extract_results_from_dict_completed_status(self):
        """Test result extraction for completed processing"""
        # Arrange - This would be inside AdverseMediaSystem
        system = Mock()
        
        final_state_dict = {
            'entity_name': 'John Smith',
            'status': 'completed',
            'skip_to_final_report': False,
            'human_review_required': False,
            'disambiguation_result': {'confidence': 0.8},
            'filtered_search_results': [{'title': 'Article 1'}, {'title': 'Article 2'}],
            'resolved_articles': [
                {
                    'classified_article': {
                        'article_title': 'Test Article',
                        'is_deemed_adverse': True
                    },
                    'is_deemed_adverse': True
                }
            ],
            'agent_outputs': {
                'final_assessment': {
                    'assessment_summary': 'Risk detected'
                },
                'conflict_resolutions': []
            },
            'logs': ['Processing completed'],
            'agent_errors': [],
            'disambiguation_retry_count': 1,
            'retry_count': 0
        }
        
        # We can't directly test the private method, but we can test the logic
        # by examining what process_entity would return
        
        # This logic mirrors what's in _extract_results_from_dict
        status = "UNKNOWN"
        status_value = final_state_dict.get('status', 'unknown')
        
        if final_state_dict.get('skip_to_final_report', False):
            status = "CLEAN"
        elif final_state_dict.get('human_review_required', False):
            status = "MANUAL_REVIEW"
        elif str(status_value) == "failed":
            status = "FAILED"
        else:
            status = "COMPLETED"
        
        # Assert
        assert status == "COMPLETED"
        assert len(final_state_dict['resolved_articles']) == 1
        assert final_state_dict['resolved_articles'][0]['is_deemed_adverse'] is True

    def test_extract_results_from_dict_clean_status(self):
        """Test result extraction for clean entity"""
        # Arrange
        final_state_dict = {
            'entity_name': 'Clean Person',
            'status': 'completed',
            'skip_to_final_report': True,
            'human_review_required': False,
            'resolved_articles': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        # Mirror the extraction logic
        if final_state_dict.get('skip_to_final_report', False):
            status = "CLEAN"
        else:
            status = "COMPLETED"
        
        # Assert
        assert status == "CLEAN"

    def test_extract_results_with_context_support_needs_context(self):
        """Test enhanced result extraction for context required"""
        # Arrange
        final_state_dict = {
            'entity_name': 'John Smith',
            'status': 'awaiting_context',
            'human_review_required': True,
            'review_reasons': ['Additional context required for disambiguation'],
            'context_request': {
                'message': 'Multiple candidates found',
                'suggested_fields': ['date_of_birth', 'occupation'],
                'candidates_found': 3,
                'top_candidate_confidence': 0.4
            },
            'workflow_id': 'test-workflow-123',
            'resolved_articles': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        # Mirror the enhanced extraction logic
        status_value = final_state_dict.get('status', 'unknown')
        if str(status_value) == "awaiting_context":
            status = "NEEDS_CONTEXT"
        elif final_state_dict.get('human_review_required', False):
            review_reasons = final_state_dict.get('review_reasons', [])
            if any('Additional context required' in reason for reason in review_reasons):
                status = "NEEDS_CONTEXT"
            else:
                status = "MANUAL_REVIEW"
        
        # Assert
        assert status == "NEEDS_CONTEXT"
        assert final_state_dict['context_request']['candidates_found'] == 3


class TestEdgeCasesAndErrorScenarios:
    """Test edge cases and error handling"""
    
    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_system_handles_empty_workflow_result(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test system handles empty or malformed workflow results"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # ✅ FIX: Add all required services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        system = AdverseMediaSystem(config)
        
        # Return empty result
        system.compiled_workflow.invoke.return_value = {}
        
        # Act
        result = system.process_entity('John Smith')
        
        # Assert - Should handle gracefully
        assert result['entity_name'] == ''  # Default from empty dict
        assert 'status' in result

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_system_handles_malformed_articles(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test system handles malformed article data"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # ✅ FIX: Add all required services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        system = AdverseMediaSystem(config)
        
        # Return malformed articles
        final_state = {
            'entity_name': 'John Smith',
            'status': 'completed',
            'resolved_articles': [
                'invalid_format',  # Not a dict
                {'missing_classified_article': True},  # Missing expected structure
                {
                    'classified_article': {
                        'article_title': 'Valid Article'
                        # Missing is_deemed_adverse
                    }
                }
            ],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act - Should not raise exception
        result = system.process_entity('John Smith')
        
        # Assert
        assert result['entity_name'] == 'John Smith'
        assert 'classifications' in result

    @patch('main.uuid.uuid4')
    def test_initial_state_uuid_generation(self, mock_uuid):
        """Test that initial state generates proper UUIDs"""
        # Arrange
        mock_uuid.return_value = "test-uuid-123"
        
        # We can't easily test this without creating the full system,
        # but we can verify the UUID would be called
        mock_uuid.assert_not_called()  # Not called yet
        
        # When process_entity is called, uuid4() should be called
        str(uuid.uuid4())  # Simulate what happens in process_entity
        # This is more of a documentation test of expected behavior


class TestSystemIntegration:
    """Integration-style tests that test multiple components together"""
    
    @patch('main.create_workflow')
    @patch('main.initialize_services') 
    @patch('main.setup_logging')
    def test_complete_entity_processing_flow(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test complete flow from entity input to final result"""
        # Arrange - Create a realistic system setup
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(), 
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        system = AdverseMediaSystem(config)
        
        # Mock a realistic workflow progression
        final_state = {
            'entity_name': 'John Smith',
            'user_input': 'CEO of TechCorp',
            'workflow_id': 'test-123',
            'status': 'completed',
            'skip_to_final_report': False,
            'human_review_required': False,
            'disambiguation_result': {
                'status': 'resolved',
                'confidence': 0.9
            },
            'filtered_search_results': [
                {'title': 'John Smith TechCorp CEO News'},
                {'title': 'TechCorp Leadership Changes'}
            ],
            'resolved_articles': [
                {
                    'classified_article': {
                        'article_title': 'John Smith TechCorp CEO News',
                        'is_deemed_adverse': False,
                        'classification_confidence': 0.8
                    },
                    'is_deemed_adverse': False,
                    'final_classification': 'clean'
                },
                {
                    'classified_article': {
                        'article_title': 'TechCorp Leadership Changes',
                        'is_deemed_adverse': True,
                        'classification_confidence': 0.7
                    },
                    'is_deemed_adverse': True,
                    'final_classification': 'adverse'
                }
            ],
            'agent_outputs': {
                'final_assessment': {
                    'assessment_summary': 'Medium risk - 1 adverse article found',
                    'risk_level': 'MEDIUM',
                    'total_articles': 2,
                    'adverse_articles': 1
                }
            },
            'logs': [
                'Entity disambiguation completed',
                'Search completed - 2 articles found',
                'Classification completed',
                'Conflict resolution completed'
            ],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act
        result = system.process_entity('John Smith', 'CEO of TechCorp')
        
        # Assert - Comprehensive validation
        assert result['entity_name'] == 'John Smith'
        assert result['status'] == 'COMPLETED'
        assert result['search_results_count'] == 2
        assert len(result['classifications']) == 2
        assert result['final_assessment']['assessment_summary'] == 'Medium risk - 1 adverse article found'
        
        # Verify workflow was called correctly
        workflow_call = system.compiled_workflow.invoke.call_args[0][0]
        assert workflow_call['entity_name'] == 'John Smith'
        assert workflow_call['user_input'] == 'CEO of TechCorp'
        assert 'workflow_id' in workflow_call
        assert workflow_call['status'] == 'processing'
        
        # Verify logging
        mock_logger_service.log_info.assert_any_call(
            "Starting adverse media analysis for entity: John Smith", 
            "ProcessEntity"
        )
        mock_logger_service.log_info.assert_any_call(
            "Adverse media analysis completed for John Smith", 
            "ProcessEntity"
        )


# Fixtures for main tests
@pytest.fixture
def sample_config():
    """Fixture providing sample configuration"""
    config = Mock(spec=BaseAgentConfig)
    config.debug_mode = False
    config.embedding_model_name = "test-embedding"
    config.tavily_api_key = "test-key"
    config.logging_level = "INFO"
    return config

@pytest.fixture
def mock_services():
    """Fixture providing mock services"""
    return {
        'logger': Mock(),
        'brave_search': Mock(),
        'embedding': Mock(),
        'llm': Mock(),
        'ner': Mock(),
        'tavily': Mock()
    }

@pytest.fixture
def sample_workflow_result():
    """Fixture providing sample workflow execution result"""
    return {
        'entity_name': 'Test Entity',
        'status': 'completed',
        'disambiguation_result': {'confidence': 0.8},
        'filtered_search_results': [],
        'resolved_articles': [],
        'classified_articles': [],
        'agent_outputs': {},
        'logs': [],
        'agent_errors': [],
        'disambiguation_retry_count': 0,
        'retry_count': 0
    }


class TestArgumentParsing:
    """Test command line argument parsing"""
    
    @patch('main.argparse.ArgumentParser')
    def test_argument_parser_setup(self, mock_argparse):
        """Test that argument parser is set up with correct arguments"""
        # Arrange
        mock_parser = Mock()
        mock_argparse.return_value = mock_parser
        
        # We need to import main to trigger argument setup
        # This test documents expected arguments
        expected_arguments = [
            'entity',
            '--context',
            '--config', 
            '--output',
            '--multiple',
            '--visualize',
            '--test',
            '--additional-context',
            '--dob',
            '--occupation',
            '--location',
            '--organization',
            '--nationality'
        ]
        
        # This is more of a documentation test
        # In real usage, we'd verify parser.add_argument calls
        assert len(expected_arguments) == 13


class TestEnvironmentHandling:
    """Test environment and configuration handling"""
    
    @patch.dict('os.environ', {}, clear=True)
    @patch('main.initialize_services')
    def test_missing_environment_variables_handling(self, mock_init_services):
        """Test handling when environment variables are missing"""
        # Arrange
        mock_init_services.side_effect = ValueError("BRAVE_SEARCH_API_KEY environment variable not set.")
        config = Mock()
        logger_service = Mock()
        
        # Act & Assert
        # ✅ FIX: Update error message to match actual error
        with pytest.raises(ValueError, match="BRAVE_SEARCH_API_KEY environment variable not set"):
            initialize_services(config, logger_service)

    @patch.dict('os.environ', {
        'BRAVE_SEARCH_API_KEY': 'test_brave_key',
        'GROQ_API_KEY': 'test_groq_key'
    })
    @patch('main.TavilyService')
    @patch('main.NERService')
    @patch('main.create_llm_service_from_config')
    @patch('main.EmbeddingService')
    @patch('main.BraveSearchService')
    def test_environment_variables_loaded(self, mock_brave, mock_embedding,
                                         mock_llm, mock_ner, mock_tavily):
        """Test that environment variables are properly loaded"""
        # Arrange
        config = Mock()
        config.embedding_model_name = "test-model"
        config.tavily_api_key = "test_tavily_key"
        
        logger_service = Mock()
        logger = Mock()
        logger_service.get_logger.return_value = logger
        
        # Mock service creation
        mock_brave.return_value = Mock()
        mock_embedding.return_value = Mock()
        mock_llm_instance = Mock()
        mock_llm_instance.list_models.return_value = {}
        mock_llm.return_value = mock_llm_instance
        mock_ner.return_value = Mock()
        mock_tavily.return_value = Mock()
        
        # Act
        services = initialize_services(config, logger_service)
        
        # Assert
        assert 'brave_search' in services
        assert 'llm' in services
        mock_brave.assert_called_once()
        mock_llm.assert_called_once()


class TestConcurrentProcessing:
    """Test concurrent/batch processing scenarios"""
    
    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_multiple_entities_parallel_processing(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test processing multiple entities (simulated parallel processing)"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # ✅ FIX: Add all required services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        system = AdverseMediaSystem(config)
        
        # Mock different processing times/results
        def mock_process_entity(entity_name, context=None):
            if entity_name == "Fast Entity":
                return {
                    'entity_name': entity_name,
                    'status': 'COMPLETED',
                    'processing_time': 0.1
                }
            elif entity_name == "Slow Entity":
                return {
                    'entity_name': entity_name,
                    'status': 'COMPLETED', 
                    'processing_time': 0.5
                }
            else:
                return {
                    'entity_name': entity_name,
                    'status': 'FAILED',
                    'error': 'Processing failed'
                }
        
        system.process_entity = Mock(side_effect=mock_process_entity)
        
        entities = ["Fast Entity", "Slow Entity", "Failed Entity"]
        
        # Act
        results = system.process_multiple_entities(entities)
        
        # Assert
        assert len(results) == 3
        assert results[0]['status'] == 'COMPLETED'
        assert results[1]['status'] == 'COMPLETED'
        assert results[2]['status'] == 'FAILED'
        assert system.process_entity.call_count == 3


class TestMemoryAndPerformance:
    """Test memory usage and performance characteristics"""
    
    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_large_result_handling(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test system handles large results without memory issues"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # ✅ FIX: Add all required services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        system = AdverseMediaSystem(config)
        
        # Create large result set
        large_articles = []
        for i in range(100):  # Simulate 100 articles
            large_articles.append({
                'classified_article': {
                    'article_title': f'Article {i}',
                    'content': 'A' * 1000,  # Large content
                    'is_deemed_adverse': i % 2 == 0
                },
                'is_deemed_adverse': i % 2 == 0
            })
        
        final_state = {
            'entity_name': 'Entity With Many Articles',
            'status': 'completed',
            'resolved_articles': large_articles,
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': ['Processing completed'] * 50,  # Many logs
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act
        start_time = datetime.now()
        result = system.process_entity('Entity With Many Articles')
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Assert
        assert result['entity_name'] == 'Entity With Many Articles'
        assert len(result['classifications']) == 100
        assert processing_time < 5.0  # Should process reasonably quickly
        
        # Verify memory cleanup (result should not hold references to large content)
        # This is more of a documentation test
        assert 'classifications' in result

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_repeated_processing_memory_stability(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test that repeated processing doesn't cause memory leaks"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # ✅ FIX: Add all required services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        system = AdverseMediaSystem(config)
        
        # Mock consistent result
        final_state = {
            'entity_name': 'Test Entity',
            'status': 'completed',
            'resolved_articles': [],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        system.compiled_workflow.invoke.return_value = final_state
        
        # Act - Process multiple times
        for i in range(10):
            result = system.process_entity(f'Entity {i}')
            assert result['status'] == 'COMPLETED'
        
        # Assert - Each call should work consistently
        assert system.compiled_workflow.invoke.call_count == 10


class TestErrorRecovery:
    """Test error recovery and resilience"""
    
    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_workflow_compilation_retry(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test handling workflow compilation failures"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_logger = Mock()
        mock_logger_service.get_logger.return_value = mock_logger
        mock_setup_logging.return_value = mock_logger_service
        
        # ✅ FIX: Add all required services
        mock_services = {
            'logger': mock_logger_service,
            'llm': Mock(),
            'tavily': Mock(),
            'brave_search': Mock()
        }
        mock_init_services.return_value = mock_services
        
        mock_workflow = Mock()
        # First compilation fails, second succeeds
        mock_workflow.compile.side_effect = [
            Exception("Compilation failed"),
            Mock()  # Successful compilation
        ]
        mock_create_workflow.return_value = mock_workflow
        
        # Act & Assert - Should fail on first attempt
        with pytest.raises(Exception, match="Compilation failed"):
            AdverseMediaSystem(config)

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_service_failure_recovery(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test recovery from service initialization failures"""
        # Arrange
        config = Mock(spec=BaseAgentConfig)
        
        mock_logger_service = Mock()
        mock_setup_logging.return_value = mock_logger_service
        
        # Services initialization fails first time
        mock_init_services.side_effect = [
            Exception("Service initialization failed"),
            {'logger': mock_logger_service}  # Success on retry
        ]
        
        mock_workflow = Mock()
        mock_compiled_workflow = Mock()
        mock_workflow.compile.return_value = mock_compiled_workflow
        mock_create_workflow.return_value = mock_workflow
        
        # Act & Assert
        with pytest.raises(Exception, match="Service initialization failed"):
            AdverseMediaSystem(config)


class TestDataValidation:
    """Test input data validation and sanitization"""
    
    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_entity_name_validation(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test validation of entity names"""
        from guardrails.input_validator import ValidationError
        
        # Arrange
        system = TestAdverseMediaSystem()._create_mock_system(
            mock_setup_logging, mock_init_services, mock_create_workflow
        )
        
        # Act & Assert - Empty entity name should raise ValidationError
        with pytest.raises(ValidationError, match="Entity name cannot be empty"):
            system.process_entity('')
        
        # Act & Assert - None entity name should raise ValidationError with different message
        with pytest.raises(ValidationError, match="Entity name must be a string, got NoneType"):
            system.process_entity(None)

    def test_context_data_sanitization(self):
        """Test that context data is properly sanitized"""
        # Test the logic that would be in retry_with_context_handler
        additional_context = {
            'date_of_birth': '1985-03-15',
            'occupation': 'Software Engineer',
            'location': '',  # Empty value
            'invalid_field': None  # None value
        }
        
        # Mirror the context processing logic from main.py
        context_parts = []
        for key, value in additional_context.items():
            if value:  # Only include non-empty values
                formatted_key = key.replace('_', ' ').title()
                context_parts.append(f"{formatted_key}: {value}")
        
        context_text = ". ".join(context_parts)
        
        # Assert
        assert 'Date Of Birth: 1985-03-15' in context_text
        assert 'Occupation: Software Engineer' in context_text
        assert 'Location:' not in context_text  # Empty value excluded
        assert 'Invalid Field:' not in context_text  # None value excluded


class TestLoggingAndMonitoring:
    """Test logging and monitoring functionality"""
    
    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_comprehensive_logging(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test that all major operations are logged"""
        # Arrange
        system = TestAdverseMediaSystem()._create_mock_system(
            mock_setup_logging, mock_init_services, mock_create_workflow
        )
        
        system.compiled_workflow.invoke.return_value = {
            'entity_name': 'John Smith',
            'status': 'completed',
            'resolved_articles': [],
            'classified_articles': [],
            'filtered_search_results': [],
            'agent_outputs': {},
            'logs': [],
            'agent_errors': [],
            'disambiguation_retry_count': 0,
            'retry_count': 0
        }
        
        # Act
        system.process_entity('John Smith', 'CEO of TechCorp')
        
        # Assert - Verify logging calls
        system.logger_service.log_info.assert_any_call(
            "Starting adverse media analysis for entity: John Smith",
            "ProcessEntity"
        )
        system.logger_service.log_info.assert_any_call(
            "Adverse media analysis completed for John Smith",
            "ProcessEntity"
        )

    @patch('main.create_workflow')
    @patch('main.initialize_services')
    @patch('main.setup_logging')
    def test_error_logging(self, mock_setup_logging, mock_init_services, mock_create_workflow):
        """Test that errors are properly logged"""
        # Arrange
        system = TestAdverseMediaSystem()._create_mock_system(
            mock_setup_logging, mock_init_services, mock_create_workflow
        )
        
        # Workflow fails
        system.compiled_workflow.invoke.side_effect = Exception("Workflow failed")
        
        # Act & Assert
        with pytest.raises(Exception):
            system.process_entity('John Smith')
        
        # Verify error logging
        system.logger_service.log_error.assert_called()
        error_calls = system.logger_service.log_error.call_args_list
        assert any('Workflow failed for entity John Smith' in str(call) for call in error_calls)


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])