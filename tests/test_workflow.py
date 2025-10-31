# tests/unit/test_workflow.py
import pytest
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any
import uuid

# Import the functions we're testing
from workflow import (
    should_continue_after_disambiguation,
    should_continue_after_search,
    should_retry_with_context,
    context_required_handler,
    retry_with_context_handler,
    clean_entity_handler,
    manual_review_handler,
    failed_processing_handler,
    create_entity_disambiguation_wrapper,
    create_search_agent_wrapper,
    create_workflow
)

# Import required classes for testing
from core.exceptions import BaseAdverseMediaException, ErrorSeverity
from core.state import AgentStatus, ProcessingStatus
from config.settings import BaseAgentConfig


class TestDisambiguationRouting:
    """Test the disambiguation routing logic"""
    
    def test_should_continue_after_disambiguation_resolved_high_confidence(self):
        """Test routing when disambiguation resolved with high confidence"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'resolved',
                'confidence_score': 0.8
            }
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "search_strategy"

    def test_should_continue_after_disambiguation_resolved_low_confidence(self):
        """Test routing when disambiguation resolved with low confidence"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'resolved',
                'confidence_score': 0.4
            }
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "manual_review"

    def test_should_continue_after_disambiguation_needs_review(self):
        """Test routing when disambiguation needs review"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'needs_review',
                'confidence_score': 0.5
            }
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "manual_review"

    def test_should_continue_after_disambiguation_needs_context(self):
        """Test routing when disambiguation needs additional context"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'needs_context',
                'confidence_score': 0.3
            }
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "context_required"

    def test_should_continue_after_disambiguation_no_matches_retry(self):
        """Test routing when no matches found but can retry"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'no_matches',
                'confidence_score': 0.0
            },
            'disambiguation_retry_count': 0
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "retry_disambiguation"
        assert state['disambiguation_retry_count'] == 1

    def test_should_continue_after_disambiguation_no_matches_max_retries(self):
        """Test routing when no matches and max retries exceeded"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'no_matches',
                'confidence_score': 0.0
            },
            'disambiguation_retry_count': 2
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "failed"

    def test_should_continue_after_disambiguation_error_critical(self):
        """Test routing when critical error occurs"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'error'
            },
            'agent_errors': [{
                'severity': ErrorSeverity.CRITICAL.value,
                'message': 'Critical error'
            }],
            'disambiguation_retry_count': 0
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "failed"

    def test_should_continue_after_disambiguation_error_retry(self):
        """Test routing when non-critical error with retry available"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'error'
            },
            'agent_errors': [{
                'severity': ErrorSeverity.MEDIUM.value,
                'message': 'Recoverable error'
            }],
            'disambiguation_retry_count': 0
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "retry_disambiguation"
        assert state['disambiguation_retry_count'] == 1

    def test_should_continue_after_disambiguation_error_max_retries(self):
        """Test routing when error and max retries exceeded"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'error'
            },
            'agent_errors': [{
                'severity': ErrorSeverity.MEDIUM.value,
                'message': 'Recoverable error'
            }],
            'disambiguation_retry_count': 1
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "manual_review"

    def test_should_continue_after_disambiguation_no_result(self):
        """Test routing when no disambiguation result"""
        # Arrange
        state = {}
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "failed"

    def test_should_continue_after_disambiguation_unknown_status(self):
        """Test routing with unknown status"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'unknown_status',
                'confidence_score': 0.5
            }
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert
        assert result == "failed"


class TestSearchRouting:
    """Test the search routing logic"""
    
    def test_should_continue_after_search_clean_entity_skip_flag(self):
        """Test routing when skip_to_final_report is True"""
        # Arrange
        state = {
            'skip_to_final_report': True,
            'agent_results': {}
        }
        
        # Act
        result = should_continue_after_search(state)
        
        # Assert
        assert result == "clean_entity"

    def test_should_continue_after_search_clean_entity_legacy(self):
        """Test routing via legacy clean_entity_likely flag"""
        # Arrange
        state = {
            'skip_to_final_report': False,
            'search_quality_metrics': {
                'clean_entity_likely': True
            },
            'agent_results': {}
        }
        
        # Act
        result = should_continue_after_search(state)
        
        # Assert
        assert result == "clean_entity"

    def test_should_continue_after_search_failed_can_retry(self):
        """Test routing when search failed but can retry"""
        # Arrange
        state = {
            'skip_to_final_report': False,
            'search_quality_metrics': {},
            'agent_results': {
                'search_agent': {
                    'status': 'failed'
                }
            },
            'retry_count': 0
        }
        
        # Act
        result = should_continue_after_search(state)
        
        # Assert
        assert result == "retry"
        assert state['retry_count'] == 1

    def test_should_continue_after_search_failed_max_retries(self):
        """Test routing when search failed and max retries exceeded"""
        # Arrange
        state = {
            'skip_to_final_report': False,
            'search_quality_metrics': {},
            'agent_results': {
                'search_agent': {
                    'status': 'failed'
                }
            },
            'retry_count': 1
        }
        
        # Act
        result = should_continue_after_search(state)
        
        # Assert
        assert result == "continue"  # Falls through to default

    def test_should_continue_after_search_success(self):
        """Test routing when search succeeds normally"""
        # Arrange
        state = {
            'skip_to_final_report': False,
            'search_quality_metrics': {},
            'agent_results': {
                'search_agent': {
                    'status': 'completed'
                }
            }
        }
        
        # Act
        result = should_continue_after_search(state)
        
        # Assert
        assert result == "continue"


class TestContextRouting:
    """Test the context handling routing logic"""
    
    def test_should_retry_with_context_has_context(self):
        """Test routing when additional context is provided"""
        # Arrange
        state = {
            'additional_context': {
                'date_of_birth': '1985-03-15',
                'occupation': 'Software Engineer'
            }
        }
        
        # Act
        result = should_retry_with_context(state)
        
        # Assert
        assert result == "retry_disambiguation"

    def test_should_retry_with_context_no_context(self):
        """Test routing when no additional context provided"""
        # Arrange
        state = {}
        
        # Act
        result = should_retry_with_context(state)
        
        # Assert
        assert result == "still_waiting"

    def test_should_retry_with_context_empty_context(self):
        """Test routing when additional context is empty"""
        # Arrange
        state = {
            'additional_context': None
        }
        
        # Act
        result = should_retry_with_context(state)
        
        # Assert
        assert result == "still_waiting"


class TestContextHandlers:
    """Test the context handling functions"""
    
    def test_context_required_handler(self):
        """Test context_required_handler function"""
        # Arrange
        state = {
            'logs': [],
            'disambiguation_result': {
                'review_reason': 'Multiple candidates with similar confidence'
            },
            'review_reasons': [],
            'all_candidates': [{'name': 'John Smith'}, {'name': 'John Smith Jr'}],
            'entity_name': 'John Smith'
        }
        
        # Act
        result = context_required_handler(state)
        
        # Assert
        assert result['status'] == 'awaiting_context'
        assert result['human_review_required'] is True
        assert len(result['logs']) == 1
        assert len(result['review_reasons']) == 1
        assert 'context_request' in result
        
        context_request = result['context_request']
        assert context_request['type'] == 'additional_context'
        assert context_request['message'] == 'Multiple candidates with similar confidence'
        assert 'date_of_birth' in context_request['suggested_fields']
        assert context_request['entity_name'] == 'John Smith'
        assert context_request['candidates_found'] == 2
        assert context_request['awaiting_retry'] is True

    def test_retry_with_context_handler_with_context(self):
        """Test retry_with_context_handler with additional context"""
        # Arrange
        state = {
            'user_input': 'Software engineer',
            'additional_context': {
                'date_of_birth': '1985-03-15',
                'occupation': 'Senior Engineer',
                'location': 'San Francisco'
            },
            'logs': [],
            'resolved_entity': {'name': 'Old Entity'},
            'disambiguation_result': {'status': 'old'},
            'context_request': {'message': 'old request'},
            'human_review_required': True,
            'disambiguation_retry_count': 1,
            'status': 'awaiting_context'
        }
        
        # Act
        result = retry_with_context_handler(state)
        
        # Assert
        assert 'Date Of Birth: 1985-03-15' in result['user_input']
        assert 'Occupation: Senior Engineer' in result['user_input']
        assert 'Location: San Francisco' in result['user_input']
        assert result['resolved_entity'] is None
        assert result['disambiguation_result'] is None
        assert result['context_request'] is None
        assert result['human_review_required'] is False
        assert result['disambiguation_retry_count'] == 0
        assert result['status'] == 'in_progress'
        assert len(result['logs']) == 2  # original + context received + retry log

    def test_retry_with_context_handler_without_context(self):
        """Test retry_with_context_handler without additional context"""
        # Arrange
        state = {
            'logs': [],
            'additional_context': None
        }
        
        # Act
        result = retry_with_context_handler(state)
        
        # Assert
        assert len(result['logs']) == 1
        assert 'No additional context provided' in result['logs'][0]

    def test_retry_with_context_handler_string_context(self):
        """Test retry_with_context_handler with string context"""
        # Arrange
        state = {
            'user_input': 'Engineer',
            'additional_context': 'Works at Google, born 1985',
            'logs': [],
            'disambiguation_retry_count': 0,
            'status': 'awaiting_context'
        }
        
        # Act
        result = retry_with_context_handler(state)
        
        # Assert
        assert 'Additional context: Works at Google, born 1985' in result['user_input']
        assert result['status'] == 'in_progress'


class TestStateHandlers:
    """Test the state handling functions"""
    
    def test_clean_entity_handler(self):
        """Test clean_entity_handler function"""
        # Arrange
        state = {
            'logs': [],
            'search_quality_metrics': {
                'final_assessment': 'No adverse content found',
                'overall_quality': 0.8,
                'skipped_classification_reason': 'Clean entity detected'
            },
            'filtered_search_results': [{'title': 'Article 1'}, {'title': 'Article 2'}],
            'agent_outputs': {}
        }
        
        # Act
        result = clean_entity_handler(state)
        
        # Assert
        assert result['status'] == 'completed'
        assert 'processing_end_time' in result
        assert len(result['logs']) == 1
        assert 'clean - finalizing' in result['logs'][0]
        
        final_assessment = result['agent_outputs']['final_assessment']
        assert final_assessment['final_risk_level'] == 'CLEAN'
        assert final_assessment['assessment_summary'] == 'No adverse content found'
        assert final_assessment['articles_found'] == 2
        assert final_assessment['search_quality'] == 0.8

    def test_manual_review_handler(self):
        """Test manual_review_handler function"""
        # Arrange
        state = {
            'logs': [],
            'review_reasons': []
        }
        
        # Act
        result = manual_review_handler(state)
        
        # Assert
        assert result['human_review_required'] is True
        assert result['status'] == 'needs_review'
        assert len(result['logs']) == 1
        assert len(result['review_reasons']) == 1
        assert 'Manual review required' in result['review_reasons'][0]

    def test_failed_processing_handler(self):
        """Test failed_processing_handler function"""
        # Arrange
        state = {
            'logs': []
        }
        
        # Act
        result = failed_processing_handler(state)
        
        # Assert
        assert result['status'] == 'failed'
        assert 'processing_end_time' in result
        assert len(result['logs']) == 1
        assert 'Processing failed' in result['logs'][0]


class TestAgentWrappers:
    """Test the agent wrapper functions"""
    
    @patch('workflow.AdverseMediaState')
    @patch('workflow.EntityCandidate')
    @patch('workflow.DisambiguationResult')
    def test_create_entity_disambiguation_wrapper_success(self, mock_disambiguation, mock_entity, mock_state, mock_logger_service):
        """Test entity disambiguation wrapper with successful execution"""
        # Arrange
        mock_agent = Mock()
        #mock_logger_service = Mock()
        
        # Mock the state object and its to_dict method
        mock_state_obj = Mock()
        mock_state_obj.to_dict.return_value = {
            'entity_name': 'John Smith',
            'status': 'completed',
            'disambiguation_result': {'confidence': 0.8}
        }
        mock_state.return_value = mock_state_obj
        
        mock_agent._run_implementation.return_value = mock_state_obj
        
        wrapper = create_entity_disambiguation_wrapper(mock_agent, mock_logger_service)
        
        input_state = {
            'entity_name': 'John Smith',
            'user_input': 'CEO of TechCorp',
            'workflow_id': 'test-123'
        }
        
        # Act
        result = wrapper(input_state)
        
        # Assert
        assert isinstance(result, dict)
        assert result['entity_name'] == 'John Smith'
        mock_agent._run_implementation.assert_called_once()

    def test_create_entity_disambiguation_wrapper_error(self, mock_logger_service):
        """Test entity disambiguation wrapper with error handling"""
        # Arrange
        mock_agent = Mock()
        mock_agent._run_implementation.side_effect = Exception("Test error")
        
        #mock_logger_service = Mock()
        #mock_logger_service.log_error = Mock()
        
        wrapper = create_entity_disambiguation_wrapper(mock_agent, mock_logger_service)
        
        input_state = {
            'entity_name': 'John Smith',
            'logs': [],
            'agent_errors': []
        }
        
        # Act
        result = wrapper(input_state)
        
        # Assert
        assert result['status'] == 'failed'
        assert len(result['logs']) == 1
        assert len(result['agent_errors']) == 1
        assert 'ERROR' in result['logs'][0]
        #mock_logger_service.log_error.assert_called_once()

    @patch('workflow.AdverseMediaState')
    @patch('workflow.SearchResult')
    def test_create_search_agent_wrapper_success(self, mock_search_result, mock_state, mock_logger_service):
        """Test search agent wrapper with successful execution"""
        # Arrange
        mock_agent = Mock()
        #mock_logger_service = Mock()
        
        # Mock the state object and its to_dict method
        mock_state_obj = Mock()
        mock_state_obj.to_dict.return_value = {
            'entity_name': 'John Smith',
            'status': 'completed',
            'filtered_search_results': []
        }
        mock_state.return_value = mock_state_obj
        
        mock_agent._run_implementation.return_value = mock_state_obj
        
        wrapper = create_search_agent_wrapper(mock_agent, mock_logger_service)
        
        input_state = {
            'entity_name': 'John Smith',
            'resolved_entity': {'name': 'John Smith'},
            'workflow_id': 'test-123'
        }
        
        # Act
        result = wrapper(input_state)
        
        # Assert
        assert isinstance(result, dict)
        assert result['entity_name'] == 'John Smith'
        mock_agent._run_implementation.assert_called_once()

    def test_create_search_agent_wrapper_error(self, mock_logger_service):
        """Test search agent wrapper with error handling"""
        # Arrange
        mock_agent = Mock()
        mock_agent._run_implementation.side_effect = Exception("Search error")
        
        #mock_logger_service = Mock()
        #mock_logger_service.log_error = Mock()
        
        wrapper = create_search_agent_wrapper(mock_agent, mock_logger_service)
        
        input_state = {
            'entity_name': 'John Smith',
            'logs': [],
            'agent_errors': []
        }
        
        # Act
        result = wrapper(input_state)
        
        # Assert
        assert result['status'] == 'failed'
        assert len(result['logs']) == 1
        assert len(result['agent_errors']) == 1
        assert 'Search error' in str(result['agent_errors'][0]['error'])


class TestWorkflowCreation:
    """Test the workflow creation function"""
    
    @patch('workflow.HybridConflictResolutionAgent')
    @patch('workflow.ClassificationAgent')
    @patch('workflow.SearchStrategyAgent')
    @patch('workflow.EntityDisambiguationAgent')
    @patch('workflow.StateGraph')
    def test_create_workflow_structure(self, mock_state_graph, mock_entity_agent,
                                       mock_search_agent, mock_classification_agent,
                                       mock_conflict_agent, mock_logger_service):
        """Test create_workflow creates proper workflow structure"""
        # Arrange
        mock_config = Mock(spec=BaseAgentConfig)
        mock_config.tavily_api_key = "test_key"
        mock_config.brave_api_key = "test_key"
        mock_config.groq_api_key = "test_key"
        mock_config.openai_api_key = "test_key"
        mock_config.primary_llm_model = "test_model"
        mock_config.secondary_llm_model = "test_model"
        mock_config.arbitration_llm_model = "test_model"
        mock_config.embedding_model_name = "test_embedding"
        mock_config.ner_model = "test_ner"
        mock_config.batch_size = 10
        mock_config.data_storage_path = "/test"
        mock_config.confidence_threshold = 0.8
        mock_config.max_retries = 3
        mock_config.timeout = 30
        mock_config.logging_level = "INFO"
        mock_config.enable_metrics = True
        mock_config.debug_mode = False
        mock_config.human_review_confidence_threshold = 0.9
        
        #mock_logger_service = Mock()
        mock_llm_service = Mock()
        mock_tavily_service = Mock()
        mock_brave_search_service = Mock()
        
        # Mock the StateGraph instance
        mock_workflow = Mock()
        mock_state_graph.return_value = mock_workflow
        
        # Act
        result = create_workflow(
            config=mock_config,
            logger=mock_logger_service,
            llm_service=mock_llm_service,
            tavily_service=mock_tavily_service,
            brave_search_service=mock_brave_search_service
        )
        
        # Assert
        assert result == mock_workflow
        mock_state_graph.assert_called_once_with(dict)
        
        # Verify agents were initialized
        mock_entity_agent.assert_called_once()
        mock_search_agent.assert_called_once()
        mock_classification_agent.assert_called_once()
        
        # Verify workflow methods were called
        assert mock_workflow.add_node.call_count >= 8  # Multiple nodes added
        mock_workflow.set_entry_point.assert_called_once_with("disambiguate")
        assert mock_workflow.add_conditional_edges.call_count >= 3  # Multiple conditional edges
        assert mock_workflow.add_edge.call_count >= 4  # Multiple edges

    @patch('workflow.create_conflict_resolution_wrapper')
    @patch('workflow.create_conflict_resolution_node')
    @patch('workflow.create_classification_wrapper')
    @patch('workflow.ClassificationAgent')
    @patch('workflow.SearchStrategyAgent')
    @patch('workflow.EntityDisambiguationAgent')
    @patch('workflow.StateGraph')
    def test_create_workflow_agent_configuration(self, mock_state_graph, mock_entity_agent,
                                                  mock_search_agent, mock_classification_agent,
                                                  mock_classification_wrapper, mock_conflict_node,
                                                  mock_conflict_wrapper, mock_logger_service):
        """Test that agents are configured with correct config objects"""
        # Arrange
        mock_config = Mock(spec=BaseAgentConfig)
        # Set all required attributes
        for attr in ['tavily_api_key', 'brave_api_key', 'groq_api_key', 'openai_api_key',
                    'primary_llm_model', 'secondary_llm_model', 'arbitration_llm_model',
                    'embedding_model_name', 'ner_model', 'batch_size', 'data_storage_path',
                    'confidence_threshold', 'max_retries', 'timeout', 'logging_level',
                    'enable_metrics', 'debug_mode', 'human_review_confidence_threshold']:
            if attr == 'logging_level':
                setattr(mock_config, attr, 'INFO')  # Use valid logging level
            else:
                setattr(mock_config, attr, f"test_{attr}")
        
        #mock_logger_service = Mock()
        mock_llm_service = Mock()
        mock_tavily_service = Mock()
        mock_brave_search_service = Mock()
        
        mock_workflow = Mock()
        mock_state_graph.return_value = mock_workflow
        
        # Act
        create_workflow(
            config=mock_config,
            logger=mock_logger_service,
            llm_service=mock_llm_service,
            tavily_service=mock_tavily_service,
            brave_search_service=mock_brave_search_service
        )
        
        # Assert - Verify agents were called with config objects
        entity_call_args = mock_entity_agent.call_args
        assert entity_call_args[1]['logger'] == mock_logger_service
        assert entity_call_args[1]['llm_service'] == mock_llm_service
        assert entity_call_args[1]['tavily_service'] == mock_tavily_service
        
        search_call_args = mock_search_agent.call_args
        assert search_call_args[1]['logger'] == mock_logger_service
        
        classification_call_args = mock_classification_agent.call_args
        assert classification_call_args[1]['logger'] == mock_logger_service
        assert classification_call_args[1]['llm_service'] == mock_llm_service


class TestWorkflowEdgeCases:
    """Test edge cases and error scenarios"""
    
    def test_disambiguation_routing_missing_confidence(self):
        """Test disambiguation routing when confidence_score is missing"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'resolved'
                # Missing confidence_score
            }
        }
        
        # Act
        result = should_continue_after_disambiguation(state)
        
        # Assert - Should default to 0.0 confidence and go to manual review
        assert result == "manual_review"

    def test_search_routing_missing_agent_results(self):
        """Test search routing when agent_results is missing"""
        # Arrange
        state = {
            'skip_to_final_report': False,
            'search_quality_metrics': {}
            # Missing agent_results
        }
        
        # Act
        result = should_continue_after_search(state)
        
        # Assert
        assert result == "continue"  # Should default to continue

    def test_context_handler_missing_disambiguation_result(self):
        """Test context handler when disambiguation_result is missing"""
        # Arrange
        state = {
            'logs': [],
            'review_reasons': [],
            'all_candidates': [],
            'entity_name': 'John Smith'
            # Missing disambiguation_result
        }
        
        # Act
        result = context_required_handler(state)
        
        # Assert
        assert result['status'] == 'awaiting_context'
        assert 'context_request' in result
        assert result['context_request']['message'] == 'Additional context required'

    def test_wrapper_field_reconstruction_errors(self, mock_logger_service):
        """Test wrapper handles field reconstruction errors gracefully"""
        # Arrange
        mock_agent = Mock()
        
        # Make the agent itself raise an exception
        mock_agent._run_implementation.side_effect = Exception("Agent execution failed")
        
        wrapper = create_entity_disambiguation_wrapper(mock_agent, mock_logger_service)
        
        input_state = {
            'entity_name': 'John Smith',
            'logs': [],
            'agent_errors': []
        }
        
        # Act
        result = wrapper(input_state)
        
        # Assert
        assert result['status'] == 'failed'
        assert 'Agent execution failed' in str(result['logs'][-1])

class TestWorkflowIntegration:
    """Integration-style tests for workflow components"""
    
    def test_full_disambiguation_flow_success(self):
        """Test complete disambiguation flow from input to search"""
        # Arrange
        state = {
            'disambiguation_result': {
                'status': 'resolved',
                'confidence_score': 0.9
            }
        }
        
        # Act - Follow the routing logic
        route1 = should_continue_after_disambiguation(state)
        
        # Assert
        assert route1 == "search_strategy"
        
        # Continue to search routing
        search_state = {
            'skip_to_final_report': False,
            'search_quality_metrics': {},
            'agent_results': {
                'search_agent': {
                    'status': 'completed'
                }
            }
        }
        
        route2 = should_continue_after_search(search_state)
        assert route2 == "continue"

    def test_full_context_flow(self):
        """Test complete context request and retry flow"""
        # Arrange - Start with context required
        state1 = {
            'disambiguation_result': {
                'status': 'needs_context',
                'review_reason': 'Multiple similar candidates'
            },
            'logs': [],
            'review_reasons': [],
            'all_candidates': [{'name': 'John Smith'}, {'name': 'John Smith Jr'}],
            'entity_name': 'John Smith'
        }
        
        # Act 1 - Route to context required
        route1 = should_continue_after_disambiguation(state1)
        assert route1 == "context_required"
        
        # Act 2 - Handle context required
        context_state = context_required_handler(state1)
        assert context_state['status'] == 'awaiting_context'
        assert 'context_request' in context_state
        
        # Act 3 - Check routing when no context provided yet
        route3 = should_retry_with_context(context_state)
        assert route3 == "still_waiting"
        
        # Act 4 - Add context and retry
        context_state['additional_context'] = {
            'date_of_birth': '1985-03-15',
            'occupation': 'Software Engineer'
        }
        
        route4 = should_retry_with_context(context_state)
        assert route4 == "retry_disambiguation"
        
        # Act 5 - Process retry with context
        final_state = retry_with_context_handler(context_state)
        assert final_state['status'] == 'in_progress'
        assert 'Date Of Birth: 1985-03-15' in final_state['user_input']
        assert final_state['disambiguation_retry_count'] == 0  # Reset for fresh try

    def test_error_escalation_flow(self):
        """Test error handling and escalation through routing"""
        # Arrange - Medium error, first attempt
        state1 = {
            'disambiguation_result': {
                'status': 'error'
            },
            'agent_errors': [{
                'severity': ErrorSeverity.MEDIUM.value,
                'message': 'Temporary failure'
            }],
            'disambiguation_retry_count': 0
        }
        
        # Act 1 - Should retry
        route1 = should_continue_after_disambiguation(state1)
        assert route1 == "retry_disambiguation"
        assert state1['disambiguation_retry_count'] == 1
        
        # Arrange - Same error, second attempt
        state2 = {
            'disambiguation_result': {
                'status': 'error'
            },
            'agent_errors': [{
                'severity': ErrorSeverity.MEDIUM.value,
                'message': 'Temporary failure'
            }],
            'disambiguation_retry_count': 1
        }
        
        # Act 2 - Should go to manual review after max retries
        route2 = should_continue_after_disambiguation(state2)
        assert route2 == "manual_review"

    def test_clean_entity_detection_flow(self):
        """Test clean entity detection and final reporting"""
        # Arrange
        search_state = {
            'skip_to_final_report': True,
            'search_quality_metrics': {
                'final_assessment': 'Entity appears clean based on search results',
                'overall_quality': 0.9,
                'skipped_classification_reason': 'No adverse indicators found'
            },
            'filtered_search_results': [],
            'agent_outputs': {}
        }
        
        # Act 1 - Route to clean entity
        route = should_continue_after_search(search_state)
        assert route == "clean_entity"
        
        # Act 2 - Handle clean entity
        final_state = clean_entity_handler(search_state)
        
        # Assert
        assert final_state['status'] == 'completed'
        assert 'final_assessment' in final_state['agent_outputs']
        
        assessment = final_state['agent_outputs']['final_assessment']
        assert assessment['final_risk_level'] == 'CLEAN'
        assert assessment['assessment_summary'] == 'Entity appears clean based on search results'


class TestStateTransitions:
    """Test state transitions and data flow between handlers"""
    
    def test_context_state_transitions(self):
        """Test state changes through context handling"""
        # Initial state
        initial_state = {
            'entity_name': 'John Smith',
            'user_input': 'CEO',
            'status': 'in_progress',
            'logs': [],
            'review_reasons': [],
            'human_review_required': False
        }
        
        # Transition to context required
        context_state = context_required_handler(initial_state.copy())
        
        assert context_state['status'] == 'awaiting_context'
        assert context_state['human_review_required'] is True
        assert len(context_state['logs']) == 1
        assert len(context_state['review_reasons']) == 1
        
        # Add context and retry
        context_state['additional_context'] = {'occupation': 'CEO of TechCorp'}
        retry_state = retry_with_context_handler(context_state)
        
        assert retry_state['status'] == 'in_progress'
        assert retry_state['human_review_required'] is False
        assert 'CEO of TechCorp' in retry_state['user_input']
        assert retry_state['disambiguation_retry_count'] == 0

    def test_failure_state_transitions(self):
        """Test state changes when processing fails"""
        initial_state = {
            'status': 'in_progress',
            'logs': []
        }
        
        # Transition to failed
        failed_state = failed_processing_handler(initial_state.copy())
        
        assert failed_state['status'] == 'failed'
        assert 'processing_end_time' in failed_state
        assert len(failed_state['logs']) == 1
        assert 'Processing failed' in failed_state['logs'][0]

    def test_review_state_transitions(self):
        """Test state changes when manual review required"""
        initial_state = {
            'logs': [],
            'review_reasons': [],
            'human_review_required': False
        }
        
        # Transition to manual review
        review_state = manual_review_handler(initial_state.copy())
        
        assert review_state['human_review_required'] is True
        assert review_state['status'] == 'needs_review'
        assert len(review_state['logs']) == 1
        assert len(review_state['review_reasons']) == 1


class TestWrapperRobustness:
    """Test wrapper functions handle various data types and edge cases"""
    
    def test_wrapper_handles_dict_result(self, mock_logger_service):
        """Test wrapper when agent returns dict instead of state object"""
        # Arrange
        mock_agent = Mock()
        #mock_logger_service = Mock()
        
        # Agent returns dict directly
        mock_agent._run_implementation.return_value = {
            'entity_name': 'John Smith',
            'status': 'completed'
        }
        
        wrapper = create_entity_disambiguation_wrapper(mock_agent, mock_logger_service)
        
        input_state = {
            'entity_name': 'John Smith',
            'workflow_id': 'test-123'
        }
        
        # Act
        result = wrapper(input_state)
        
        # Assert
        assert isinstance(result, dict)
        assert result['entity_name'] == 'John Smith'
        assert result['status'] == 'completed'

    def test_wrapper_datetime_handling(self, mock_logger_service):
        """Test wrapper handles datetime conversion properly"""
        # Arrange
        mock_agent = Mock()
        
        # Mock state with datetime strings in agent_results
        input_state = {
            'entity_name': 'John Smith',
            'user_input': 'test',
            'workflow_id': 'test-123',
            'agent_results': {
                'test_agent': {
                    'agent_name': 'test_agent',
                    'status': 'completed',
                    'start_time': '2023-01-01T12:00:00',
                    'end_time': '2023-01-01T12:05:00',
                    'retry_count': 0
                }
            },
            'agent_logs': [{
                'agent_name': 'test_agent',
                'message': 'Test log',
                'timestamp': '2023-01-01T12:00:00',
                'level': 'INFO',
                'context': {}
            }],
            'agent_errors': [{
                'agent_name': 'test_agent',
                'message': 'Test error message',
                'timestamp': '2023-01-01T12:00:00',
                'severity': 'MEDIUM'
            }]
        }
        
        # Mock the agent to return a dict
        mock_agent._run_implementation.return_value = Mock()
        mock_agent._run_implementation.return_value.to_dict.return_value = {
            'status': 'completed',
            'entity_name': 'John Smith'
        }
        
        wrapper = create_entity_disambiguation_wrapper(mock_agent, mock_logger_service)
        
        # Act - Should not raise exception when parsing datetime strings
        result = wrapper(input_state)
        
        # Assert - The wrapper successfully handled datetime string conversions
        assert isinstance(result, dict)
        assert result['status'] == 'completed'
        # If we got here without exception, datetime handling worked

    def test_wrapper_handles_malformed_data(self, mock_logger_service):
        """Test wrapper handles malformed input data gracefully"""
        # Arrange
        mock_agent = Mock()
        #mock_logger_service = Mock()
        
        # Input with malformed nested data
        input_state = {
            'entity_name': 'John Smith',
            'resolved_entity': 'invalid_format',  # Should be dict
            'all_candidates': ['invalid'],  # Should be list of dicts
            'agent_results': {
                'test_agent': 'invalid'  # Should be dict
            }
        }
        
        with patch('workflow.AdverseMediaState') as mock_state_class:
            mock_state_obj = Mock()
            mock_state_obj.to_dict.return_value = {'status': 'completed'}
            mock_state_class.return_value = mock_state_obj
            mock_agent._run_implementation.return_value = mock_state_obj
            
            wrapper = create_entity_disambiguation_wrapper(mock_agent, mock_logger_service)
            
            # Act - Should not raise exception despite malformed data
            result = wrapper(input_state)
            
            # Assert
            assert isinstance(result, dict)


class TestPerformanceConsiderations:
    """Test performance-related aspects of workflow functions"""
    
    def test_routing_functions_efficiency(self):
        """Test that routing functions are efficient with large state objects"""
        # Arrange - Large state with many fields
        large_state = {
            'disambiguation_result': {
                'status': 'resolved',
                'confidence_score': 0.8
            },
            'large_data': ['item'] * 1000,  # Large list
            'many_fields': {f'field_{i}': f'value_{i}' for i in range(100)}
        }
        
        # Act - Should be fast even with large state
        start_time = datetime.now()
        result = should_continue_after_disambiguation(large_state)
        duration = (datetime.now() - start_time).total_seconds()
        
        # Assert
        assert result == "search_strategy"
        assert duration < 0.1  # Should be very fast

    def test_handler_memory_efficiency(self):
        """Test that handlers don't create unnecessary copies"""
        # Arrange
        state = {
            'logs': [],
            'large_field': list(range(1000))
        }
        
        # Act
        result = clean_entity_handler(state)
        
        # Assert - Should modify state in place where possible
        assert 'large_field' in result
        assert len(result['large_field']) == 1000


# Fixtures for workflow tests
@pytest.fixture
def sample_disambiguation_state():
    """Fixture for disambiguation testing"""
    return {
        'entity_name': 'John Smith',
        'user_input': 'CEO of TechCorp',
        'disambiguation_result': {
            'status': 'resolved',
            'confidence_score': 0.8
        },
        'logs': [],
        'review_reasons': []
    }

@pytest.fixture
def sample_search_state():
    """Fixture for search testing"""
    return {
        'entity_name': 'John Smith',
        'skip_to_final_report': False,
        'search_quality_metrics': {},
        'agent_results': {
            'search_agent': {
                'status': 'completed'
            }
        },
        'filtered_search_results': []
    }

@pytest.fixture
def mock_agent():
    """Fixture for mock agent"""
    agent = Mock()
    agent._run_implementation.return_value = Mock()
    return agent

#@pytest.fixture
#def mock_logger_service():
    #"""Fixture for mock logger"""
    #logger = Mock()
    #logger.log_error = Mock()
    #return logger


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])