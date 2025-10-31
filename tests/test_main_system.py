# tests/test_main_system.py
"""
Integration tests for the main AdverseMediaSystem
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import json
from main import AdverseMediaSystem, create_system
from config.settings import BaseAgentConfig

class TestAdverseMediaSystem:
    
    @patch('main.initialize_services')
    @patch('main.create_workflow')
    def test_system_initialization(self, mock_create_workflow, mock_init_services, mock_config):
        """Test system initializes correctly with all services"""
        # Setup mocks
        mock_services = {
            'brave_search': Mock(),
            'embedding': Mock(), 
            'llm': Mock(),
            'ner': Mock(),
            'tavily': Mock(),
            'logger': Mock()
        }
        mock_init_services.return_value = mock_services
        mock_workflow = Mock()
        mock_create_workflow.return_value = mock_workflow
        mock_workflow.compile.return_value = Mock()
        
        # Test initialization
        system = AdverseMediaSystem(mock_config)
        
        # Assertions
        assert system.config == mock_config
        assert system.services == mock_services
        mock_init_services.assert_called_once()
        mock_create_workflow.assert_called_once()
        mock_workflow.compile.assert_called_once()

    @patch('main.initialize_services')
    @patch('main.create_workflow')
    def test_process_entity_clean_result(self, mock_create_workflow, mock_init_services, mock_config, sample_state_dict):
        """Test processing entity that returns CLEAN status"""
        # Setup mocks
        mock_init_services.return_value = {
            'logger': Mock(), 
            'brave_search': Mock(), 
            'llm': Mock(), 
            'embedding': Mock(),
            'tavily': Mock()
        }
        mock_workflow = Mock()
        mock_create_workflow.return_value = mock_workflow
        
        # Mock compiled workflow to return clean state
        clean_state = sample_state_dict.copy()
        clean_state['entity_name'] = "Clean Entity"  # ✅ FIX: Set the correct entity name
        clean_state['skip_to_final_report'] = True
        clean_state['status'] = 'completed'
        
        mock_compiled = Mock()
        mock_compiled.invoke.return_value = clean_state
        mock_workflow.compile.return_value = mock_compiled
        
        # Test
        system = AdverseMediaSystem(mock_config)
        result = system.process_entity("Clean Entity")
        
        # Assertions
        assert result['entity_name'] == "Clean Entity"
        assert result['status'] == "CLEAN"
        assert result['search_results_count'] == 0
        mock_compiled.invoke.assert_called_once()

    @patch('main.initialize_services')
    @patch('main.create_workflow')
    def test_process_entity_completed_with_adverse_media(self, mock_create_workflow, mock_init_services, mock_config, sample_state_dict):
        """Test processing entity with adverse media found"""
        # Setup mocks
        mock_init_services.return_value = {
            'logger': Mock(), 
            'brave_search': Mock(), 
            'llm': Mock(), 
            'embedding': Mock(),
            'tavily': Mock()
        }
        mock_workflow = Mock()
        mock_create_workflow.return_value = mock_workflow
        
        # Mock compiled workflow to return completed state with adverse articles
        completed_state = sample_state_dict.copy()
        completed_state['entity_name'] = "John Smith"  # ✅ This one is already correct
        completed_state['status'] = 'completed'
        completed_state['resolved_articles'] = [
            {
                'is_deemed_adverse': True,
                'classified_article': {
                    'article_title': 'John Smith Fraud Case',
                    'article_url': 'https://example.com/fraud',
                    'involvement_classification': 'perpetrator',
                    'fatf_category': 'Fraud & Financial Crime',
                    'confidence': 0.9
                }
            },
            {
                'is_deemed_adverse': False,
                'classified_article': {
                    'article_title': 'John Smith Profile', 
                    'article_url': 'https://linkedin.com/john-smith',
                    'involvement_classification': 'neutral',
                    'fatf_category': None,
                    'confidence': 0.1
                }
            }
        ]
        completed_state['filtered_search_results'] = [{} for _ in range(2)]
        
        mock_compiled = Mock()
        mock_compiled.invoke.return_value = completed_state
        mock_workflow.compile.return_value = mock_compiled
        
        # Test
        system = AdverseMediaSystem(mock_config)
        result = system.process_entity("John Smith")
        
        # Assertions
        assert result['entity_name'] == "John Smith"
        assert result['status'] == "COMPLETED"
        assert result['search_results_count'] == 2
        assert len(result['classifications']) == 2
        assert result['classifications'][0]['is_deemed_adverse'] == True
        assert result['classifications'][1]['is_deemed_adverse'] == False

    @patch('main.initialize_services')
    @patch('main.create_workflow')
    def test_process_entity_needs_context(self, mock_create_workflow, mock_init_services, mock_config, sample_state_dict):
        """Test processing entity that needs additional context"""
        # Setup mocks
        mock_init_services.return_value = {
            'logger': Mock(), 
            'brave_search': Mock(), 
            'llm': Mock(), 
            'embedding': Mock(),
            'tavily': Mock()
        }
        mock_workflow = Mock()
        mock_create_workflow.return_value = mock_workflow
        
        # Mock compiled workflow to return awaiting_context state
        context_state = sample_state_dict.copy()
        context_state['entity_name'] = "John Smith"  # ✅ This one is already correct
        context_state['status'] = 'awaiting_context'
        context_state['context_request'] = {
            'message': 'Multiple John Smith candidates found',
            'suggested_fields': ['date_of_birth', 'occupation', 'location'],
            'candidates_found': 3,
            'top_candidate_confidence': 0.65
        }
        
        mock_compiled = Mock()
        mock_compiled.invoke.return_value = context_state
        mock_workflow.compile.return_value = mock_compiled
        
        # Test
        system = AdverseMediaSystem(mock_config)
        result = system.process_entity_with_context_support("John Smith")
        
        # Assertions
        assert result['entity_name'] == "John Smith"
        assert result['status'] == "NEEDS_CONTEXT"
        assert 'context_request' in result
        assert result['context_request']['candidates_found'] == 3
        assert 'date_of_birth' in result['context_request']['suggested_fields']

    @patch('main.initialize_services')
    @patch('main.create_workflow')
    def test_process_entity_manual_review(self, mock_create_workflow, mock_init_services, mock_config, sample_state_dict):
        """Test processing entity that requires manual review"""
        # Setup mocks
        mock_init_services.return_value = {
            'logger': Mock(), 
            'brave_search': Mock(), 
            'llm': Mock(), 
            'embedding': Mock(),
            'tavily': Mock()
        }
        mock_workflow = Mock()
        mock_create_workflow.return_value = mock_workflow
        
        # Mock compiled workflow to return manual review state
        review_state = sample_state_dict.copy()
        review_state['entity_name'] = "Ambiguous Entity"  # ✅ FIX: Set the correct entity name
        review_state['human_review_required'] = True
        review_state['review_reasons'] = ['Classification conflict detected', 'Low confidence scores']
        review_state['status'] = 'completed'
        
        mock_compiled = Mock()
        mock_compiled.invoke.return_value = review_state
        mock_workflow.compile.return_value = mock_compiled
        
        # Test
        system = AdverseMediaSystem(mock_config)
        result = system.process_entity("Ambiguous Entity")
        
        # Assertions
        assert result['entity_name'] == "Ambiguous Entity"
        assert result['status'] == "MANUAL_REVIEW"

    @patch('main.initialize_services')
    @patch('main.create_workflow')
    def test_process_multiple_entities(self, mock_create_workflow, mock_init_services, mock_config, sample_state_dict):
        """Test processing multiple entities"""
        # Setup mocks
        mock_init_services.return_value = {
            'logger': Mock(), 
            'brave_search': Mock(), 
            'llm': Mock(), 
            'embedding': Mock(),
            'tavily': Mock()
        }
        mock_workflow = Mock()
        mock_create_workflow.return_value = mock_workflow
        
        # Mock workflow returns different states for different entities
        def mock_invoke(state):
            result_state = sample_state_dict.copy()
            # ✅ FIX: Preserve the entity_name from the input state
            result_state['entity_name'] = state['entity_name']
            
            if state['entity_name'] == 'Clean Entity':
                result_state['skip_to_final_report'] = True
            elif state['entity_name'] == 'Adverse Entity':
                result_state['resolved_articles'] = [{'is_deemed_adverse': True, 'classified_article': {}}]
            
            return result_state
        
        mock_compiled = Mock()
        mock_compiled.invoke.side_effect = mock_invoke
        mock_workflow.compile.return_value = mock_compiled
        
        # Test
        system = AdverseMediaSystem(mock_config)
        entities = ["Clean Entity", "Adverse Entity"]
        results = system.process_multiple_entities(entities)
        
        # Assertions
        assert len(results) == 2
        assert results[0]['entity_name'] == "Clean Entity"
        assert results[0]['status'] == "CLEAN"
        assert results[1]['entity_name'] == "Adverse Entity"
        assert results[1]['status'] == "COMPLETED"

    def test_create_system_function(self):
        """Test the create_system factory function"""
        with patch('main.AdverseMediaSystem') as mock_system:
            mock_instance = Mock()
            mock_system.return_value = mock_instance
            
            result = create_system()
            
            assert result == mock_instance
            mock_system.assert_called_once()