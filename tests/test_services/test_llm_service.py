"""
Comprehensive tests for LLM Service
Tests cover all classes, methods, error cases, and integrations
"""
import pytest
import os
from unittest.mock import MagicMock, patch, Mock
import dspy
from services.llm_service import (
    LLMService, 
    EnvironmentLLMConfig, 
    ConfigBasedLLMConfig,
    create_llm_service_from_config,
    create_llm_service_from_env,
    get_classification_model
)

class TestEnvironmentLLMConfig:
    """Test the environment-based configuration provider"""
    
    def test_get_api_key_success(self):
        """Test getting API keys from environment variables"""
        with patch.dict(os.environ, {
            'GROQ_API_KEY': 'test-groq-key',
            'TOGETHER_API_KEY': 'test-together-key',
            'OPENAI_API_KEY': 'test-openai-key'
        }):
            config = EnvironmentLLMConfig()
            
            assert config.get_api_key('groq') == 'test-groq-key'
            assert config.get_api_key('together') == 'test-together-key'
            assert config.get_api_key('openai') == 'test-openai-key'
    
    def test_get_api_key_missing(self):
        """Test handling of missing API keys"""
        with patch.dict(os.environ, {}, clear=True):
            config = EnvironmentLLMConfig()
            
            assert config.get_api_key('groq') is None
            assert config.get_api_key('nonexistent') is None
    
    def test_get_api_key_case_insensitive(self):
        """Test that provider names are case insensitive"""
        with patch.dict(os.environ, {'GROQ_API_KEY': 'test-key'}):
            config = EnvironmentLLMConfig()
            
            assert config.get_api_key('GROQ') == 'test-key'
            assert config.get_api_key('Groq') == 'test-key'
    
    def test_get_model_name_from_env(self):
        """Test getting model names from environment variables"""
        with patch.dict(os.environ, {
            'PRIMARY_LLM_MODEL': 'groq/custom-primary',
            'SECONDARY_LLM_MODEL': 'together/custom-secondary'
        }):
            config = EnvironmentLLMConfig()
            
            assert config.get_model_name('primary') == 'groq/custom-primary'
            assert config.get_model_name('secondary') == 'together/custom-secondary'
    
    def test_get_model_name_defaults(self):
        """Test fallback to default model names"""
        with patch.dict(os.environ, {}, clear=True):
            config = EnvironmentLLMConfig()
            
            assert config.get_model_name('primary') == 'groq/llama-3.3-70b-versatile'
            assert config.get_model_name('secondary') == 'together/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo'
            assert config.get_model_name('arbitration') == 'groq/deepseek-r1-distill-llama-70b'
    
    def test_get_model_name_unknown_role(self):
        """Test handling of unknown role names"""
        config = EnvironmentLLMConfig()
        result = config.get_model_name('unknown_role')
        assert result == 'groq/llama-3.3-70b-versatile'  # Should fall back to primary default

class TestConfigBasedLLMConfig:
    """Test the config-based configuration provider"""
    
    def test_get_api_key_success(self):
        """Test getting API keys from config object"""
        mock_config = MagicMock()
        mock_config.groq_api_key = 'test-groq-key'
        mock_config.together_api_key = 'test-together-key'
        mock_config.openai_api_key = 'test-openai-key'
        
        config = ConfigBasedLLMConfig(mock_config)
        
        assert config.get_api_key('groq') == 'test-groq-key'
        assert config.get_api_key('together') == 'test-together-key'
        assert config.get_api_key('openai') == 'test-openai-key'
    
    def test_get_api_key_missing_attribute(self):
        """Test handling of missing config attributes"""
        mock_config = MagicMock()
        mock_config.groq_api_key = 'test-groq-key'
        # together_api_key is missing
        del mock_config.together_api_key
        
        config = ConfigBasedLLMConfig(mock_config)
        
        assert config.get_api_key('groq') == 'test-groq-key'
        assert config.get_api_key('together') is None
    
    def test_get_model_name_success(self):
        """Test getting model names from config"""
        mock_config = MagicMock()
        mock_config.primary_llm_model = 'groq/test-primary'
        mock_config.secondary_llm_model = 'together/test-secondary'
        mock_config.arbitration_llm_model = 'groq/test-arbitration'
        
        config = ConfigBasedLLMConfig(mock_config)
        
        assert config.get_model_name('primary') == 'groq/test-primary'
        assert config.get_model_name('secondary') == 'together/test-secondary'
        assert config.get_model_name('arbitration') == 'groq/test-arbitration'
    
    def test_get_model_name_fallback_to_primary(self):
        """Test fallback to primary model for unknown roles"""
        mock_config = MagicMock()
        mock_config.primary_llm_model = 'groq/test-primary'
        mock_config.secondary_llm_model = None
        
        config = ConfigBasedLLMConfig(mock_config)
        
        assert config.get_model_name('secondary') == 'groq/test-primary'
        assert config.get_model_name('unknown') == 'groq/test-primary'

class TestLLMService:
    """Test the main LLM service class"""
    
    def test_initialization(self, mock_config_based_config):
        """Test service initialization"""
        service = LLMService(mock_config_based_config)
        
        assert service.config_provider == mock_config_based_config
        assert service.models == {}
        assert service.default_name is None
    
    @patch('services.llm_service.dspy.LM')
    def test_register_model_success(self, mock_dspy_lm, mock_config_based_config):
        """Test successful model registration"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        
        service = LLMService(mock_config_based_config)
        service.register_model('test_model', 'groq/test-model', 'test-api-key')
        
        assert 'test_model' in service.models
        assert service.models['test_model'] == mock_lm_instance
        assert service.default_name == 'test_model'
        mock_dspy_lm.assert_called_once_with(model='groq/test-model', api_key='test-api-key')
    
    @patch('services.llm_service.dspy.LM')
    def test_register_model_together_ai(self, mock_dspy_lm, mock_config_based_config):
        """Test TogetherAI model registration with special handling"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        
        service = LLMService(mock_config_based_config)
        service.register_model('together_model', 'together/test-model', 'test-api-key')
        
        mock_dspy_lm.assert_called_once_with(
            model='together_ai/test-model',
            api_key='test-api-key',
            api_base="https://api.together.xyz/v1"
        )
    
    def test_register_model_no_api_key(self, mock_config_based_config):
        """Test model registration without API key fails appropriately"""
        mock_config_based_config.get_api_key.return_value = None
        
        service = LLMService(mock_config_based_config)
        
        with pytest.raises(ValueError, match="No API key found for provider"):
            service.register_model('test_model', 'groq/test-model')
    
    def test_extract_provider(self, mock_config_based_config):
        """Test provider extraction from model names"""
        service = LLMService(mock_config_based_config)
        
        assert service._extract_provider('groq/test-model') == 'groq'
        assert service._extract_provider('together/test-model') == 'together'
        assert service._extract_provider('openai/test-model') == 'openai'
        assert service._extract_provider('test-model') == 'groq'  # Default fallback
    
    @patch('services.llm_service.dspy.LM')
    def test_register_role(self, mock_dspy_lm, mock_config_based_config):
        """Test registering models by role"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        mock_config_based_config.get_model_name.return_value = 'groq/test-model'
        mock_config_based_config.get_api_key.return_value = 'test-api-key'
        
        service = LLMService(mock_config_based_config)
        service.register_role('primary')
        
        assert 'primary' in service.models
        mock_config_based_config.get_model_name.assert_called_once_with('primary')
    
    @patch('services.llm_service.dspy.LM')
    def test_setup_standard_models_success(self, mock_dspy_lm, mock_config_based_config):
        """Test successful setup of all standard models"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        mock_config_based_config.get_api_key.return_value = 'test-api-key'
        
        service = LLMService(mock_config_based_config)
        
        with patch('builtins.print'):  # Suppress print statements
            registered = service.setup_standard_models()
        
        assert registered == ['primary', 'secondary', 'arbitration']
        assert len(service.models) == 3
        assert service.default_name == 'primary'
    
    @patch('services.llm_service.dspy.LM')
    def test_setup_standard_models_partial_failure(self, mock_dspy_lm, mock_config_based_config):
        """Test setup when only some models can be registered"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        
        # Only primary model has API key
        def mock_get_api_key(provider):
            return 'test-api-key' if provider == 'groq' else None
        
        mock_config_based_config.get_api_key.side_effect = mock_get_api_key
        mock_config_based_config.get_model_name.side_effect = lambda role: f'groq/test-{role}'
        
        service = LLMService(mock_config_based_config)
        
        with patch('builtins.print'):  # Suppress print statements
            registered = service.setup_standard_models()
        
        assert 'primary' in registered
        assert len(service.models) >= 1
        assert service.default_name == 'primary'
    
    def test_setup_standard_models_complete_failure(self, mock_config_based_config):
        """Test setup when no models can be registered"""
        mock_config_based_config.get_api_key.return_value = None
        
        service = LLMService(mock_config_based_config)
        
        with pytest.raises(RuntimeError, match="No LLM models could be registered"):
            with patch('builtins.print'):  # Suppress print statements
                service.setup_standard_models()
    
    def test_get_model_success(self, mock_config_based_config):
        """Test getting a registered model"""
        service = LLMService(mock_config_based_config)
        mock_model = MagicMock()
        service.models['test_model'] = mock_model
        
        result = service.get_model('test_model')
        assert result == mock_model
    
    def test_get_model_default(self, mock_config_based_config):
        """Test getting the default model"""
        service = LLMService(mock_config_based_config)
        mock_model = MagicMock()
        service.models['primary'] = mock_model
        service.default_name = 'primary'
        
        result = service.get_model('default')
        assert result == mock_model
    
    def test_get_model_not_found(self, mock_config_based_config):
        """Test error when model not found"""
        service = LLMService(mock_config_based_config)
        service.models['existing_model'] = MagicMock()
        
        with pytest.raises(ValueError, match="Model 'nonexistent' not found"):
            service.get_model('nonexistent')
    
    def test_get_model_no_default(self, mock_config_based_config):
        """Test error when no default model set"""
        service = LLMService(mock_config_based_config)
        
        with pytest.raises(ValueError, match="No default model set"):
            service.get_model('default')
    
    @patch('services.llm_service.dspy.configure')
    def test_set_global_default(self, mock_configure, mock_config_based_config):
        """Test setting global default model"""
        service = LLMService(mock_config_based_config)
        mock_model = MagicMock()
        service.models['test_model'] = mock_model
        
        service.set_global_default('test_model')
        
        assert service.default_name == 'test_model'
        mock_configure.assert_called_once_with(lm=mock_model)
    
    @patch('services.llm_service.dspy.context')
    def test_use_model_context_manager(self, mock_context, mock_config_based_config):
        """Test the use_model context manager"""
        service = LLMService(mock_config_based_config)
        mock_model = MagicMock()
        service.models['test_model'] = mock_model
        
        with service.use_model('test_model'):
            pass
        
        mock_context.assert_called_once_with(lm=mock_model)
    
    def test_list_models(self, mock_config_based_config):
        """Test listing all registered models"""
        service = LLMService(mock_config_based_config)
        mock_model1 = MagicMock()
        mock_model2 = MagicMock()
        mock_model1.__str__.return_value = "Model1"
        mock_model2.__str__.return_value = "Model2"
        
        service.models['model1'] = mock_model1
        service.models['model2'] = mock_model2
        
        result = service.list_models()
        assert result == {'model1': 'Model1', 'model2': 'Model2'}
    
    def test_has_model(self, mock_config_based_config):
        """Test checking if model exists"""
        service = LLMService(mock_config_based_config)
        service.models['existing_model'] = MagicMock()
        
        assert service.has_model('existing_model') is True
        assert service.has_model('nonexistent_model') is False
    
    def test_get_fallback_model(self, mock_config_based_config):
        """Test fallback model logic"""
        service = LLMService(mock_config_based_config)
        service.models['secondary'] = MagicMock()
        service.default_name = 'secondary'
        
        # Preferred model doesn't exist, fallback exists
        result = service.get_fallback_model('primary', 'secondary')
        assert result == 'secondary'
        
        # Neither preferred nor fallback exist
        result = service.get_fallback_model('primary', 'nonexistent')
        assert result == 'default'
        
        # Preferred model exists
        service.models['primary'] = MagicMock()
        result = service.get_fallback_model('primary', 'secondary')
        assert result == 'primary'
    
    @patch('services.llm_service.dspy.Predict')
    def test_test_models_success(self, mock_predict, mock_config_based_config):
        """Test successful model testing"""
        mock_predictor = MagicMock()
        mock_predict.return_value = mock_predictor
        mock_predictor.return_value = "4"
        
        service = LLMService(mock_config_based_config)
        mock_model = MagicMock()
        service.models['test_model'] = mock_model
        
        with patch('builtins.print'), patch('services.llm_service.dspy.context'):
            results = service.test_models()
        
        assert results == {'test_model': True}
    
    @patch('services.llm_service.dspy.Predict')
    def test_test_models_failure(self, mock_predict, mock_config_based_config):
        """Test model testing with failure"""
        mock_predict.side_effect = Exception("Test error")
        
        service = LLMService(mock_config_based_config)
        mock_model = MagicMock()
        service.models['test_model'] = mock_model
        
        with patch('builtins.print'), patch('services.llm_service.dspy.context'):
            results = service.test_models()
        
        assert results == {'test_model': False}

class TestFactoryFunctions:
    """Test the factory functions"""
    
    @patch('services.llm_service.LLMService')
    @patch('services.llm_service.ConfigBasedLLMConfig')
    def test_create_llm_service_from_config(self, mock_config_class, mock_service_class):
        """Test creating LLM service from config"""
        mock_config = MagicMock()
        mock_config_instance = MagicMock()
        mock_service_instance = MagicMock()
        
        mock_config_class.return_value = mock_config_instance
        mock_service_class.return_value = mock_service_instance
        
        result = create_llm_service_from_config(mock_config)
        
        mock_config_class.assert_called_once_with(mock_config)
        mock_service_class.assert_called_once_with(mock_config_instance)
        mock_service_instance.setup_standard_models.assert_called_once()
        assert result == mock_service_instance
    
    @patch('services.llm_service.LLMService')
    @patch('services.llm_service.EnvironmentLLMConfig')
    def test_create_llm_service_from_env(self, mock_config_class, mock_service_class):
        """Test creating LLM service from environment"""
        mock_config_instance = MagicMock()
        mock_service_instance = MagicMock()
        
        mock_config_class.return_value = mock_config_instance
        mock_service_class.return_value = mock_service_instance
        
        result = create_llm_service_from_env()
        
        mock_config_class.assert_called_once()
        mock_service_class.assert_called_once_with(mock_config_instance)
        mock_service_instance.setup_standard_models.assert_called_once()
        assert result == mock_service_instance

class TestUtilityFunctions:
    """Test utility functions"""
    
    def test_get_classification_model_primary_available(self):
        """Test getting classification model when primary is available"""
        mock_service = MagicMock()
        mock_service.has_model.side_effect = lambda model: model == 'primary'
        
        result = get_classification_model(mock_service)
        assert result == 'primary'
    
    def test_get_classification_model_secondary_fallback(self):
        """Test getting classification model with secondary fallback"""
        mock_service = MagicMock()
        mock_service.has_model.side_effect = lambda model: model == 'secondary'
        
        result = get_classification_model(mock_service)
        assert result == 'secondary'
    
    def test_get_classification_model_default_fallback(self):
        """Test getting classification model with default fallback"""
        mock_service = MagicMock()
        mock_service.has_model.return_value = False
        
        result = get_classification_model(mock_service)
        assert result == 'default'

class TestIntegrationScenarios:
    """Test realistic integration scenarios"""
    
    @patch('services.llm_service.dspy.LM')
    def test_complete_workflow_success(self, mock_dspy_lm, mock_environment_config):
        """Test complete workflow from initialization to usage"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        
        # Create service and setup models
        service = LLMService(mock_environment_config)
        
        with patch('builtins.print'):
            registered_models = service.setup_standard_models()
        
        # Test that models were registered
        assert len(registered_models) > 0
        assert len(service.models) > 0
        
        # Test getting a model for classification
        classification_model = get_classification_model(service)
        model_instance = service.get_model(classification_model)
        
        assert model_instance is not None
    
    @patch('services.llm_service.dspy.LM')
    @patch('services.llm_service.dspy.context')
    def test_context_manager_usage(self, mock_context, mock_dspy_lm, mock_environment_config):
        """Test using the context manager for model switching"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        mock_context_instance = MagicMock()
        mock_context.return_value = mock_context_instance
        
        service = LLMService(mock_environment_config)
        
        with patch('builtins.print'):
            service.setup_standard_models()
        
        # Test context manager usage
        with service.use_model('primary') as context:
            # This would be where you'd use the model
            pass
        
        mock_context.assert_called_with(lm=mock_lm_instance)
    
    def test_error_handling_chain(self, mock_config_based_config):
        """Test error handling in realistic scenarios"""
        service = LLMService(mock_config_based_config)
        
        # Test getting non-existent model
        with pytest.raises(ValueError):
            service.get_model('nonexistent')
        
        # Test setting global default for non-existent model
        with pytest.raises(ValueError):
            service.set_global_default('nonexistent')
        
        # Test using non-existent model in context manager
        with pytest.raises(ValueError):
            with service.use_model('nonexistent'):
                pass
    
    @patch('services.llm_service.dspy.LM')
    def test_model_registration_edge_cases(self, mock_dspy_lm, mock_config_based_config):
        """Test edge cases in model registration"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        mock_config_based_config.get_api_key.return_value = 'test-key'
        
        service = LLMService(mock_config_based_config)
        
        # Test registering model with additional kwargs
        service.register_model('test_model', 'groq/test', kwargs={'temperature': 0.7})
        
        # Test registering multiple models and default behavior
        service.register_model('model1', 'groq/model1')
        first_default = service.default_name
        
        service.register_model('model2', 'groq/model2')
        # Default should still be the first registered model
        assert service.default_name == first_default
    
    @patch('services.llm_service.dspy.LM')
    def test_together_ai_special_handling(self, mock_dspy_lm, mock_config_based_config):
        """Test special handling for TogetherAI models"""
        mock_lm_instance = MagicMock()
        mock_dspy_lm.return_value = mock_lm_instance
        mock_config_based_config.get_api_key.return_value = 'test-together-key'
        
        service = LLMService(mock_config_based_config)
        
        # Test TogetherAI model registration
        service.register_model('together_model', 'together/meta-llama/test-model')
        
        # Verify the model name transformation and api_base addition
        mock_dspy_lm.assert_called_with(
            model='together_ai/meta-llama/test-model',
            api_key='test-together-key',
            api_base="https://api.together.xyz/v1"
        )

class TestErrorScenarios:
    """Test comprehensive error scenarios"""
    
    def test_missing_environment_variables(self):
        """Test behavior when environment variables are missing"""
        with patch.dict(os.environ, {}, clear=True):
            config = EnvironmentLLMConfig()
            service = LLMService(config)
            
            # Should raise error when trying to setup models without API keys
            with pytest.raises(RuntimeError):
                with patch('builtins.print'):
                    service.setup_standard_models()
    
    def test_partial_model_failure_recovery(self, mock_config_based_config):
        """Test recovery when some models fail to register"""
        # Mock partial failure scenario
        call_count = [0]
        
        def mock_get_api_key(provider):
            call_count[0] += 1
            # Fail on second and third calls (secondary, arbitration)
            return 'test-key' if call_count[0] == 1 else None
        
        mock_config_based_config.get_api_key.side_effect = mock_get_api_key
        mock_config_based_config.get_model_name.side_effect = lambda role: f'groq/{role}'
        
        service = LLMService(mock_config_based_config)
        
        with patch('services.llm_service.dspy.LM'), patch('builtins.print'):
            registered = service.setup_standard_models()
        
        # Should have registered at least the primary model
        assert 'primary' in registered
        assert service.default_name == 'primary'
    
    @patch('services.llm_service.dspy.LM')
    def test_dspy_lm_creation_failure(self, mock_dspy_lm, mock_config_based_config):
        """Test handling of dspy.LM creation failures"""
        mock_dspy_lm.side_effect = Exception("Failed to create LM")
        mock_config_based_config.get_api_key.return_value = 'test-key'
        
        service = LLMService(mock_config_based_config)
        
        with pytest.raises(Exception):
            service.register_model('test_model', 'groq/test')

# Performance and Edge Case Tests
class TestPerformanceAndEdgeCases:
    """Test performance considerations and edge cases"""
    
    def test_large_number_of_models(self, mock_config_based_config):
        """Test registering many models"""
        service = LLMService(mock_config_based_config)
        
        with patch('services.llm_service.dspy.LM'):
            # Register many models
            for i in range(100):
                service.register_model(f'model_{i}', f'groq/model_{i}', 'test-key')
        
        assert len(service.models) == 100
        assert len(service.list_models()) == 100
    
    def test_model_name_edge_cases(self, mock_config_based_config):
        """Test various model name formats"""
        service = LLMService(mock_config_based_config)
        
        test_cases = [
            'groq/simple-model',
            'together/complex/model/with/slashes',
            'openai/gpt-4',
            'just-a-model-name',
            'provider/model-with-numbers-123',
        ]
        
        for model_name in test_cases:
            provider = service._extract_provider(model_name)
            assert isinstance(provider, str)
            assert len(provider) > 0
    
    def test_config_provider_edge_cases(self):
        """Test edge cases in config providers"""
        # Test with None config
        with pytest.raises(AttributeError):
            ConfigBasedLLMConfig(None)
        
        # Test with config missing all attributes
        empty_config = MagicMock()
        for attr in ['groq_api_key', 'together_api_key', 'openai_api_key']:
            delattr(empty_config, attr)
        
        config = ConfigBasedLLMConfig(empty_config)
        assert config.get_api_key('groq') is None

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])