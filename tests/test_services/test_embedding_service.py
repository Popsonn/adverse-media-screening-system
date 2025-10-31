"""
Comprehensive tests for EmbeddingService
Tests cover all methods, error handling, edge cases, and performance considerations
"""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, Mock
from services.embedding_service import (
    EmbeddingService,
    get_sentence_model,
    deduplicate_articles_by_similarity
)

class TestEmbeddingService:
    """Test the main EmbeddingService class"""
    
    @patch('services.embedding_service.SentenceTransformer')
    def test_initialization_default_model(self, mock_sentence_transformer):
        """Test service initialization with default model"""
        mock_model = MagicMock()
        mock_sentence_transformer.return_value = mock_model
        
        service = EmbeddingService()
        
        mock_sentence_transformer.assert_called_once_with("all-MiniLM-L6-v2")
        assert service.model_name == "all-MiniLM-L6-v2"
        assert service.model == mock_model
    
    @patch('services.embedding_service.SentenceTransformer')
    def test_initialization_custom_model(self, mock_sentence_transformer):
        """Test service initialization with custom model"""
        mock_model = MagicMock()
        mock_sentence_transformer.return_value = mock_model
        
        service = EmbeddingService("custom-model-v1")
        
        mock_sentence_transformer.assert_called_once_with("custom-model-v1")
        assert service.model_name == "custom-model-v1"
        assert service.model == mock_model
    
    def test_get_model(self):
        """Test getting the sentence transformer model"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            result = service.get_model()
            
            assert result == mock_model
    
    def test_encode_success(self):
        """Test successful text encoding"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_embeddings = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
            mock_model.encode.return_value = mock_embeddings
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            texts = ["Hello world", "Test text"]
            result = service.encode(texts)
            
            mock_model.encode.assert_called_once_with(texts, convert_to_numpy=False)
            np.testing.assert_array_equal(result, mock_embeddings)
    
    def test_encode_with_numpy_conversion(self):
        """Test encoding with numpy conversion"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_embeddings = np.array([[0.1, 0.2, 0.3]])
            mock_model.encode.return_value = mock_embeddings
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            texts = ["Test text"]
            result = service.encode(texts, convert_to_numpy=True)
            
            mock_model.encode.assert_called_once_with(texts, convert_to_numpy=True)
            np.testing.assert_array_equal(result, mock_embeddings)
    
    def test_similarity_success(self):
        """Test successful similarity calculation"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            # Mock embeddings for two texts
            mock_embeddings = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
            mock_model.encode.return_value = mock_embeddings
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                mock_cosine.return_value = np.array([[0.85]])
                
                result = service.similarity("text1", "text2")
                
                mock_model.encode.assert_called_once_with(["text1", "text2"])
                assert result == 0.85
    
    def test_similarity_error_handling(self):
        """Test similarity calculation error handling"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = Exception("Model error")
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            result = service.similarity("text1", "text2")
            
            assert result == 0.0
    
    def test_max_similarity_with_list_success(self):
        """Test successful max similarity calculation with list"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            # Mock base embedding
            mock_model.encode.side_effect = [
                np.array([[0.1, 0.2, 0.3]]),  # Base text embedding
                np.array([[0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])  # Item embeddings
            ]
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                mock_cosine.return_value = np.array([[0.75, 0.92]])
                
                result = service.max_similarity_with_list("base text", ["item1", "item2"])
                
                assert result == 0.92  # Max of [0.75, 0.92]
    
    def test_max_similarity_with_list_empty_items(self):
        """Test max similarity with empty items list"""
        with patch('services.embedding_service.SentenceTransformer'):
            service = EmbeddingService()
            result = service.max_similarity_with_list("base text", [])
            
            assert result == 0.0
    
    def test_max_similarity_with_list_text_limit(self):
        """Test max similarity with text truncation"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = [
                np.array([[0.1, 0.2, 0.3]]),  # Truncated base text
                np.array([[0.4, 0.5, 0.6]])   # Item embedding
            ]
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                mock_cosine.return_value = np.array([[0.8]])
                
                long_text = "A" * 500  # Text longer than limit
                result = service.max_similarity_with_list(long_text, ["item1"], text_limit=300)
                
                # Verify the model was called with truncated text
                truncated_call = mock_model.encode.call_args_list[0]
                assert len(truncated_call[0][0][0]) == 300  # Truncated to 300 chars
                assert result == 0.8
    
    def test_max_similarity_with_list_error_handling(self):
        """Test max similarity error handling"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = Exception("Model error")
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            result = service.max_similarity_with_list("base text", ["item1"])
            
            assert result == 0.0
    
    def test_deduplicate_by_similarity_success(self):
        """Test successful deduplication by similarity"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_embeddings = np.array([
                [0.1, 0.2, 0.3],  # Text 0
                [0.9, 0.8, 0.7],  # Text 1 (similar to 2)
                [0.85, 0.75, 0.65], # Text 2 (similar to 1)
                [0.4, 0.5, 0.6]   # Text 3 (unique)
            ])
            mock_model.encode.return_value = mock_embeddings
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                # Mock similarity matrix - 1 and 2 are similar (0.95 > 0.8 threshold)
                mock_cosine.return_value = np.array([
                    [1.0, 0.1, 0.15, 0.2],    # Text 0 similarities
                    [0.1, 1.0, 0.95, 0.3],    # Text 1 similarities (similar to text 2)
                    [0.15, 0.95, 1.0, 0.25],  # Text 2 similarities
                    [0.2, 0.3, 0.25, 1.0]     # Text 3 similarities
                ])
                
                texts = ["text0", "text1", "text2", "text3"]
                result = service.deduplicate_by_similarity(texts, threshold=0.8)
                
                # Should return indices 0, 1, 3 (text2 is filtered out as duplicate of text1)
                expected_indices = [0, 1, 3]
                assert result == expected_indices
    
    def test_deduplicate_by_similarity_no_duplicates(self):
        """Test deduplication when no duplicates exist"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_embeddings = np.array([
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
                [0.7, 0.8, 0.9]
            ])
            mock_model.encode.return_value = mock_embeddings
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                # Low similarity matrix - no duplicates
                mock_cosine.return_value = np.array([
                    [1.0, 0.1, 0.2],
                    [0.1, 1.0, 0.15],
                    [0.2, 0.15, 1.0]
                ])
                
                texts = ["text1", "text2", "text3"]
                result = service.deduplicate_by_similarity(texts, threshold=0.8)
                
                assert result == [0, 1, 2]  # All texts retained
    
    def test_deduplicate_by_similarity_error_handling(self):
        """Test deduplication error handling"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = Exception("Model error")
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            texts = ["text1", "text2", "text3"]
            result = service.deduplicate_by_similarity(texts, threshold=0.8)
            
            # Should return all indices when error occurs
            assert result == [0, 1, 2]
    
    def test_batch_similarity_success(self):
        """Test successful batch similarity calculation"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = [
                np.array([[0.1, 0.2], [0.3, 0.4]]),  # texts1 embeddings
                np.array([[0.5, 0.6], [0.7, 0.8], [0.9, 1.0]])  # texts2 embeddings
            ]
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                mock_similarity_matrix = np.array([
                    [0.8, 0.7, 0.6],  # text1[0] vs all text2
                    [0.9, 0.5, 0.4]   # text1[1] vs all text2
                ])
                mock_cosine.return_value = mock_similarity_matrix
                
                texts1 = ["text1_1", "text1_2"]
                texts2 = ["text2_1", "text2_2", "text2_3"]
                result = service.batch_similarity(texts1, texts2)
                
                expected = [[0.8, 0.7, 0.6], [0.9, 0.5, 0.4]]
                assert result == expected
    
    def test_batch_similarity_error_handling(self):
        """Test batch similarity error handling"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = Exception("Model error")
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            texts1 = ["text1", "text2"]
            texts2 = ["text3", "text4", "text5"]
            result = service.batch_similarity(texts1, texts2)
            
            # Should return zero matrix when error occurs
            expected = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
            assert result == expected


class TestRobustMaxSimilarity:
    """Test the robust max similarity method"""
    
    def test_max_similarity_with_list_robust_success(self):
        """Test robust max similarity success case"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = [
                np.array([[0.1, 0.2, 0.3]]),
                np.array([[0.4, 0.5, 0.6]])
            ]
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                mock_cosine.return_value = np.array([[0.85]])
                
                similarity, succeeded = service.max_similarity_with_list_robust("base text", ["item1"])
                
                assert similarity == 0.85
                assert succeeded is True
    
    def test_max_similarity_with_list_robust_empty_items(self):
        """Test robust max similarity with empty items"""
        with patch('services.embedding_service.SentenceTransformer'):
            service = EmbeddingService()
            
            similarity, succeeded = service.max_similarity_with_list_robust("base text", [])
            
            assert similarity == 0.0
            assert succeeded is True  # This is a valid result, not an error
    
    def test_max_similarity_with_list_robust_empty_base_text(self):
        """Test robust max similarity with empty base text"""
        with patch('services.embedding_service.SentenceTransformer'):
            service = EmbeddingService()
            
            similarity, succeeded = service.max_similarity_with_list_robust("", ["item1"])
            
            assert similarity == 0.0
            assert succeeded is True  # Valid result for empty text
    
    def test_max_similarity_with_list_robust_error_handling(self):
        """Test robust max similarity error handling"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = Exception("Model error")
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            similarity, succeeded = service.max_similarity_with_list_robust("base text", ["item1"])
            
            assert similarity == 0.0
            assert succeeded is False  # Explicitly indicates failure
    
    def test_max_similarity_with_list_robust_smart_truncation(self):
        """Test robust max similarity with smart truncation"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = [
                np.array([[0.1, 0.2, 0.3]]),
                np.array([[0.4, 0.5, 0.6]])
            ]
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                mock_cosine.return_value = np.array([[0.75]])
                
                # Text with period for smart truncation
                long_text = "A" * 250 + ". This should be truncated." + "B" * 100
                similarity, succeeded = service.max_similarity_with_list_robust(
                    long_text, ["item1"], text_limit=300
                )
                
                # Should truncate at the period
                called_text = mock_model.encode.call_args_list[0][0][0][0]
                assert called_text.endswith(".")
                assert len(called_text) <= 300
                assert similarity == 0.75
                assert succeeded is True
    
    def test_max_similarity_with_list_robust_similarity_clamping(self):
        """Test that similarity scores are clamped to valid range"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = [
                np.array([[0.1, 0.2, 0.3]]),
                np.array([[0.4, 0.5, 0.6]])
            ]
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                # Test with out-of-range similarity
                mock_cosine.return_value = np.array([[1.5]])  # > 1.0
                
                similarity, succeeded = service.max_similarity_with_list_robust("text", ["item"])
                
                assert similarity == 1.0  # Clamped to max
                assert succeeded is True


class TestSmartTruncation:
    """Test the smart text truncation utility"""
    
    def test_smart_truncate_text_no_truncation_needed(self):
        """Test when text is shorter than limit"""
        with patch('services.embedding_service.SentenceTransformer'):
            service = EmbeddingService()
            
            text = "Short text"
            result = service.smart_truncate_text(text, limit=100)
            
            assert result == "Short text"
    
    def test_smart_truncate_text_sentence_boundary(self):
        """Test truncation at sentence boundary"""
        with patch('services.embedding_service.SentenceTransformer'):
            service = EmbeddingService()
            
            text = "First sentence. Second sentence. Third sentence."
            result = service.smart_truncate_text(text, limit=30)
            
            # Should truncate at period within acceptable range
            assert result == "First sentence."
    
    def test_smart_truncate_text_word_boundary(self):
        """Test truncation at word boundary when no good sentence boundary"""
        with patch('services.embedding_service.SentenceTransformer'):
            service = EmbeddingService()
            
            text = "This is a very long text without periods that should be truncated at word boundary"
            result = service.smart_truncate_text(text, limit=50)
            
            # Should end with complete word
            assert not result.endswith(" ")
            assert len(result) <= 50
            assert " " in result  # Contains at least one space (word boundary)
    
    def test_smart_truncate_text_character_fallback(self):
        """Test character truncation as last resort"""
        with patch('services.embedding_service.SentenceTransformer'):
            service = EmbeddingService()
            
            # Text with no good truncation points
            text = "A" * 100  # Long text with no spaces or periods
            result = service.smart_truncate_text(text, limit=50)
            
            assert len(result) == 50
            assert result == "A" * 50


class TestLegacyCompatibilityFunctions:
    """Test the legacy compatibility functions"""
    
    @patch('services.embedding_service.EmbeddingService')
    def test_get_sentence_model_default(self, mock_embedding_service):
        """Test legacy get_sentence_model with default model"""
        mock_service = MagicMock()
        mock_model = MagicMock()
        mock_service.get_model.return_value = mock_model
        mock_embedding_service.return_value = mock_service
        
        result = get_sentence_model()
        
        mock_embedding_service.assert_called_once_with("all-MiniLM-L6-v2")
        assert result == mock_model
    
    @patch('services.embedding_service.EmbeddingService')
    def test_get_sentence_model_custom(self, mock_embedding_service):
        """Test legacy get_sentence_model with custom model"""
        mock_service = MagicMock()
        mock_model = MagicMock()
        mock_service.get_model.return_value = mock_model
        mock_embedding_service.return_value = mock_service
        
        result = get_sentence_model("custom-model")
        
        mock_embedding_service.assert_called_once_with("custom-model")
        assert result == mock_model
    
    @patch('services.embedding_service.EmbeddingService')
    def test_deduplicate_articles_by_similarity_legacy(self, mock_embedding_service):
        """Test legacy deduplication function"""
        mock_service = MagicMock()
        mock_service.deduplicate_by_similarity.return_value = [0, 2, 4]
        mock_embedding_service.return_value = mock_service
        
        mock_model = MagicMock()
        titles = ["title1", "title2", "title3", "title4", "title5"]
        
        result = deduplicate_articles_by_similarity(titles, mock_model, 0.8)
        
        # Verify the service was created and used correctly
        assert mock_service.model == mock_model  # Model was assigned
        mock_service.deduplicate_by_similarity.assert_called_once_with(titles, 0.8)
        assert result == [0, 2, 4]


class TestEdgeCasesAndPerformance:
    """Test edge cases and performance considerations"""
    
    def test_empty_text_handling(self):
        """Test handling of empty texts"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = np.array([[]])
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            # Test various methods with empty text
            result1 = service.encode([""])
            result2 = service.similarity("", "")
            result3 = service.max_similarity_with_list("", ["test"])
            result4 = service.deduplicate_by_similarity(["", "test"], 0.8)
            
            # Should handle gracefully without crashing
            assert result1 is not None
            # Other results depend on implementation but shouldn't raise exceptions
    
    def test_large_text_lists(self):
        """Test performance with large text lists"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            # Mock large embeddings
            large_embeddings = np.random.rand(1000, 384)  # 1000 texts, 384-dim embeddings
            mock_model.encode.return_value = large_embeddings
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                mock_cosine.return_value = np.random.rand(1000, 1000)
                
                large_text_list = [f"text_{i}" for i in range(1000)]
                
                # Should handle large lists without issues
                result = service.deduplicate_by_similarity(large_text_list, 0.8)
                
                assert isinstance(result, list)
                assert all(isinstance(i, int) for i in result)
    
    def test_unicode_text_handling(self):
        """Test handling of unicode and special characters"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            unicode_texts = [
                "Hello 世界",  # Mixed English and Chinese
                "Café naïve résumé",  # Accented characters
                "🌟 Emoji text 🎉",  # Emoji
                "العربية النص",  # Arabic
                ""  # Empty string
            ]
            
            # Should handle unicode gracefully
            result = service.encode(unicode_texts)
            assert result is not None
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme similarity values"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = [
                np.array([[1.0, 0.0, 0.0]]),
                np.array([[1.0, 0.0, 0.0]])  # Identical embeddings
            ]
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                mock_cosine.return_value = np.array([[1.0000000001]])  # Slightly > 1.0
                
                similarity, succeeded = service.max_similarity_with_list_robust("text", ["same_text"])
                
                # Should be clamped to 1.0
                assert similarity == 1.0
                assert succeeded is True


class TestErrorRecovery:
    """Test comprehensive error recovery scenarios"""
    
    def test_model_loading_failure(self):
        """Test handling of model loading failures"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_st.side_effect = Exception("Model loading failed")
            
            with pytest.raises(Exception):
                EmbeddingService("invalid-model")
    
    def test_encoding_failure_recovery(self):
        """Test recovery from encoding failures"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            mock_model.encode.side_effect = [
                Exception("First call fails"),
                np.array([[0.1, 0.2, 0.3]])  # Second call succeeds
            ]
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            # First call should return 0.0 due to error handling
            result1 = service.similarity("text1", "text2")
            assert result1 == 0.0
    
    def test_memory_efficiency_large_matrices(self):
        """Test memory efficiency with large similarity matrices"""
        with patch('services.embedding_service.SentenceTransformer') as mock_st:
            mock_model = MagicMock()
            
            # Simulate memory-efficient processing
            def mock_encode(texts, **kwargs):
                return np.random.rand(len(texts), 384)
            
            mock_model.encode = mock_encode
            mock_st.return_value = mock_model
            
            service = EmbeddingService()
            
            with patch('services.embedding_service.cosine_similarity') as mock_cosine:
                def efficient_similarity(a, b):
                    # Simulate memory-efficient similarity calculation
                    return np.random.rand(a.shape[0], b.shape[0])
                
                mock_cosine.side_effect = efficient_similarity
                
                # Test with reasonably large lists
                texts1 = [f"text1_{i}" for i in range(100)]
                texts2 = [f"text2_{i}" for i in range(100)]
                
                result = service.batch_similarity(texts1, texts2)
                
                assert len(result) == 100
                assert len(result[0]) == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "--cov=services.embedding_service"])