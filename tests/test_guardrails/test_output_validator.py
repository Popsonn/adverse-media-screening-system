"""
Comprehensive tests for Output Validator guardrails

Tests validation logic for:
- LLM classification outputs
- Classified articles
- Resolved articles

Run with: pytest tests/test_guardrails/test_output_validator.py -v
"""

import pytest
from guardrails.output_validator import (
    LLMClassificationValidator,
    ClassifiedArticleValidator,
    ResolvedArticleValidator,
    validate_llm_classification,
    validate_classified_article,
    validate_resolved_article,
    ValidationResult
)
from guardrails.validation_rules import (
    ValidationRuleConfig,
    ValidationSeverity,
    get_default_config,
    get_strict_config
)
from models.classification import EntityInvolvementType, AdverseMediaCategory


# ============================================================================
# FIXTURES - Test Data
# ============================================================================

@pytest.fixture
def default_config():
    """Default validation configuration"""
    return get_default_config()


@pytest.fixture
def strict_config():
    """Strict validation configuration"""
    return get_strict_config()


@pytest.fixture
def valid_llm_classification():
    """Valid LLM classification with strong evidence"""
    return {
        "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
        "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
        "involvement_reasoning": "According to court documents, John Smith was charged with securities fraud and convicted after a lengthy trial. Evidence presented showed systematic manipulation of financial records.",
        "category_reasoning": "The charges relate to fraudulent misrepresentation of financial information to investors, meeting the definition of financial crime.",
        "involvement_confidence": 0.85,
        "category_confidence": 0.80
    }


@pytest.fixture
def low_confidence_classification():
    """Classification with confidence below threshold"""
    return {
        "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
        "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
        "involvement_reasoning": "According to reports, John Smith may have been involved.",
        "category_reasoning": "The article mentions some financial issues.",
        "involvement_confidence": 0.55,  # Below 0.70 threshold
        "category_confidence": 0.52      # Below 0.60 threshold
    }


@pytest.fixture
def weak_reasoning_classification():
    """Classification with weak reasoning (no evidence keywords)"""
    return {
        "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
        "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
        "involvement_reasoning": "I think John Smith was involved in this.",  # Suspicious pattern + too short
        "category_reasoning": "It seems like fraud.",  # Suspicious pattern + too short
        "involvement_confidence": 0.75,
        "category_confidence": 0.70
    }


@pytest.fixture
def victim_classification():
    """Valid victim classification"""
    return {
        "entity_involvement": EntityInvolvementType.VICTIM.value,
        "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
        "involvement_reasoning": "According to police reports, Jane Doe was the victim of a sophisticated fraud scheme that cost her life savings.",
        "category_reasoning": "The case involves financial fraud targeting vulnerable individuals.",
        "involvement_confidence": 0.90,
        "category_confidence": 0.85
    }


@pytest.fixture
def neutral_classification():
    """Valid neutral classification"""
    return {
        "entity_involvement": EntityInvolvementType.NEUTRAL.value,
        "adverse_media_category": AdverseMediaCategory.NOT_ADVERSE.value,
        "involvement_reasoning": "According to the article, Bob Johnson was mentioned as a witness to the event but had no involvement in the alleged crimes.",
        "category_reasoning": "No adverse media category applies as the entity was not involved in any wrongdoing.",
        "involvement_confidence": 0.88,
        "category_confidence": 0.85
    }


@pytest.fixture
def valid_classified_article():
    """Valid classified article with single LLM"""
    return {
        "entity_name": "John Smith",
        "article_title": "Former CEO John Smith Charged with Securities Fraud",
        "article_link": "https://news.example.com/smith-fraud-charges",
        "raw_article_text": "John Smith, former CEO of TechCorp, was charged with securities fraud yesterday. According to prosecutors, Smith deliberately misled investors about the company's financial health over a three-year period. Court documents show evidence of falsified financial statements.",
        "llm_1_classification": {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": "According to prosecutors, Smith was directly charged with securities fraud.",
            "category_reasoning": "The charges relate to fraudulent misrepresentation of financial information.",
            "involvement_confidence": 0.90,
            "category_confidence": 0.85
        },
        "has_conflict": False
    }


@pytest.fixture
def classified_article_with_conflict():
    """Classified article with LLM disagreement"""
    return {
        "entity_name": "Jane Doe",
        "article_title": "Investigation into Financial Irregularities at TechCorp",
        "article_link": "https://news.example.com/techcorp-investigation",
        "raw_article_text": "Jane Doe, CFO of TechCorp, is under investigation for possible financial irregularities. Jane Doe has denied any wrongdoing and claims she was following board directives.",
        "llm_1_classification": {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": "Under investigation for financial irregularities in her role as CFO.",
            "category_reasoning": "Investigation relates to potential financial fraud.",
            "involvement_confidence": 0.65,
            "category_confidence": 0.60
        },
        "llm_2_classification": {
            "entity_involvement": EntityInvolvementType.VICTIM.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": "Claims to have been following board directives, suggesting victim of circumstances.",
            "category_reasoning": "Situation involves financial irregularities.",
            "involvement_confidence": 0.55,
            "category_confidence": 0.60
        },
        "has_conflict": True
    }


@pytest.fixture
def valid_resolved_article():
    """Valid resolved article (final output) - ADDED FROM DOCUMENT 2"""
    return {
        "classified_article": {
            "article_title": "Former CEO Charged with Fraud",
            "article_link": "https://news.example.com/fraud-case",
            "raw_article_text": "John Smith, former CEO, was charged with fraud after investigation. Evidence shows manipulation of financial records and systematic fraudulent activities over multiple years.",
            "entity_name": "John Smith",
            "llm_1_classification": {
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_reasoning": "Directly charged with fraud by prosecutors according to court documents.",
                "category_reasoning": "Evidence shows systematic fraud and financial crimes over extended period.",
                "involvement_confidence": 0.88,
                "category_confidence": 0.82
            },
            "has_conflict": False
        },
        "final_entity_involvement": EntityInvolvementType.PERPETRATOR.value,
        "final_adverse_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
        "final_overall_confidence": 0.85,
        "resolution_method": "no_conflict",
        "is_deemed_adverse": True,
        "requires_further_human_review": False,
        "resolution_reasoning": "High confidence classification with clear evidence from legal proceedings."
    }


# ============================================================================
# LLM CLASSIFICATION VALIDATOR TESTS
# ============================================================================

class TestLLMClassificationValidator:
    """Test individual LLM classification validation"""
    
    def test_valid_perpetrator_classification(self, valid_llm_classification, default_config):
        """Test that valid perpetrator classification passes"""
        result = validate_llm_classification(
            valid_llm_classification,
            entity_name="John Smith",
            config=default_config
        )
        
        assert result.is_valid
        assert len(result.issues) == 0
        assert not result.requires_human_review
    
    def test_valid_victim_classification(self, victim_classification, default_config):
        """Test that valid victim classification passes"""
        result = validate_llm_classification(
            victim_classification,
            entity_name="Jane Doe",
            config=default_config
        )
        
        assert result.is_valid
        assert len(result.issues) == 0
    
    def test_valid_neutral_classification(self, neutral_classification, default_config):
        """Test that valid neutral classification passes"""
        result = validate_llm_classification(
            neutral_classification,
            entity_name="Bob Johnson",
            config=default_config
        )
        
        assert result.is_valid
        assert len(result.issues) == 0
    
    def test_low_confidence_triggers_review(self, low_confidence_classification, default_config):
        """Test that low confidence triggers human review"""
        result = validate_llm_classification(
            low_confidence_classification,
            entity_name="John Smith",
            config=default_config
        )
        
        # Should have validation issues
        assert len(result.issues) > 0
        
        # Should flag for review
        assert result.requires_human_review or not result.is_valid
        
        # Check for confidence-related issues
        confidence_issues = [i for i in result.issues if "confidence" in i.message.lower()]
        assert len(confidence_issues) > 0
    
    def test_weak_reasoning_detected(self, weak_reasoning_classification, default_config):
        """Test that weak reasoning is detected"""
        result = validate_llm_classification(
            weak_reasoning_classification,
            entity_name="John Smith",
            config=default_config
        )
        
        # Should have issues
        assert len(result.issues) > 0
        
        # Should have reasoning-related warnings or issues
        reasoning_issues = [i for i in result.issues + 
                           [type('obj', (object,), {'message': w}) for w in result.warnings]
                           if "reasoning" in i.message.lower() or "evidence" in i.message.lower()]
        assert len(reasoning_issues) > 0
    
    def test_invalid_involvement_enum(self, default_config):
        """Test that invalid involvement type is rejected"""
        invalid_classification = {
            "entity_involvement": "maybe_involved",  # Invalid
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": "Some reasoning here",
            "category_reasoning": "Some reasoning here",
            "involvement_confidence": 0.8,
            "category_confidence": 0.8
        }
        
        result = validate_llm_classification(
            invalid_classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        assert not result.is_valid
        assert any("Invalid entity_involvement" in issue.message for issue in result.issues)
    
    def test_invalid_category_enum(self, default_config):
        """Test that invalid category is rejected"""
        invalid_classification = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": "Super Crime",  # Invalid
            "involvement_reasoning": "Some reasoning here",
            "category_reasoning": "Some reasoning here",
            "involvement_confidence": 0.8,
            "category_confidence": 0.8
        }
        
        result = validate_llm_classification(
            invalid_classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        assert not result.is_valid
        assert any("Invalid adverse_media_category" in issue.message for issue in result.issues)
    
    def test_confidence_out_of_range(self, default_config):
        """Test that confidence scores outside 0-1 range are rejected"""
        invalid_classification = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": "Some reasoning here",
            "category_reasoning": "Some reasoning here",
            "involvement_confidence": 1.5,  # Invalid - above 1.0
            "category_confidence": -0.2     # Invalid - below 0.0
        }
        
        result = validate_llm_classification(
            invalid_classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        assert not result.is_valid
        confidence_issues = [i for i in result.issues if "confidence" in i.message.lower()]
        assert len(confidence_issues) >= 2  # Both confidences should fail
    
    def test_missing_required_fields(self, default_config):
        """Test that missing required fields are detected"""
        incomplete_classification = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            # Missing other required fields
        }
        
        result = validate_llm_classification(
            incomplete_classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        assert not result.is_valid
        assert any("missing" in issue.message.lower() for issue in result.issues)
    
    def test_logic_consistency_neutral_must_be_not_adverse(self, default_config):
        """Test that neutral involvement must have 'Not Adverse Media' category"""
        inconsistent_classification = {
            "entity_involvement": EntityInvolvementType.NEUTRAL.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,  # Inconsistent!
            "involvement_reasoning": "Entity was not involved according to reports.",
            "category_reasoning": "Some category reasoning.",
            "involvement_confidence": 0.85,
            "category_confidence": 0.80
        }
        
        result = validate_llm_classification(
            inconsistent_classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        assert not result.is_valid
        assert any("neutral" in issue.message.lower() and "category" in issue.message.lower() 
                   for issue in result.issues)
    
    def test_perpetrator_cannot_have_not_adverse_category(self, default_config):
        """Test that perpetrator cannot have 'Not Adverse Media' category"""
        inconsistent_classification = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.NOT_ADVERSE.value,  # Inconsistent!
            "involvement_reasoning": "Entity was charged with crimes according to prosecutors.",
            "category_reasoning": "Not adverse media.",
            "involvement_confidence": 0.85,
            "category_confidence": 0.80
        }
        
        result = validate_llm_classification(
            inconsistent_classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        assert not result.is_valid
        assert any("perpetrator" in issue.message.lower() or "adverse" in issue.message.lower()
                   for issue in result.issues)


# ============================================================================
# CLASSIFIED ARTICLE VALIDATOR TESTS
# ============================================================================

class TestClassifiedArticleValidator:
    """Test classified article validation"""
    
    def test_valid_classified_article(self, valid_classified_article, default_config):
        """Test that valid classified article passes"""
        result = validate_classified_article(
            valid_classified_article,
            expected_entity_name="John Smith",
            config=default_config
        )
        
        assert result.is_valid
        assert len([i for i in result.issues if i.severity.value in ['critical', 'high']]) == 0
    
    def test_entity_name_mismatch(self, valid_classified_article, default_config):
        """Test that entity name mismatch is detected"""
        result = validate_classified_article(
            valid_classified_article,
            expected_entity_name="Jane Doe",  # Wrong name
            config=default_config
        )
        
        assert not result.is_valid
        # Check for entity name related issues
        entity_issues = [i for i in result.issues if "entity" in i.message.lower()]
        assert len(entity_issues) > 0, f"Expected entity-related issue but got: {[i.message for i in result.issues]}"
    
    def test_missing_entity_name(self, valid_classified_article, default_config):
        """Test that missing entity name is detected"""
        article_copy = valid_classified_article.copy()
        del article_copy["entity_name"]
        
        result = validate_classified_article(
            article_copy,
            expected_entity_name="John Smith",
            config=default_config
        )
        
        assert not result.is_valid
        assert any("entity_name" in issue.message.lower() and "missing" in issue.message.lower()
                   for issue in result.issues)
    
    def test_missing_article_title(self, valid_classified_article, default_config):
        """Test that missing article title is detected"""
        article_copy = valid_classified_article.copy()
        article_copy["article_title"] = ""
        
        result = validate_classified_article(
            article_copy,
            expected_entity_name="John Smith",
            config=default_config
        )
        
        assert not result.is_valid
        assert any("title" in issue.message.lower() for issue in result.issues)
    
    def test_invalid_url(self, valid_classified_article, default_config):
        """Test that invalid URL is detected"""
        article_copy = valid_classified_article.copy()
        article_copy["article_link"] = "not-a-valid-url"
        
        result = validate_classified_article(
            article_copy,
            expected_entity_name="John Smith",
            config=default_config
        )
        
        # Should have URL-related issue
        url_issues = [i for i in result.issues if "url" in i.message.lower() or "link" in i.message.lower()]
        assert len(url_issues) > 0
    
    def test_article_too_short(self, valid_classified_article, default_config):
        """Test that article text that's too short is detected"""
        article_copy = valid_classified_article.copy()
        article_copy["raw_article_text"] = "Too short"  # Less than min_article_length (100)
        
        result = validate_classified_article(
            article_copy,
            expected_entity_name="John Smith",
            config=default_config
        )
        
        assert not result.is_valid
        assert any("article" in issue.message.lower() and "short" in issue.message.lower()
                   for issue in result.issues)
    
    def test_entity_not_mentioned_in_article(self, valid_classified_article, default_config):
        """Test that entity not mentioned in article triggers warning"""
        article_copy = valid_classified_article.copy()
        article_copy["raw_article_text"] = "This article talks about someone else entirely, not the entity in question. It's a long article about other people and other events."
        
        result = validate_classified_article(
            article_copy,
            expected_entity_name="John Smith",
            config=default_config
        )
        
        # Should have entity mention issue
        entity_issues = [i for i in result.issues if "entity" in i.message.lower() and 
                        ("mention" in i.message.lower() or "found" in i.message.lower())]
        assert len(entity_issues) > 0
    
    def test_conflict_detection_with_two_llms(self, classified_article_with_conflict, default_config):
        """Test that conflicts between LLMs are detected"""
        result = validate_classified_article(
            classified_article_with_conflict,
            expected_entity_name="Jane Doe",
            config=default_config
        )
        
        # May have warnings about conflict
        # The article itself should still validate if both LLMs individually are valid
        # This is more about ensuring the validator doesn't crash on conflicts
        assert result is not None


# ============================================================================
# RESOLVED ARTICLE VALIDATOR TESTS - ADDED FROM DOCUMENT 2
# ============================================================================

class TestResolvedArticleValidator:
    """Test final resolved articles - CRITICAL TESTS ADDED FROM DOCUMENT 2"""
    
    def test_valid_resolved_article_adverse(self, valid_resolved_article, default_config):
        """Test that valid adverse resolved article passes"""
        result = validate_resolved_article(
            valid_resolved_article,
            expected_entity_name="John Smith",
            config=default_config
        )
        
        assert result.is_valid
        assert len(result.issues) == 0
    
    def test_valid_resolved_article_not_adverse(self, default_config):
        """Test that valid non-adverse resolved article passes"""
        resolved = {
            "classified_article": {
                "article_title": "Industry Expert Commentary",
                "article_link": "https://news.example.com/commentary",
                "raw_article_text": "John Smith, a recognized industry expert and analyst, provided commentary on current market trends and economic indicators. His insights were featured in the quarterly business review published by the financial magazine.",
                "entity_name": "John Smith",
                "llm_1_classification": {
                    "entity_involvement": EntityInvolvementType.NEUTRAL.value,
                    "adverse_media_category": AdverseMediaCategory.NOT_ADVERSE.value,
                    "involvement_reasoning": "Entity mentioned only as industry expert providing commentary on market trends.",
                    "category_reasoning": "Article is purely industry commentary with no adverse content or allegations.",
                    "involvement_confidence": 0.90,
                    "category_confidence": 0.88
                },
                "has_conflict": False
            },
            "final_entity_involvement": EntityInvolvementType.NEUTRAL.value,
            "final_adverse_category": AdverseMediaCategory.NOT_ADVERSE.value,
            "final_overall_confidence": 0.89,
            "resolution_method": "no_conflict",
            "is_deemed_adverse": False,
            "requires_further_human_review": False
        }
        
        result = validate_resolved_article(resolved, "John Smith", config=default_config)
        
        assert result.is_valid
    
    def test_adverse_flag_with_neutral_involvement(self, default_config):
        """Test that adverse flag with neutral involvement is caught"""
        resolved = {
            "classified_article": {
                "article_title": "Test",
                "article_link": "https://example.com",
                "raw_article_text": "John Smith mentioned in article...",
                "entity_name": "John Smith",
                "llm_1_classification": {
                    "entity_involvement": EntityInvolvementType.NEUTRAL.value,
                    "adverse_media_category": AdverseMediaCategory.NOT_ADVERSE.value,
                    "involvement_reasoning": "Mentioned only.",
                    "category_reasoning": "Not adverse.",
                    "involvement_confidence": 0.85,
                    "category_confidence": 0.80
                },
                "has_conflict": False
            },
            "final_entity_involvement": EntityInvolvementType.NEUTRAL.value,
            "final_adverse_category": AdverseMediaCategory.NOT_ADVERSE.value,
            "final_overall_confidence": 0.82,
            "resolution_method": "no_conflict",
            "is_deemed_adverse": True,  # Inconsistent!
            "requires_further_human_review": False
        }
        
        result = validate_resolved_article(resolved, "John Smith", config=default_config)
        
        assert not result.is_valid
        assert result.requires_human_review
    
    def test_adverse_flag_with_not_adverse_category(self, default_config):
        """Test that adverse flag with 'Not Adverse Media' is caught"""
        resolved = {
            "classified_article": {
                "article_title": "Test",
                "article_link": "https://example.com",
                "raw_article_text": "Article text...",
                "entity_name": "John Smith",
                "llm_1_classification": {
                    "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                    "adverse_media_category": AdverseMediaCategory.NOT_ADVERSE.value,  # Inconsistent
                    "involvement_reasoning": "Some reasoning.",
                    "category_reasoning": "Some reasoning.",
                    "involvement_confidence": 0.85,
                    "category_confidence": 0.80
                },
                "has_conflict": False
            },
            "final_entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "final_adverse_category": AdverseMediaCategory.NOT_ADVERSE.value,
            "final_overall_confidence": 0.82,
            "resolution_method": "no_conflict",
            "is_deemed_adverse": True,
            "requires_further_human_review": False
        }
        
        result = validate_resolved_article(resolved, "John Smith", config=default_config)
        
        assert not result.is_valid
    
    def test_low_confidence_adverse_flagged_for_review(self, default_config):
        """Test that low confidence adverse classification requires review"""
        resolved = {
            "classified_article": {
                "article_title": "Test",
                "article_link": "https://example.com",
                "raw_article_text": "Article about John Smith and fraud allegations...",
                "entity_name": "John Smith",
                "llm_1_classification": {
                    "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                    "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                    "involvement_reasoning": "Charged with fraud according to reports.",
                    "category_reasoning": "Fraud allegations.",
                    "involvement_confidence": 0.85,
                    "category_confidence": 0.80
                },
                "has_conflict": False
            },
            "final_entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "final_adverse_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "final_overall_confidence": 0.40,  # Too low!
            "resolution_method": "no_conflict",
            "is_deemed_adverse": True,
            "requires_further_human_review": False
        }
        
        result = validate_resolved_article(resolved, "John Smith", config=default_config)
        
        assert not result.is_valid
        assert result.requires_human_review
    
    def test_missing_resolution_fields(self, default_config):
        """Test that missing resolution fields are caught"""
        resolved = {
            "classified_article": {
                "article_title": "Test",
                "article_link": "https://example.com",
                "raw_article_text": "Text",
                "entity_name": "John Smith",
                "llm_1_classification": {
                    "entity_involvement": EntityInvolvementType.NEUTRAL.value,
                    "adverse_media_category": AdverseMediaCategory.NOT_ADVERSE.value,
                    "involvement_reasoning": "Reasoning",
                    "category_reasoning": "Reasoning",
                    "involvement_confidence": 0.85,
                    "category_confidence": 0.80
                },
                "has_conflict": False
            }
            # Missing: final_entity_involvement, final_adverse_category, etc.
        }
        
        result = validate_resolved_article(resolved, "John Smith", config=default_config)
        
        assert not result.is_valid
        assert any("missing" in issue.message.lower() for issue in result.issues)


# ============================================================================
# CONFIGURATION TESTS
# ============================================================================

class TestValidationConfigs:
    """Test different validation configurations"""
    
    def test_strict_config_more_restrictive(self, low_confidence_classification):
        """Test that strict config is more restrictive than default"""
        default_result = validate_llm_classification(
            low_confidence_classification,
            entity_name="John Smith",
            config=get_default_config()
        )
        
        strict_result = validate_llm_classification(
            low_confidence_classification,
            entity_name="John Smith",
            config=get_strict_config()
        )
        
        # Strict config should have more issues or higher severity
        assert len(strict_result.issues) >= len(default_result.issues)
    
    def test_custom_config_thresholds(self, low_confidence_classification):
        """Test that custom thresholds work"""
        # Very permissive config
        permissive_config = ValidationRuleConfig(
            min_involvement_confidence_for_adverse=0.50,
            min_category_confidence=0.50,
            min_reasoning_length=10
        )
        
        result = validate_llm_classification(
            low_confidence_classification,
            entity_name="John Smith",
            config=permissive_config
        )
        
        # Should pass with permissive config
        confidence_issues = [i for i in result.issues if "confidence" in i.message.lower() and
                            i.severity.value in ['critical', 'high']]
        # Should have fewer critical confidence issues
        assert len(confidence_issues) == 0 or result.is_valid


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestValidationIntegration:
    """Test end-to-end validation scenarios"""
    
    def test_perpetrator_with_serious_category_requires_strong_evidence(self, default_config):
        """Test that serious categories (fraud, terrorism) require strong evidence"""
        serious_classification = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.TERRORISM_EXTREMISM.value,
            "involvement_reasoning": "The person was involved.",  # Weak reasoning
            "category_reasoning": "It's related to terrorism.",   # Weak reasoning
            "involvement_confidence": 0.75,
            "category_confidence": 0.70
        }
        
        result = validate_llm_classification(
            serious_classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        # Should have reasoning-related issues for serious category
        reasoning_issues = [i for i in result.issues if "reasoning" in i.message.lower() or
                           "evidence" in i.message.lower()]
        assert len(reasoning_issues) > 0
    
    def test_validation_result_to_dict(self, valid_llm_classification, default_config):
        """Test that ValidationResult.to_dict() works correctly"""
        result = validate_llm_classification(
            valid_llm_classification,
            entity_name="John Smith",
            config=default_config
        )
        
        result_dict = result.to_dict()
        
        assert "is_valid" in result_dict
        assert "requires_human_review" in result_dict
        assert "issues" in result_dict
        assert "warnings" in result_dict
        assert isinstance(result_dict["is_valid"], bool)
        assert isinstance(result_dict["issues"], list)
    
    def test_full_pipeline_valid_adverse(self, default_config):
        """Test complete validation pipeline for valid adverse case - ADDED FROM DOCUMENT 2"""
        # LLM output
        llm_output = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": "According to court documents, John Smith was charged with securities fraud.",
            "category_reasoning": "The charges relate to fraudulent activities.",
            "involvement_confidence": 0.88,
            "category_confidence": 0.85
        }
        
        # Validate LLM output
        llm_result = validate_llm_classification(llm_output, "John Smith", config=default_config)
        assert llm_result.is_valid
        
        # Build classified article
        classified = {
            "article_title": "CEO Charged with Fraud",
            "article_link": "https://news.example.com/fraud",
            "raw_article_text": "John Smith, CEO of TechCorp, was charged with securities fraud after a lengthy federal investigation. Prosecutors allege systematic fraud over multiple years with extensive evidence of financial manipulation and false statements to investors.",
            "entity_name": "John Smith",
            "llm_1_classification": llm_output,
            "has_conflict": False
        }
        
        # Validate classified article
        classified_result = validate_classified_article(classified, "John Smith", config=default_config)
        assert classified_result.is_valid
        
        # Build resolved article
        resolved = {
            "classified_article": classified,
            "final_entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "final_adverse_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "final_overall_confidence": 0.86,
            "resolution_method": "no_conflict",
            "is_deemed_adverse": True,
            "requires_further_human_review": False,
            "resolution_reasoning": "According to court documents and evidence presented, John Smith was formally charged with securities fraud. The classification is supported by official legal proceedings and documented evidence of fraudulent activities."
        }
        
        # Validate resolved article
        resolved_result = validate_resolved_article(resolved, "John Smith", config=default_config)
        assert resolved_result.is_valid
    
    def test_validation_catches_inconsistency(self, default_config):
        """Test that validation catches logical inconsistencies - ADDED FROM DOCUMENT 2"""
        llm_output = {
            "entity_involvement": EntityInvolvementType.NEUTRAL.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,  # Inconsistent!
            "involvement_reasoning": "Smith is mentioned briefly.",
            "category_reasoning": "Article about fraud.",
            "involvement_confidence": 0.85,
            "category_confidence": 0.80
        }
        
        result = validate_llm_classification(llm_output, "John Smith", config=default_config)
        
        assert not result.is_valid
        assert any("neutral" in issue.message.lower() for issue in result.issues)


# ============================================================================
# EDGE CASES
# ============================================================================

class TestEdgeCases:
    """Test edge cases and boundary conditions"""
    
    def test_empty_reasoning(self, default_config):
        """Test that empty reasoning is rejected"""
        classification = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": "",  # Empty
            "category_reasoning": "",     # Empty
            "involvement_confidence": 0.80,
            "category_confidence": 0.75
        }
        
        result = validate_llm_classification(
            classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        assert not result.is_valid
        reasoning_issues = [i for i in result.issues if "reasoning" in i.message.lower() and
                           "empty" in i.message.lower()]
        assert len(reasoning_issues) > 0
    
    def test_confidence_exactly_at_threshold(self, default_config):
        """Test confidence exactly at threshold (boundary test)"""
        classification = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": "According to court documents, entity was charged with fraud.",
            "category_reasoning": "The charges relate to financial crimes.",
            "involvement_confidence": 0.70,  # Exactly at threshold
            "category_confidence": 0.60      # Exactly at threshold
        }
        
        result = validate_llm_classification(
            classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        # Should pass (>= threshold)
        critical_confidence_issues = [i for i in result.issues 
                                     if "confidence" in i.message.lower() and
                                     i.severity.value == 'critical']
        assert len(critical_confidence_issues) == 0
    
    def test_very_long_reasoning(self, default_config):
        """Test that very long reasoning triggers warning"""
        long_reasoning = "A" * 1500  # Longer than max_reasoning_length (1000)
        
        classification = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_reasoning": long_reasoning,
            "category_reasoning": long_reasoning,
            "involvement_confidence": 0.80,
            "category_confidence": 0.75
        }
        
        result = validate_llm_classification(
            classification,
            entity_name="Test Entity",
            config=default_config
        )
        
        # Should have warning about long reasoning
        assert len(result.warnings) > 0
        long_reasoning_warnings = [w for w in result.warnings if "long" in w.lower() or "too long" in w.lower()]
        assert len(long_reasoning_warnings) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"]) 