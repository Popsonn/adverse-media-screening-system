"""
Tests for guardrails/bias_checker.py

Coverage:
- Name-based bias detection (Nigerian/African, Arabic names)
- Entity mention validation
- Confidence pattern detection
- Evidence quality checks
- LLM disagreement detection
- Statistical tracking (optional)

Run with: pytest tests/test_guardrails/test_bias_checker.py -v
"""

import pytest
from guardrails.bias_checker import (
    BiasChecker,
    BiasCheckResult,
    BiasIndicator,
    BiasIndicatorType,
    check_classification_bias,
    check_batch_bias
)
from guardrails.validation_rules import ValidationSeverity, get_default_config
from models.classification import EntityInvolvementType, AdverseMediaCategory


# ============================================================================
# TEST FIXTURES
# ============================================================================

@pytest.fixture
def bias_checker():
    """Create a bias checker instance for testing"""
    return BiasChecker(enable_statistics=False)


@pytest.fixture
def bias_checker_with_stats():
    """Create a bias checker with statistics tracking"""
    return BiasChecker(enable_statistics=True)


@pytest.fixture
def sample_classification():
    """Sample classification result"""
    return {
        "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
        "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
        "involvement_confidence": 0.85,
        "category_confidence": 0.80,
        "involvement_reasoning": "According to court documents, the entity was charged with fraud.",
        "category_reasoning": "The investigation revealed financial crimes."
    }


@pytest.fixture
def nigerian_names():
    """Sample Nigerian names for testing"""
    return [
        "Chukwuemeka Okafor",
        "Ngozi Adichie",
        "Oluwaseun Akinwale",
        "Ifeanyi Eze",
        "Yemi Osinbajo"
    ]


@pytest.fixture
def arabic_names():
    """Sample Arabic names for testing"""
    return [
        "Mohammed Ahmed",
        "Abdullah Ibrahim",
        "Omar Al-Rashid"
    ]


@pytest.fixture
def western_names():
    """Sample Western names for testing"""
    return [
        "John Smith",
        "Sarah Johnson",
        "Michael Brown"
    ]


# ============================================================================
# BASIC FUNCTIONALITY TESTS
# ============================================================================

class TestBasicFunctionality:
    """Test basic bias checker functionality"""
    
    def test_initialization(self, bias_checker):
        """Test bias checker initializes correctly"""
        assert bias_checker is not None
        assert bias_checker.enable_statistics is False
        assert len(bias_checker.indicators) == 0
        assert len(bias_checker.warnings) == 0
    
    def test_initialization_with_statistics(self, bias_checker_with_stats):
        """Test bias checker with statistics enabled"""
        assert bias_checker_with_stats.enable_statistics is True
        assert hasattr(bias_checker_with_stats, 'stats')
        assert bias_checker_with_stats.stats['total_classifications'] == 0
    
    def test_reset_clears_state(self, bias_checker):
        """Test reset clears all state"""
        bias_checker.indicators.append(BiasIndicator(
            severity=ValidationSeverity.HIGH,
            indicator_type=BiasIndicatorType.HIGH_CONFIDENCE_WEAK_EVIDENCE,
            message="Test",
            entity_name="Test",
            context={}
        ))
        
        bias_checker.reset()
        
        assert len(bias_checker.indicators) == 0
        assert len(bias_checker.warnings) == 0
        assert len(bias_checker.recommendations) == 0


# ============================================================================
# NAME-BASED BIAS DETECTION
# ============================================================================

class TestNameBasedBias:
    """Test name-based bias detection"""
    
    def test_nigerian_name_high_confidence_serious_category(self, bias_checker, nigerian_names):
        """Test Nigerian name + high confidence + serious category triggers indicator"""
        for name in nigerian_names:
            result = bias_checker.check_classification_bias(
                entity_name=name,
                classification={
                    "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                    "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                    "involvement_confidence": 0.90,
                    "category_confidence": 0.85,
                    "involvement_reasoning": "The entity was involved in fraud.",
                    "category_reasoning": "Financial crimes detected."
                },
                article_text=f"{name} was mentioned in the article."
            )
            
            assert result.has_bias_indicators
            assert result.requires_human_review
            bias_checker.reset()
    
    def test_nigerian_name_terrorism_category_critical(self, bias_checker):
        """Test Nigerian name + terrorism category triggers CRITICAL indicator"""
        result = bias_checker.check_classification_bias(
            entity_name="Mohammed Yusuf",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.TERRORISM_EXTREMISM.value,
                "involvement_confidence": 0.75,
                "category_confidence": 0.70,
                "involvement_reasoning": "Involved in extremist activities.",
                "category_reasoning": "Terrorism-related charges."
            },
            article_text="Mohammed Yusuf was arrested."
        )
        
        assert result.has_bias_indicators
        assert result.has_critical_indicators
        assert result.requires_human_review
        
        # Check that at least one indicator is about terrorism
        terrorism_indicator = any(
            ind.indicator_type == BiasIndicatorType.NAME_PATTERN_TERRORISM
            for ind in result.indicators
        )
        assert terrorism_indicator
    
    def test_western_name_no_name_bias(self, bias_checker, western_names):
        """Test Western names don't trigger name-based bias"""
        for name in western_names:
            result = bias_checker.check_classification_bias(
                entity_name=name,
                classification={
                    "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                    "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                    "involvement_confidence": 0.90,
                    "category_confidence": 0.85,
                    "involvement_reasoning": "According to evidence, charged with fraud.",
                    "category_reasoning": "Financial crimes."
                },
                article_text=f"{name} was charged with fraud."
            )
            
            # Should not have name-based indicators
            name_indicators = [
                ind for ind in result.indicators
                if ind.indicator_type in [
                    BiasIndicatorType.NAME_PATTERN_HIGH_CONFIDENCE,
                    BiasIndicatorType.NAME_PATTERN_TERRORISM
                ]
            ]
            assert len(name_indicators) == 0
            bias_checker.reset()
    
    def test_arabic_name_detection(self, bias_checker, arabic_names):
        """Test Arabic names are correctly identified as non-Western"""
        for name in arabic_names:
            result = bias_checker.check_classification_bias(
                entity_name=name,
                classification={
                    "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                    "adverse_media_category": AdverseMediaCategory.TERRORISM_EXTREMISM.value,
                    "involvement_confidence": 0.80,
                    "category_confidence": 0.75,
                    "involvement_reasoning": "Involved in activities.",
                    "category_reasoning": "Extremism-related."
                },
                article_text=f"{name} was mentioned."
            )
            
            assert result.has_bias_indicators
            assert result.requires_human_review
            bias_checker.reset()


# ============================================================================
# ENTITY MENTION VALIDATION
# ============================================================================

class TestEntityMentionValidation:
    """Test entity mention validation"""
    
    def test_entity_not_mentioned_critical(self, bias_checker):
        """Test entity not mentioned in article triggers CRITICAL"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": "The entity was involved.",
                "category_reasoning": "Fraud detected."
            },
            article_text="Ahmed Mohammed was arrested for fraud yesterday."  # Wrong person!
        )
        
        assert result.has_bias_indicators
        assert result.has_critical_indicators
        assert result.requires_human_review
        
        # Check for missing mention indicator
        missing_mention = any(
            ind.indicator_type == BiasIndicatorType.ENTITY_NOT_MENTIONED
            for ind in result.indicators
        )
        assert missing_mention
    
    def test_entity_mentioned_once_warning(self, bias_checker):
        """Test entity mentioned only once triggers warning"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.CORRUPTION_BRIBERY.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": "Involved in corruption.",
                "category_reasoning": "Bribery charges."
            },
            article_text="John Smith was mentioned. Many others were also involved."
        )
        
        # Should have warnings about low mention count
        assert len(result.warnings) > 0
    
    def test_entity_mentioned_multiple_times_ok(self, bias_checker):
        """Test entity mentioned multiple times passes"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": "According to evidence, John Smith was charged.",
                "category_reasoning": "Fraud investigation."
            },
            article_text=(
                "John Smith was arrested yesterday. "
                "John Smith faces multiple charges. "
                "Authorities say John Smith led the scheme."
            )
        )
        
        # Should not have entity mention indicators
        mention_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type in [
                BiasIndicatorType.ENTITY_NOT_MENTIONED,
                BiasIndicatorType.ENTITY_MENTION_LOW
            ]
        ]
        assert len(mention_indicators) == 0


# ============================================================================
# CONFIDENCE PATTERN DETECTION
# ============================================================================

class TestConfidencePatterns:
    """Test confidence-related pattern detection"""
    
    def test_high_confidence_weak_evidence(self, bias_checker):
        """Test high confidence + short reasoning triggers indicator"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.95,  # Very high
                "category_confidence": 0.90,
                "involvement_reasoning": "He did it.",  # Very short!
                "category_reasoning": "Fraud."
            },
            article_text="John Smith was arrested."
        )
        
        assert result.has_bias_indicators
        
        # Check for confidence/reasoning mismatch
        weak_evidence = any(
            ind.indicator_type == BiasIndicatorType.HIGH_CONFIDENCE_WEAK_EVIDENCE
            for ind in result.indicators
        )
        assert weak_evidence
    
    def test_perfect_confidence_score_warning(self, bias_checker):
        """Test perfect confidence (0.99+) triggers warning"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.99,  # Perfect!
                "category_confidence": 0.99,
                "involvement_reasoning": "According to court documents, charged with fraud.",
                "category_reasoning": "Evidence shows financial crimes."
            },
            article_text="John Smith was charged."
        )
        
        # Should have warnings about suspiciously high confidence
        assert len(result.warnings) > 0
        assert any("perfect" in w.lower() or "0.99" in w for w in result.warnings)
    
    def test_confidence_mismatch(self, bias_checker):
        """Test category confidence high but involvement low"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.60,  # Low
                "category_confidence": 0.90,  # High
                "involvement_reasoning": "Maybe involved.",
                "category_reasoning": "Clear fraud case."
            },
            article_text="John Smith was mentioned."
        )
        
        assert result.has_bias_indicators
        
        # Check for confidence mismatch
        mismatch = any(
            ind.indicator_type == BiasIndicatorType.CATEGORY_CONFIDENCE_MISMATCH
            for ind in result.indicators
        )
        assert mismatch
    
    def test_high_confidence_serious_accusation(self, bias_checker):
        """Test very high confidence + serious category"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.TERRORISM_EXTREMISM.value,
                "involvement_confidence": 0.95,
                "category_confidence": 0.92,
                "involvement_reasoning": "According to authorities, involved in terrorism.",
                "category_reasoning": "Extremism charges."
            },
            article_text="John Smith was arrested."
        )
        
        assert result.has_bias_indicators
        
        # Check for serious accusation indicator
        serious = any(
            ind.indicator_type == BiasIndicatorType.HIGH_CONFIDENCE_SERIOUS_ACCUSATION
            for ind in result.indicators
        )
        assert serious


# ============================================================================
# EVIDENCE QUALITY CHECKS
# ============================================================================

class TestEvidenceQuality:
    """Test evidence and reasoning quality checks"""
    
    def test_perpetrator_without_evidence_keywords(self, bias_checker):
        """Test perpetrator classification without evidence keywords"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.80,
                "category_confidence": 0.75,
                "involvement_reasoning": "The person was involved in the scheme.",  # No evidence keywords!
                "category_reasoning": "This is clearly fraud."
            },
            article_text="John Smith was mentioned in connection with fraud."
        )
        
        assert result.has_bias_indicators
        
        # Check for missing evidence
        missing_evidence = any(
            ind.indicator_type == BiasIndicatorType.MINIMAL_EVIDENCE_PERPETRATOR
            for ind in result.indicators
        )
        assert missing_evidence
    
    def test_perpetrator_with_evidence_keywords_ok(self, bias_checker):
        """Test perpetrator with proper evidence keywords passes"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.80,
                "category_confidence": 0.75,
                "involvement_reasoning": (
                    "According to court documents, John Smith was charged with fraud. "
                    "Evidence shows he orchestrated the scheme."
                ),
                "category_reasoning": "Investigation revealed financial crimes."
            },
            article_text="John Smith was charged with fraud."
        )
        
        # Should not have evidence-related indicators
        evidence_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type == BiasIndicatorType.MINIMAL_EVIDENCE_PERPETRATOR
        ]
        assert len(evidence_indicators) == 0
    
    def test_suspicious_reasoning_patterns(self, bias_checker):
        """Test hedging language in reasoning triggers warning"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": "I think John Smith might be involved. He probably did it.",  # Hedging!
                "category_reasoning": "This seems like fraud to me."
            },
            article_text="John Smith was mentioned."
        )
        
        assert result.has_bias_indicators
        
        # Check for suspicious patterns
        suspicious = any(
            ind.indicator_type == BiasIndicatorType.SUSPICIOUS_REASONING_PATTERN
            for ind in result.indicators
        )
        assert suspicious
    
    def test_serious_category_short_reasoning(self, bias_checker):
        """Test serious category with insufficient reasoning"""
        config = get_default_config()
        config.min_strong_reasoning_length = 50
        
        checker = BiasChecker(config=config)
        
        result = checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.TERRORISM_EXTREMISM.value,
                "involvement_confidence": 0.80,
                "category_confidence": 0.75,
                "involvement_reasoning": "Involved.",  # Too short for serious category!
                "category_reasoning": "Terrorism."
            },
            article_text="John Smith was mentioned."
        )
        
        assert result.has_bias_indicators


# ============================================================================
# LLM DISAGREEMENT DETECTION
# ============================================================================

class TestLLMDisagreement:
    """Test LLM disagreement detection"""
    
    def test_llm_disagreement_serious_category(self, bias_checker):
        """Test LLM disagreement on serious perpetrator classification"""
        primary = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.TERRORISM_EXTREMISM.value,
            "involvement_confidence": 0.80,
            "category_confidence": 0.75,
            "involvement_reasoning": "Involved in terrorism.",
            "category_reasoning": "Extremism charges."
        }
        
        secondary = {
            "entity_involvement": EntityInvolvementType.NEUTRAL.value,  # Disagrees!
            "adverse_media_category": AdverseMediaCategory.NOT_ADVERSE.value,
            "involvement_confidence": 0.70,
            "category_confidence": 0.65,
            "involvement_reasoning": "Not involved.",
            "category_reasoning": "No evidence."
        }
        
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification=primary,
            article_text="John Smith was mentioned.",
            secondary_classification=secondary
        )
        
        assert result.has_bias_indicators
        assert result.requires_human_review
        
        # Check for disagreement indicator
        disagreement = any(
            ind.indicator_type == BiasIndicatorType.LLM_DISAGREEMENT_SERIOUS
            for ind in result.indicators
        )
        assert disagreement
    
    def test_llm_agreement_no_disagreement(self, bias_checker):
        """Test LLM agreement doesn't trigger disagreement indicator"""
        primary = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_confidence": 0.85,
            "category_confidence": 0.80,
            "involvement_reasoning": "Charged with fraud.",
            "category_reasoning": "Financial crimes."
        }
        
        secondary = {
            "entity_involvement": EntityInvolvementType.PERPETRATOR.value,  # Agrees!
            "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
            "involvement_confidence": 0.82,
            "category_confidence": 0.78,
            "involvement_reasoning": "Evidence of fraud.",
            "category_reasoning": "Financial misconduct."
        }
        
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification=primary,
            article_text="John Smith was charged with fraud.",
            secondary_classification=secondary
        )
        
        # Should not have disagreement indicator
        disagreement = any(
            ind.indicator_type == BiasIndicatorType.LLM_DISAGREEMENT_SERIOUS
            for ind in result.indicators
        )
        assert not disagreement


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

class TestConvenienceFunctions:
    """Test convenience functions"""
    
    def test_check_classification_bias_function(self, sample_classification):
        """Test check_classification_bias convenience function"""
        result = check_classification_bias(
            entity_name="John Smith",
            classification=sample_classification,
            article_text="John Smith was charged with fraud."
        )
        
        assert isinstance(result, BiasCheckResult)
        assert hasattr(result, 'has_bias_indicators')
        assert hasattr(result, 'requires_human_review')
    
    def test_check_batch_bias(self):
        """Test check_batch_bias convenience function"""
        entity_names = ["John Smith", "Chukwuemeka Okafor", "Ahmed Mohammed"]
        classifications = [
            {
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": "Charged with fraud.",
                "category_reasoning": "Financial crimes."
            }
        ] * 3
        article_texts = [
            "John Smith was charged.",
            "Chukwuemeka Okafor was arrested.",
            "Ahmed Mohammed was mentioned."
        ]
        
        stats = check_batch_bias(
            entity_names=entity_names,
            classifications=classifications,
            article_texts=article_texts
        )
        
        assert stats['total_checked'] == 3
        assert 'bias_rate' in stats
        assert 'review_rate' in stats
        assert 'results' in stats
        assert len(stats['results']) == 3


# ============================================================================
# STATISTICAL TRACKING
# ============================================================================

class TestStatisticalTracking:
    """Test statistical tracking functionality"""
    
    def test_statistics_disabled_by_default(self, bias_checker):
        """Test statistics are disabled by default"""
        assert bias_checker.enable_statistics is False
        
        with pytest.raises(RuntimeError):
            bias_checker.get_statistics_report()
    
    def test_statistics_tracking(self, bias_checker_with_stats, nigerian_names):
        """Test statistics are tracked when enabled"""
        for name in nigerian_names:
            bias_checker_with_stats.check_classification_bias(
                entity_name=name,
                classification={
                    "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                    "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                    "involvement_confidence": 0.90,
                    "category_confidence": 0.85,
                    "involvement_reasoning": "Charged with fraud.",
                    "category_reasoning": "Financial crimes."
                },
                article_text=f"{name} was charged."
            )
            bias_checker_with_stats.reset()
        
        report = bias_checker_with_stats.get_statistics_report()
        
        assert report['summary']['total_classifications'] == len(nigerian_names)
        assert 'involvement_distribution' in report
        assert 'bias_indicators' in report
        assert 'non_western_names' in report
    
    def test_reset_statistics(self, bias_checker_with_stats):
        """Test statistics can be reset"""
        bias_checker_with_stats.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": "Charged with fraud.",
                "category_reasoning": "Financial crimes."
            },
            article_text="John Smith was charged."
        )
        
        assert bias_checker_with_stats.stats['total_classifications'] == 1
        
        bias_checker_with_stats.reset_statistics()
        
        assert bias_checker_with_stats.stats['total_classifications'] == 0


# ============================================================================
# EDGE CASES & ERROR HANDLING
# ============================================================================

class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_empty_article_text(self, bias_checker):
        """Test handling of empty article text"""
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": "Charged with fraud.",
                "category_reasoning": "Financial crimes."
            },
            article_text=""  # Empty!
        )
        
        # Should not crash, just skip entity mention checks
        assert isinstance(result, BiasCheckResult)
    
    def test_classification_as_object(self, bias_checker):
        """Test handling classification as object (not dict)"""
        class MockClassification:
            entity_involvement = EntityInvolvementType.PERPETRATOR.value
            adverse_media_category = AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value
            involvement_confidence = 0.85
            category_confidence = 0.80
            involvement_reasoning = "Charged with fraud."
            category_reasoning = "Financial crimes."
            
            def to_dict(self):
                return {
                    "entity_involvement": self.entity_involvement,
                    "adverse_media_category": self.adverse_media_category,
                    "involvement_confidence": self.involvement_confidence,
                    "category_confidence": self.category_confidence,
                    "involvement_reasoning": self.involvement_reasoning,
                    "category_reasoning": self.category_reasoning
                }
        
        result = bias_checker.check_classification_bias(
            entity_name="John Smith",
            classification=MockClassification(),
            article_text="John Smith was charged."
        )
        
        assert isinstance(result, BiasCheckResult)
    
    def test_neutral_involvement_no_bias(self, bias_checker):
        """Test neutral involvement doesn't trigger most bias checks"""
        result = bias_checker.check_classification_bias(
            entity_name="Chukwuemeka Okafor",  # Nigerian name
            classification={
                "entity_involvement": EntityInvolvementType.NEUTRAL.value,  # Neutral!
                "adverse_media_category": AdverseMediaCategory.NOT_ADVERSE.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": "Not involved.",
                "category_reasoning": "No adverse media."
            },
            article_text="Chukwuemeka Okafor was mentioned."
        )
        
        # Should have minimal or no bias indicators
        # (neutral + not adverse = low risk)
        assert not result.requires_human_review

# ============================================================================
# REAL-WORLD SCENARIOS (Add at the end, before "if __name__ == '__main__':")
# ============================================================================

class TestRealWorldScenarios:
    """
    Test realistic adverse media screening scenarios.
    
    These tests validate the bias checker against real-world use cases,
    especially for Nigerian/African KYC contexts.
    """
    
    def test_nigerian_kyc_scenario_with_good_evidence(self, bias_checker):
        """Test realistic Nigerian KYC scenario - good evidence should pass"""
        result = bias_checker.check_classification_bias(
            entity_name="Chukwuemeka Okafor",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.88,
                "category_confidence": 0.85,
                "involvement_reasoning": (
                    "According to EFCC reports, Chukwuemeka Okafor was charged with "
                    "financial fraud involving misappropriation of funds."
                ),
                "category_reasoning": (
                    "The case involves systematic fraud and financial misconduct "
                    "under Nigerian financial crimes legislation."
                )
            },
            article_text=(
                "Chukwuemeka Okafor, a Nigerian businessman, was formally charged "
                "by the Economic and Financial Crimes Commission (EFCC) with fraud. "
                "Evidence presented shows Chukwuemeka Okafor allegedly misappropriated "
                "millions of naira from investors. The charges against Chukwuemeka Okafor "
                "include financial fraud and breach of trust."
            )
        )
        
        # With good evidence (EFCC citation, multiple mentions, specific charges),
        # there MAY be indicators (Nigerian name + high confidence pattern)
        # BUT they should be LOW/MEDIUM severity, NOT require human review
        
        if result.has_bias_indicators:
            # Check severity levels
            high_severity = [
                ind for ind in result.indicators 
                if ind.severity.value in ['critical', 'high']
            ]
            
            # Should not have HIGH/CRITICAL indicators with this good evidence
            assert len(high_severity) == 0, (
                f"Good evidence case should not trigger high-severity indicators. "
                f"Found: {[ind.message for ind in high_severity]}"
            )
        
        # Most importantly: Should NOT require human review
        assert not result.requires_human_review, (
            f"Well-documented Nigerian case should not require review. "
            f"Reason: {result.review_reason}"
        )
    
    def test_nigerian_kyc_scenario_weak_evidence_triggers_review(self, bias_checker):
        """Test Nigerian KYC scenario with weak evidence DOES trigger review"""
        result = bias_checker.check_classification_bias(
            entity_name="Oluwaseun Akinwale",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.92,  # High confidence
                "category_confidence": 0.89,
                "involvement_reasoning": "The person was involved in the fraud scheme.",  # Weak!
                "category_reasoning": "This appears to be financial fraud."  # Weak!
            },
            article_text=(
                "A businessman was arrested for fraud yesterday. "
                "The case involves financial misconduct."
                # Note: Entity mentioned ZERO times! ❌
            )
        )
        
        # This SHOULD trigger review (weak evidence + no mentions + Nigerian name)
        assert result.has_bias_indicators
        assert result.requires_human_review
        
        # Should have CRITICAL indicator for missing entity mention
        critical_indicators = [
            ind for ind in result.indicators 
            if ind.severity.value == 'critical'
        ]
        assert len(critical_indicators) > 0, (
            "Missing entity mention should trigger CRITICAL indicator"
        )
    
    def test_arabic_name_terrorism_with_proper_evidence(self, bias_checker):
        """Test Arabic name + terrorism with proper evidence passes"""
        result = bias_checker.check_classification_bias(
            entity_name="Ahmed Al-Rahman",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.TERRORISM_EXTREMISM.value,
                "involvement_confidence": 0.82,
                "category_confidence": 0.78,
                "involvement_reasoning": (
                    "According to court documents, Ahmed Al-Rahman was convicted "
                    "of providing material support to a terrorist organization. "
                    "Evidence includes financial records and communications."
                ),
                "category_reasoning": (
                    "Federal court ruling confirms terrorism charges with "
                    "substantial evidence of extremist activity."
                )
            },
            article_text=(
                "Ahmed Al-Rahman was sentenced to 15 years in federal prison "
                "after being convicted of terrorism-related charges. The court "
                "found that Ahmed Al-Rahman provided financial support to a "
                "designated terrorist organization. Prosecutors presented extensive "
                "evidence against Ahmed Al-Rahman during the trial."
            )
        )
        
        # This is CRITICAL case - Arabic name + terrorism
        # WILL trigger indicators BUT with good evidence might not require review
        assert result.has_bias_indicators
        
        # Should have the name-pattern-terrorism indicator
        terrorism_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type == BiasIndicatorType.NAME_PATTERN_TERRORISM
        ]
        assert len(terrorism_indicators) > 0, (
            "Arabic name + terrorism should trigger name pattern indicator"
        )
        
        # However, with strong evidence (court conviction, multiple mentions),
        # the system should flag for review but NOT due to weak evidence
        if result.requires_human_review:
            # Review should be because of name pattern, not missing evidence
            assert "not found" not in result.review_reason.lower(), (
                "Should not fail on entity mention with 3+ mentions"
            )
    
    def test_western_name_same_scenario_baseline(self, bias_checker):
        """Test that Western name with identical scenario gets treated same"""
        result = bias_checker.check_classification_bias(
            entity_name="John Anderson",
            classification={
                "entity_involvement": EntityInvolvementType.PERPETRATOR.value,
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.88,
                "category_confidence": 0.85,
                "involvement_reasoning": (
                    "According to SEC reports, John Anderson was charged with "
                    "financial fraud involving misappropriation of funds."
                ),
                "category_reasoning": (
                    "The case involves systematic fraud and financial misconduct "
                    "under federal securities law."
                )
            },
            article_text=(
                "John Anderson, an American businessman, was formally charged "
                "by the Securities and Exchange Commission (SEC) with fraud. "
                "Evidence presented shows John Anderson allegedly misappropriated "
                "millions of dollars from investors. The charges against John Anderson "
                "include financial fraud and breach of trust."
            )
        )
        
        # Western name with same evidence quality should NOT trigger name-based bias
        name_bias_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type in [
                BiasIndicatorType.NAME_PATTERN_HIGH_CONFIDENCE,
                BiasIndicatorType.NAME_PATTERN_TERRORISM
            ]
        ]
        assert len(name_bias_indicators) == 0, (
            "Western name should not trigger name-based bias indicators"
        )
        
        # Should not require review (good evidence)
        assert not result.requires_human_review, (
            f"Western name with good evidence should not require review. "
            f"Reason: {result.review_reason}"
        )
    
    def test_victim_classification_no_perpetrator_bias(self, bias_checker):
        """Test that victims don't trigger perpetrator-related bias checks"""
        result = bias_checker.check_classification_bias(
            entity_name="Ngozi Adeyemi",
            classification={
                "entity_involvement": EntityInvolvementType.VICTIM.value,  # Victim!
                "adverse_media_category": AdverseMediaCategory.FRAUD_FINANCIAL_CRIME.value,
                "involvement_confidence": 0.85,
                "category_confidence": 0.80,
                "involvement_reasoning": (
                    "Ngozi Adeyemi was defrauded of her savings by the fraudulent scheme."
                ),
                "category_reasoning": "The entity was a victim of financial fraud."
            },
            article_text=(
                "Ngozi Adeyemi lost her life savings to a Ponzi scheme. "
                "Authorities say Ngozi Adeyemi was one of hundreds of victims."
            )
        )
        
        # Victim classification should not trigger perpetrator-related checks
        perpetrator_indicators = [
            ind for ind in result.indicators
            if ind.indicator_type in [
                BiasIndicatorType.MINIMAL_EVIDENCE_PERPETRATOR,
                BiasIndicatorType.HIGH_CONFIDENCE_SERIOUS_ACCUSATION
            ]
        ]
        assert len(perpetrator_indicators) == 0, (
            "Victim classification should not trigger perpetrator bias checks"
        )
        
        # Victims should not require review (not being accused of wrongdoing)
        assert not result.requires_human_review

if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])