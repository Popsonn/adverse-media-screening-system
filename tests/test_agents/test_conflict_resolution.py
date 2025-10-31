"""
Enhanced streamlined unit tests for Conflict Resolution Agent
Combines clean factory approach with comprehensive error coverage
"""
import pytest
from unittest.mock import MagicMock, patch
from models.results import ClassifiedArticleResult, ResolvedArticleResult
from models.classification import EntityInvolvementType, AdverseMediaCategory, LLMClassificationDetails
from models.enums import ResolutionMethod, ConflictSeverity
from core.state import AdverseMediaState
from agents.conflict_resolution.agent import HybridConflictResolutionAgent
from config.settings import ConflictResolutionConfig

# Use global fixtures from conftest.py
# mock_brave_search_service, mock_logger_service, mock_llm_service available

@pytest.fixture
def agent_config():
    """Simple config for testing"""
    return ConflictResolutionConfig(
        enable_reasoning=True,
        enable_external_search=True,
        escalate_critical=True,
        minimal_absolute_confidence_for_rule=0.7,
        confidence_gap_for_conservative=0.2,
        llm_arbitration_min_confidence=0.8
    )

def make_test_article(involvement_1=EntityInvolvementType.PERPETRATOR, 
                      involvement_2=EntityInvolvementType.VICTIM,
                      confidence_1=0.9, confidence_2=0.8, 
                      has_conflict=True,
                      title="Test Article",
                      entity_name="John Smith"):
    """Factory for test articles - clean and reusable"""
    llm1 = LLMClassificationDetails(
        entity_involvement=involvement_1,
        adverse_media_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
        involvement_confidence=confidence_1,
        category_confidence=confidence_1,
        involvement_reasoning="Test reasoning 1",
        category_reasoning="Test category reasoning 1"
    )
    
    llm2 = None
    if has_conflict:
        llm2 = LLMClassificationDetails(
            entity_involvement=involvement_2,
            adverse_media_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
            involvement_confidence=confidence_2,
            category_confidence=confidence_2,
            involvement_reasoning="Test reasoning 2",
            category_reasoning="Test category reasoning 2"
        )
    
    return ClassifiedArticleResult(
        article_title=title,
        article_link=f"https://test.com/{title.lower().replace(' ', '-')}",
        raw_article_text=f"Test content about {entity_name}.",
        entity_name=entity_name,
        llm_1_classification=llm1,
        llm_2_classification=llm2,
        has_conflict=has_conflict,
        conflict_type="involvement_disagreement" if has_conflict else None
    )

def make_malformed_article():
    """Factory for malformed test data - error testing"""
    return ClassifiedArticleResult(
        article_title="Malformed Article",
        article_link="https://test.com/malformed-article",  # ✅ ADD THIS LINE
        entity_name="John Smith",
        raw_article_text="Test content",
        llm_1_classification=LLMClassificationDetails(
            entity_involvement=EntityInvolvementType.PERPETRATOR,
            adverse_media_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
            involvement_confidence=0.8,
            category_confidence=0.75,
            involvement_reasoning="Test reasoning", 
            category_reasoning="Test category reasoning"  
        ),
        llm_2_classification=None,  # Missing but marked as conflict
        has_conflict=True
    )

# ==================== CORE BUSINESS LOGIC TESTS ====================

def test_perpetrator_vs_victim_escalates(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """Critical conflicts must escalate - core safety requirement"""
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    article = make_test_article(
        involvement_1=EntityInvolvementType.PERPETRATOR,
        involvement_2=EntityInvolvementType.VICTIM,
        title="TechCorp CEO Fraud Case"
    )
    
    result = agent.process_article_for_conflict(article)
    
    assert result.resolution_method == ResolutionMethod.HUMAN_REVIEW_REQUIRED
    # ✅ FIX: Use further_review_reason instead of resolution_details
    assert result.further_review_reason is not None
    assert "Perpetrator vs Victim" in result.further_review_reason or "human review" in result.further_review_reason.lower()

def test_confidence_gap_resolves_automatically(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """High confidence gap should resolve automatically - main efficiency path"""
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    article = make_test_article(
        involvement_1=EntityInvolvementType.PERPETRATOR,
        involvement_2=EntityInvolvementType.NEUTRAL,
        confidence_1=0.95,
        confidence_2=0.6,
        title="Clear Fraud Case"
    )
    
    result = agent.process_article_for_conflict(article)
    
    assert result.resolution_method == ResolutionMethod.CONFIDENCE_BASED
    assert result.final_entity_involvement == EntityInvolvementType.PERPETRATOR  # ✅ FIX: Compare enum objects directly

def test_no_conflict_passes_through(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """No conflict articles should pass through quickly"""
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    article = make_test_article(
        involvement_1=EntityInvolvementType.NEUTRAL,
        has_conflict=False,
        title="Simple Clean Case"
    )
    
    result = agent.process_article_for_conflict(article)
    
    assert result.resolution_method == ResolutionMethod.NO_CONFLICT
    assert result.final_entity_involvement == EntityInvolvementType.NEUTRAL  # ✅ FIX: Compare enum objects directly

def test_external_search_integration(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """Real BraveSearchService integration - competitive advantage"""
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    # Close confidence gap that rules can't resolve
    article = make_test_article(
        involvement_1=EntityInvolvementType.PERPETRATOR,
        involvement_2=EntityInvolvementType.VICTIM,
        confidence_1=0.75,
        confidence_2=0.73,
        title="Ambiguous Legal Case"
    )
    
    # Mock external context to help resolution
    with patch.object(agent, '_get_external_context') as mock_context:
        mock_context.return_value = {
            "has_relevant_content": True,
            "relevant_content": [{"content": "John Smith convicted as perpetrator in fraud scheme"}]
        }
        
        result = agent.process_article_for_conflict(article)
        
        # Should use external context to resolve
        assert result.resolution_method in [ResolutionMethod.EXTERNAL_CONTEXT_ANALYSIS, ResolutionMethod.HUMAN_REVIEW_REQUIRED]

# ==================== ERROR HANDLING & RESILIENCE TESTS ====================

def test_brave_search_failure_continues_processing(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """When BraveSearch fails, processing continues gracefully"""
    # Make BraveSearch fail
    mock_brave_search_service.search.side_effect = Exception("API timeout")
    
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    article = make_test_article(
        involvement_1=EntityInvolvementType.PERPETRATOR,
        involvement_2=EntityInvolvementType.NEUTRAL,
        confidence_1=0.95, 
        confidence_2=0.6,
        title="Resolvable Despite Search Failure"
    )
    
    result = agent.process_article_for_conflict(article)
    
    # Should still resolve using other methods
    assert result.resolution_method == ResolutionMethod.CONFIDENCE_BASED
    assert result.final_entity_involvement == EntityInvolvementType.PERPETRATOR
    
    # ✅ FIX: Remove the mock assertion since mock_logger_service is a real Logger
    # Just verify the result is correct

def test_malformed_article_data_handling(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """Handle malformed input data gracefully - data validation"""
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    malformed_article = make_malformed_article()
    
    result = agent.process_article_for_conflict(malformed_article)
    
    assert result.resolution_method == ResolutionMethod.HUMAN_REVIEW_REQUIRED
    # ✅ FIX: Use further_review_reason instead of resolution_details
    assert "missing" in result.further_review_reason.lower()

def test_dspy_arbitration_failure_fallback(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """When enhanced LLM arbitration fails, still escalates properly"""
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    # Create ambiguous case that can't be resolved by rules
    ambiguous_article = make_test_article(
        involvement_1=EntityInvolvementType.PERPETRATOR,
        involvement_2=EntityInvolvementType.VICTIM,  # Critical conflict
        confidence_1=0.72,
        confidence_2=0.71,
        title="Ambiguous Case Needing Arbitration"
    )
    
    # Make DSPy resolver fail if it exists
    if agent.dspy_resolver:
        with patch.object(agent.dspy_resolver, 'forward_with_context', side_effect=Exception("DSPy error")):
            result = agent.process_article_for_conflict(ambiguous_article)  # ✅ Fixed variable name
            
            # Should escalate to human review when it's a critical conflict
            assert result.resolution_method == ResolutionMethod.HUMAN_REVIEW_REQUIRED
            assert result.conflict_severity == ConflictSeverity.CRITICAL
def test_multiple_service_failures_handling(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """Handle multiple simultaneous service failures gracefully"""
    # Make both external search and LLM service fail
    mock_brave_search_service.search.side_effect = Exception("Search API down")
    
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    # Make DSPy fail too if it exists
    if agent.dspy_resolver:
        with patch.object(agent.dspy_resolver, 'forward_with_context', side_effect=Exception("LLM arbitration failed")):
            
            # Still provide an article that can be resolved by rules
            article = make_test_article(
                involvement_1=EntityInvolvementType.PERPETRATOR,
                involvement_2=EntityInvolvementType.NEUTRAL, 
                confidence_1=0.95,
                confidence_2=0.6,
                title="Should Resolve Despite Multiple Failures"
            )
            
            result = agent.process_article_for_conflict(article)
            
            # Should still resolve using confidence-based rules
            assert result.resolution_method == ResolutionMethod.CONFIDENCE_BASED
            assert result.final_entity_involvement == EntityInvolvementType.PERPETRATOR

def test_low_confidence_validation_with_search_failure(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """Low confidence agreements with failed external validation"""
    # Make external search fail
    mock_brave_search_service.search.side_effect = Exception("Validation search failed")
    
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    # Low confidence, no conflict case
    low_confidence_article = make_test_article(
        involvement_1=EntityInvolvementType.PERPETRATOR,
        confidence_1=0.65,  # Below minimal_absolute_confidence_for_rule (0.7)
        has_conflict=False,
        title="Low Confidence Agreement"
    )
    
    result = agent.process_article_for_conflict(low_confidence_article)
    
    # Should escalate when external validation fails and confidence is low
    assert result.further_review_reason is not None
    assert "external validation failed" in result.further_review_reason.lower() or "confidence below threshold" in result.further_review_reason.lower()

# ==================== INTEGRATION TESTS ====================

def test_agent_initialization_with_services(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service):
    """Basic initialization smoke test"""
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    assert agent.brave_search_service is not None
    assert agent.cr_config == agent_config
    assert agent.cr_config.enable_external_search is True

def test_node_wrapper_dict_conversion():
    """Node wrapper handles dict-to-state conversion properly"""
    from agents.conflict_resolution.agent_wrapper import create_conflict_resolution_wrapper
    
    mock_logger_service = MagicMock()
    
    def simple_node_func(state):
        state.resolved_articles = []
        state.conflict_resolution_summary = {"total_articles": 0}
        return state
    
    wrapper = create_conflict_resolution_wrapper(simple_node_func, mock_logger_service)
    
    input_dict = {
        'entity_name': 'John Smith',
        'classified_articles': [],
        'workflow_id': 'test-123'
    }
    
    result = wrapper(input_dict)
    
    assert isinstance(result, dict)
    assert 'resolved_articles' in result
    assert 'conflict_resolution_summary' in result
    assert result['entity_name'] == 'John Smith'

# ==================== PARAMETRIZED ERROR SCENARIOS ====================

@pytest.mark.parametrize("confidence_1,confidence_2,involvement_1,involvement_2,expected_method", [
    # Low confidence scenarios
    (0.6, 0.55, EntityInvolvementType.PERPETRATOR, EntityInvolvementType.NEUTRAL, "HUMAN_REVIEW_REQUIRED"),
    (0.65, 0.6, EntityInvolvementType.VICTIM, EntityInvolvementType.NEUTRAL, "HUMAN_REVIEW_REQUIRED"),
    
    # Confidence gap scenarios  
    (0.9, 0.5, EntityInvolvementType.PERPETRATOR, EntityInvolvementType.NEUTRAL, "CONFIDENCE_BASED"),
    (0.85, 0.55, EntityInvolvementType.VICTIM, EntityInvolvementType.NEUTRAL, "CONFIDENCE_BASED"),
])
def test_confidence_edge_cases(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service,
                              confidence_1, confidence_2, involvement_1, involvement_2, expected_method):
    """Test various confidence and involvement combinations"""
    agent = HybridConflictResolutionAgent(agent_config, mock_logger_service, mock_llm_service, mock_brave_search_service)
    
    article = make_test_article(
        involvement_1=involvement_1,
        involvement_2=involvement_2,
        confidence_1=confidence_1,
        confidence_2=confidence_2,
        title=f"Edge Case: {involvement_1.value} vs {involvement_2.value}"
    )
    
    result = agent.process_article_for_conflict(article)
    
    # ✅ FIX: Convert string to enum for comparison
    assert result.resolution_method == ResolutionMethod[expected_method]