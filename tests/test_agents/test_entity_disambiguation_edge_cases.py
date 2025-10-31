import pytest
from unittest.mock import patch, MagicMock
from agents.entity_disambiguation.agent import EntityDisambiguationAgent
from config.settings import EntityDisambiguationAgentConfig
from core.state import AdverseMediaState, ProcessingStatus

def setup_dspy_mock(mock_dspy, roles=None, orgs=None, locs=None, aliases=None, additional=None):
    """Helper to properly configure DSPy mocks with correct structure"""
    import json
    
    mock_chain = MagicMock()
    prediction = MagicMock()
    
    # Set defaults
    prediction.roles = json.dumps(roles or [])
    prediction.organizations = json.dumps(orgs or [])
    prediction.locations = json.dumps(locs or [])
    prediction.aliases = json.dumps(aliases or [])
    prediction.additional_context = json.dumps(additional or {})
    
    mock_chain.return_value = prediction
    mock_dspy.return_value = mock_chain
    
    return mock_chain, prediction


@patch("agents.entity_disambiguation.agent.dspy.ChainOfThought")
def test_extreme_high_confidence_threshold(
    mock_dspy,
    sample_state_dict,
    realistic_search_results,
    mock_tavily_service,
    mock_embedding_service,
    mock_ner_service,
    mock_llm_service,
    mock_logger_service
):
    """Test behavior with unreasonably high confidence threshold (0.95)"""
    # Arrange - Set extremely high confidence threshold
    config = EntityDisambiguationAgentConfig()
    config.confidence_threshold = 0.95
    config.review_threshold = 0.98
    
    # Use helper to setup DSPy mock - MUCH CLEANER!
    mock_chain, prediction = setup_dspy_mock(
        mock_dspy,
        roles=["CEO", "Software Engineer"],
        orgs=["TechCorp"],
        locs=["Lagos", "Nigeria"],
        aliases=["JS"],
        additional={"education": ["MBA"]}
    )
    mock_chain.__name__ = "ChainOfThought"  # Fix __name__ error
    
    state = AdverseMediaState.from_dict(sample_state_dict)
    state.user_input = "John Smith is a software engineer at TechCorp in Lagos"
    state.start_agent = MagicMock()
    state.complete_agent = MagicMock()
    state.set_review_required = MagicMock()
    state.fail_agent = MagicMock()
    state.agent_results = {}
    
    # Mock services to return decent results (but not extreme)
    mock_tavily_service.search.return_value = realistic_search_results
    mock_embedding_service.max_similarity_with_list.return_value = 0.7
    mock_embedding_service.similarity.return_value = 0.75
    
    # FIXED: Mock NER service to return proper objects
    person_entity = MagicMock()
    person_entity.text = 'John Smith'
    person_entity.label = 'PERSON'
    person_entity.confidence = 0.99
    
    org_entity = MagicMock()
    org_entity.text = 'TechCorp'
    org_entity.label = 'ORG'
    org_entity.confidence = 0.95
    
    loc_entity = MagicMock()
    loc_entity.text = 'Lagos'
    loc_entity.label = 'LOC'
    loc_entity.confidence = 0.90
    
    mock_ner_service.extract_entities.return_value = [person_entity, org_entity, loc_entity]
    
    agent = EntityDisambiguationAgent(
        config=config,
        logger=mock_logger_service,
        llm_service=mock_llm_service,
        tavily_service=mock_tavily_service,
        embedding_service=mock_embedding_service,
        ner_service=mock_ner_service
    )
    
    # Act
    result = agent._run_implementation(state)
    
    # Assert
    assert state.set_review_required.called, "Should trigger review with extreme high thresholds"
    assert result.disambiguation_confidence < config.confidence_threshold, "Confidence should be below extreme threshold"
    assert result.disambiguation_result.status in ["needs_review", "needs_context"], "Should require review or context"
    
    review_call_args = state.set_review_required.call_args
    assert "confidence" in review_call_args[0][0].lower() or "threshold" in review_call_args[0][0].lower()

@patch("agents.entity_disambiguation.agent.dspy.ChainOfThought")
def test_extreme_low_confidence_threshold(
    mock_dspy,
    sample_state_dict,
    mock_tavily_service,
    mock_embedding_service,
    mock_ner_service,
    mock_llm_service,
    mock_logger_service
):
    """Test behavior with unreasonably low confidence threshold (0.1)"""
    config = EntityDisambiguationAgentConfig()
    config.confidence_threshold = 0.1
    config.review_threshold = 0.15
    
    # Mock DSPy
    mock_chain = MagicMock()
    prediction = MagicMock()
    prediction.roles = '[]'
    prediction.organizations = '[]'
    prediction.locations = '[]'
    prediction.aliases = '[]'
    prediction.additional_context = '{}'
    mock_chain.return_value = prediction
    mock_dspy.return_value = mock_chain
    
    # Mock search results (need to pass quality threshold)
    poor_results = [{
        "title": "John Smith - Profile",
        "url": "https://linkedin.com/in/john-smith",
        "content": "John Smith basic profile information.",
        "score": 0.3,
        "published_date": "2024-01-01"
    }]
    
    state = AdverseMediaState.from_dict(sample_state_dict)
    state.user_input = "John Smith"
    state.start_agent = MagicMock()
    state.complete_agent = MagicMock()
    state.set_review_required = MagicMock()
    state.fail_agent = MagicMock()
    state.agent_results = {}
    
    mock_tavily_service.search.return_value = poor_results
    mock_embedding_service.max_similarity_with_list.return_value = 0.15
    mock_embedding_service.similarity.return_value = 0.2
    
    agent = EntityDisambiguationAgent(
        config=config,
        logger=mock_logger_service,
        llm_service=mock_llm_service,
        tavily_service=mock_tavily_service,
        embedding_service=mock_embedding_service,
        ner_service=mock_ner_service
    )
    
    # ✅ KEY: Mock scoring for deterministic results
    def mock_score_candidates(candidates, context, entity_name, user_context):
        if candidates:
            candidates[0].confidence_score = 0.12  # Just above 0.1
            for candidate in candidates[1:]:
                candidate.confidence_score = 0.05
        return candidates
    
    agent._score_candidates_simplified = mock_score_candidates
    
    # Act
    result = agent._run_implementation(state)
    
    # Assert
    assert result.resolved_entity is not None, \
        "Should resolve entity with low threshold"
    assert result.disambiguation_confidence >= config.confidence_threshold, \
        f"Expected >= 0.1, got {result.disambiguation_confidence}"
    assert result.disambiguation_result.status == "resolved", \
        f"Expected 'resolved', got '{result.disambiguation_result.status}'"

@patch("agents.entity_disambiguation.agent.dspy.ChainOfThought")
def test_inverted_threshold_configuration(
    mock_dspy,
    sample_state_dict,
    realistic_search_results,
    mock_tavily_service,
    mock_embedding_service,
    mock_ner_service,
    mock_llm_service,
    mock_logger_service
):
    """Test invalid configuration where confidence_threshold > review_threshold"""
    # Arrange - Set invalid threshold configuration
    config = EntityDisambiguationAgentConfig()
    config.confidence_threshold = 0.8   # Higher than review threshold
    config.review_threshold = 0.7       # Lower than confidence threshold (invalid)
    
    mock_chain = MagicMock()
    prediction = MagicMock()
    prediction.roles = '["Engineer"]'
    prediction.organizations = '["TechCorp"]'
    prediction.locations = '["Lagos"]'
    prediction.aliases = '[]'
    prediction.additional_context = '{}'
    mock_chain.return_value = prediction
    mock_dspy.return_value = mock_chain
    
    state = AdverseMediaState.from_dict(sample_state_dict)
    state.user_input = "John Smith works at TechCorp"
    state.start_agent = MagicMock()
    state.complete_agent = MagicMock()
    state.set_review_required = MagicMock()
    state.fail_agent = MagicMock()
    state.agent_results = {}
    
    mock_tavily_service.search.return_value = realistic_search_results
    mock_embedding_service.max_similarity_with_list.return_value = 0.75  # Right between thresholds
    mock_embedding_service.similarity.return_value = 0.75
    
    agent = EntityDisambiguationAgent(
        config=config,
        logger=mock_logger_service,
        llm_service=mock_llm_service,
        tavily_service=mock_tavily_service,
        embedding_service=mock_embedding_service,
        ner_service=mock_ner_service
    )
    
    # Act
    result = agent._run_implementation(state)
    
    # Assert - Should handle invalid configuration gracefully
    # The agent should still work, but decision logic might be unpredictable
    # FIXED: Check state.status instead of result.status
    assert state.status in [ProcessingStatus.IN_PROGRESS, ProcessingStatus.NEEDS_REVIEW, ProcessingStatus.COMPLETED], \
        "Should maintain valid processing status"
    assert result.disambiguation_result is not None, "Should produce a disambiguation result"
    
    # With confidence at 0.75, it's above review_threshold (0.7) but below confidence_threshold (0.8)
    # This creates an ambiguous situation that the agent should handle


@patch("agents.entity_disambiguation.agent.dspy.ChainOfThought")
def test_zero_max_candidates_configuration(
    mock_dspy,
    sample_state_dict,
    mock_tavily_service,
    mock_embedding_service,
    mock_ner_service,
    mock_llm_service,
    mock_logger_service
):
    """Test behavior with max_candidates set to 0"""
    # Arrange
    config = EntityDisambiguationAgentConfig()
    config.max_candidates = 0  # No candidates allowed
    config.confidence_threshold = 0.7
    
    mock_chain = MagicMock()
    prediction = MagicMock()
    prediction.roles = '["CEO"]'
    prediction.organizations = '["TechCorp"]'
    prediction.locations = '["Lagos"]'
    prediction.aliases = '[]'
    prediction.additional_context = '{}'
    mock_chain.return_value = prediction
    mock_dspy.return_value = mock_chain
    
    state = AdverseMediaState.from_dict(sample_state_dict)
    state.user_input = "John Smith CEO of TechCorp"
    state.start_agent = MagicMock()
    state.complete_agent = MagicMock()
    state.set_review_required = MagicMock()
    state.fail_agent = MagicMock()
    state.agent_results = {}
    
    # Mock good search results (but they'll be limited by max_candidates)
    mock_tavily_service.search.return_value = [
        {
            "title": "John Smith - CEO of TechCorp",
            "url": "https://linkedin.com/in/john-smith-ceo",
            "content": "John Smith is the CEO of TechCorp, a tech company in Lagos.",
            "score": 0.9,
            "published_date": "2024-01-15"
        }
    ]
    
    agent = EntityDisambiguationAgent(
        config=config,
        logger=mock_logger_service,
        llm_service=mock_llm_service,
        tavily_service=mock_tavily_service,
        embedding_service=mock_embedding_service,
        ner_service=mock_ner_service
    )
    
    # Act
    result = agent._run_implementation(state)
    
    # Assert - Should handle zero candidates gracefully
    assert result.disambiguation_result.status == "no_matches", "Should return no_matches with zero max_candidates"
    assert len(result.all_candidates) == 0, "Should have no candidates"
    assert state.complete_agent.called, "Should complete despite no candidates"


@patch("agents.entity_disambiguation.agent.dspy.ChainOfThought")
def test_extreme_max_candidates_configuration(
    mock_dspy,
    sample_state_dict,
    mock_tavily_service,
    mock_embedding_service,
    mock_ner_service,
    mock_llm_service,
    mock_logger_service
):
    """Test behavior with unreasonably high max_candidates (1000)"""
    # Arrange
    config = EntityDisambiguationAgentConfig()
    config.max_candidates = 1000  # Unreasonably high
    config.confidence_threshold = 0.7
    
    mock_chain = MagicMock()
    prediction = MagicMock()
    prediction.roles = '["Developer"]'
    prediction.organizations = '["Google"]'
    prediction.locations = '["California"]'
    prediction.aliases = '[]'
    prediction.additional_context = '{}'
    mock_chain.return_value = prediction
    mock_dspy.return_value = mock_chain
    
    # Create many search results to test the limit
    many_results = []
    for i in range(50):  # Create 50 results (more than reasonable)
        many_results.append({
            "title": f"John Smith Profile {i}",
            "url": f"https://site{i}.com/john-smith",
            "content": f"John Smith number {i} is a developer.",
            "score": 0.8 - (i * 0.01),  # Decreasing scores
            "published_date": "2024-01-15"
        })
    
    state = AdverseMediaState.from_dict(sample_state_dict)
    state.user_input = "John Smith is a developer at Google in California"
    state.start_agent = MagicMock()
    state.complete_agent = MagicMock()
    state.set_review_required = MagicMock()
    state.fail_agent = MagicMock()
    state.agent_results = {}
    
    mock_tavily_service.search.return_value = many_results
    mock_embedding_service.max_similarity_with_list.return_value = 0.75
    mock_embedding_service.similarity.return_value = 0.75
    
    agent = EntityDisambiguationAgent(
        config=config,
        logger=mock_logger_service,
        llm_service=mock_llm_service,
        tavily_service=mock_tavily_service,
        embedding_service=mock_embedding_service,
        ner_service=mock_ner_service
    )
    
    # Act
    result = agent._run_implementation(state)
    
    # Assert - Should handle many candidates without crashing
    assert result.disambiguation_result is not None, "Should handle many candidates"
    assert len(result.all_candidates) > 10, "Should process multiple candidates"
    # Agent should still function normally, just with more candidates to process
    # FIXED: Check state.status instead of result.status
    assert state.status in [ProcessingStatus.IN_PROGRESS, ProcessingStatus.COMPLETED, ProcessingStatus.NEEDS_REVIEW], \
        "Should maintain valid processing status"


@patch("agents.entity_disambiguation.agent.dspy.ChainOfThought")
def test_threshold_boundary_conditions(
    mock_dspy,
    sample_state_dict,
    realistic_search_results,
    mock_tavily_service,
    mock_embedding_service,
    mock_ner_service,
    mock_llm_service,
    mock_logger_service
):
    """Test behavior exactly at threshold boundaries"""
    config = EntityDisambiguationAgentConfig()
    config.confidence_threshold = 0.75
    config.review_threshold = 0.85
    
    # Mock DSPy context extraction
    mock_chain = MagicMock()
    prediction = MagicMock()
    prediction.roles = '["Manager"]'
    prediction.organizations = '["Company"]'
    prediction.locations = '["City"]'
    prediction.aliases = '[]'
    prediction.additional_context = '{}'
    mock_chain.return_value = prediction
    mock_dspy.return_value = mock_chain
    
    state = AdverseMediaState.from_dict(sample_state_dict)
    state.user_input = "John Smith is a manager at Company in City"
    state.start_agent = MagicMock()
    state.complete_agent = MagicMock()
    state.set_review_required = MagicMock()
    state.fail_agent = MagicMock()
    state.agent_results = {}
    
    # Basic mocks
    mock_tavily_service.search.return_value = realistic_search_results
    mock_embedding_service.max_similarity_with_list.return_value = 0.75
    mock_embedding_service.similarity.return_value = 0.75
    
    agent = EntityDisambiguationAgent(
        config=config,
        logger=mock_logger_service,
        llm_service=mock_llm_service,
        tavily_service=mock_tavily_service,
        embedding_service=mock_embedding_service,
        ner_service=mock_ner_service
    )
    
    # ✅ FIX: Mock scoring so ONLY the first candidate is at threshold
    def mock_score_candidates(candidates, context, entity_name, user_context):
        """Mock scoring that returns exactly 0.75 for first candidate, lower for others"""
        if candidates:
            candidates[0].confidence_score = 0.75  # At threshold
            # Give other candidates lower scores to avoid "multiple matches" scenario
            for i, candidate in enumerate(candidates[1:], start=1):
                candidate.confidence_score = 0.60  # Below threshold
        return candidates
    
    agent._score_candidates_simplified = mock_score_candidates
    
    # Act
    result = agent._run_implementation(state)
    
    # Assert - At exactly the threshold, should resolve (>= threshold logic)
    assert result.disambiguation_confidence == 0.75, \
        f"Expected exactly 0.75, got {result.disambiguation_confidence}"
    
    # Should resolve since only one candidate meets threshold
    assert result.disambiguation_result.status == "resolved", \
        f"Expected 'resolved', got '{result.disambiguation_result.status}'"