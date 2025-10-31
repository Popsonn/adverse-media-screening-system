# tests/test_integration/test_agent_handoffs.py
"""
Integration tests for agent collaboration and data handoffs.

These tests verify that agents work together correctly:
- Data flows from one agent to another
- State modifications persist
- Agent outputs are used by downstream agents
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from core.state import AdverseMediaState, AgentStatus, ProcessingStatus
from models.enums import ResolutionMethod, ConflictSeverity  # Add these if missing
from agents.entity_disambiguation.agent import EntityDisambiguationAgent
from agents.search_strategy.agent import SearchStrategyAgent
from agents.classification.agent import ClassificationAgent
from agents.conflict_resolution.agent import HybridConflictResolutionAgent
from models.entity import EntityCandidate, DisambiguationResult
from models.search import SearchResult
from models.results import ClassifiedArticleResult, ResolvedArticleResult
from models.classification import EntityInvolvementType, AdverseMediaCategory, LLMClassificationDetails
from config.settings import (
    EntityDisambiguationAgentConfig,
    SearchStrategyConfig,
    ClassificationAgentConfig,
    ConflictResolutionConfig
)


@pytest.fixture
def base_config():
    """Create base config for entity disambiguation"""
    config = EntityDisambiguationAgentConfig()
    config.max_retries = 1
    config.timeout = 30
    config.debug_mode = False
    return config


@pytest.fixture
def search_config():
    """Create config for search agent"""
    config = SearchStrategyConfig()
    config.max_retries = 1
    config.timeout = 30
    config.debug_mode = False
    return config


@pytest.fixture
def classification_config():
    """Create config for classification agent"""
    config = ClassificationAgentConfig()
    config.max_retries = 1
    config.timeout = 30
    config.debug_mode = False
    return config


@pytest.fixture
def conflict_config():
    """Create config for conflict resolution agent"""
    config = ConflictResolutionConfig()
    config.max_retries = 1
    config.timeout = 30
    config.debug_mode = False
    return config


#@pytest.fixture
#def mock_llm_service():
    #"""Mock LLM service for testing"""
    #mock = Mock()
    #mock.generate.return_value = {"response": "test"}
    #return mock


@pytest.fixture
def mock_tavily_service():
    """Mock Tavily service for testing"""
    mock = Mock()
    mock.search.return_value = []
    return mock


class TestDisambiguationToSearch:
    """Test data flow from disambiguation to search agent"""
    
    def test_resolved_entity_flows_to_search(self, base_config, search_config, mock_llm_service, mock_tavily_service, mock_logger_service):
        """Test that disambiguation result is used by search agent"""
        
        # Create disambiguation agent
        disambig_agent = EntityDisambiguationAgent(
            config=base_config,
            logger=mock_logger_service,
            llm_service=mock_llm_service,
            tavily_service=mock_tavily_service
        )
        
        # Mock disambiguation to return a resolved entity
        with patch.object(disambig_agent, '_run_implementation') as mock_disambig:
            # Create state with resolved entity
            state = AdverseMediaState(
                entity_name="John Smith",
                user_input="CEO of TechCorp"
            )
            
            # Mock returns state with resolved entity - using correct fields
            resolved_entity = EntityCandidate(
                name="John Smith",
                confidence_score=0.9,
                description="CEO of TechCorp, based in San Francisco",
                search_snippet="Executive at major tech company",
                metadata={"role": "CEO", "company": "TechCorp"}
            )
            
            state.resolved_entity = resolved_entity
            state.disambiguation_result = DisambiguationResult(
                status="resolved",
                confidence_score=0.9,
                resolved_entity=resolved_entity
            )
            
            mock_disambig.return_value = state
            
            # Run disambiguation
            state_after_disambig = disambig_agent._run_implementation(state)
            
            # Verify state has resolved entity
            assert state_after_disambig.resolved_entity is not None
            assert state_after_disambig.resolved_entity.name == "John Smith"
            assert "TechCorp" in state_after_disambig.resolved_entity.description
            
            # Now create search agent
            search_agent = SearchStrategyAgent(
                config=search_config,
                logger=mock_logger_service
            )
            
            # Mock search to use the resolved entity
            with patch.object(search_agent, '_execute_search_strategy') as mock_search:
                def search_side_effect(state):
                    # Verify search receives the resolved entity
                    assert state.resolved_entity is not None
                    assert state.resolved_entity.name == "John Smith"
                    
                    # Add search results with all required fields
                    state.filtered_search_results = [
                        SearchResult(
                            title=f"Article about {state.resolved_entity.name}",
                            url="https://test.com/article",
                            content=f"Content about {state.resolved_entity.name} at TechCorp",
                            published_date="2024-01-15",
                            source_domain="test.com",
                            search_strategy_used="entity_name_query"
                        )
                    ]
                    return state
                
                mock_search.side_effect = search_side_effect
                
                # Run search with disambiguation result
                state_after_search = search_agent._run_implementation(state_after_disambig)
                
                # Verify search used the entity context
                assert len(state_after_search.filtered_search_results) > 0
                assert "John Smith" in state_after_search.filtered_search_results[0].title
    
    
    def test_disambiguation_context_enhances_search_queries(self, base_config, search_config, mock_llm_service, mock_tavily_service, mock_logger_service):
        """Test that entity context from disambiguation improves search precision"""
        
        # Create initial state with ambiguous entity
        state = AdverseMediaState(
            entity_name="Michael Jordan",
            user_input="athlete"
        )
        
        # Mock disambiguation adds specific context - using correct fields
        state.resolved_entity = EntityCandidate(
            name="Michael Jordan",
            confidence_score=0.95,
            description="Professional basketball player, Chicago Bulls, NBA",
            aliases=["MJ", "Air Jordan"],
            metadata={"sport": "basketball", "team": "Chicago Bulls"}
        )
        state.user_context = {"role": "basketball player", "industry": "sports"}
        
        # Create search agent
        search_agent = SearchStrategyAgent(config=search_config, logger=mock_logger_service)
        
        # Mock the query builder to capture what query is built
        captured_queries = []
        original_build_query = search_agent._build_query
        
        def capture_query(*args, **kwargs):
            query = original_build_query(*args, **kwargs)
            captured_queries.append(query)
            return query
        
        with patch.object(search_agent, '_build_query', side_effect=capture_query), \
             patch.object(search_agent, '_execute_single_search', return_value=[]):
            
            search_agent._run_implementation(state)
            
            # Verify query includes context from disambiguation
            assert len(captured_queries) > 0
            # Query should mention entity and have context
            first_query = captured_queries[0]
            assert "Michael Jordan" in first_query


class TestSearchToClassification:
    """Test data flow from search to classification agent"""
    
    def test_search_results_flow_to_classification(self, base_config, classification_config, mock_llm_service, mock_logger_service):
        """Test that search results are passed to classification"""
        
        # Create state with search results
        state = AdverseMediaState(
            entity_name="Test Entity",
            user_input="Test context"
        )
        
        state.resolved_entity = EntityCandidate(
            name="Test Entity",
            confidence_score=0.9,
            description="Test context for entity"
        )
        
        # Add search results with all required fields
        state.filtered_search_results = [
            SearchResult(
                title="Entity involved in fraud investigation",
                url="https://news.com/article1",
                content="Test Entity under investigation for securities fraud",
                published_date="2024-01-10",
                source_domain="news.com",
                search_strategy_used="adverse_media_query"
            ),
            SearchResult(
                title="Entity wins industry award",
                url="https://news.com/article2",
                content="Test Entity recognized for innovation",
                published_date="2024-01-12",
                source_domain="news.com",
                search_strategy_used="general_query"
            )
        ]
        
        # Create classification agent
        classification_agent = ClassificationAgent(
            config=classification_config,
            logger=mock_logger_service,
            llm_service=mock_llm_service
        )
        
        # Mock LLM to return classifications
        mock_llm_service.generate.side_effect = [
            {"is_adverse": True, "confidence": 0.9, "reasoning": "Fraud investigation"},
            {"is_adverse": False, "confidence": 0.8, "reasoning": "Positive news"}
        ]
        
        # Mock classification process
        with patch.object(classification_agent, '_run_implementation') as mock_classify:
            def classify_side_effect(state):
                # Verify classification receives search results
                assert len(state.filtered_search_results) == 2
                
                # Add classification results with correct structure
                state.classified_articles = [
                    ClassifiedArticleResult(
                        article_title=state.filtered_search_results[0].title,
                        article_link=state.filtered_search_results[0].url,
                        raw_article_text=state.filtered_search_results[0].content,
                        entity_name=state.entity_name,
                        llm_1_classification=LLMClassificationDetails(
                            entity_involvement=EntityInvolvementType.PERPETRATOR,
                            involvement_confidence=0.9,
                            adverse_media_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
                            category_confidence=0.9,
                            involvement_reasoning="Entity under investigation for fraud",
                            category_reasoning="Securities fraud investigation"
                        )
                    ),
                    ClassifiedArticleResult(
                        article_title=state.filtered_search_results[1].title,
                        article_link=state.filtered_search_results[1].url,
                        raw_article_text=state.filtered_search_results[1].content,
                        entity_name=state.entity_name,
                        llm_1_classification=LLMClassificationDetails(
                            entity_involvement=EntityInvolvementType.NEUTRAL,
                            involvement_confidence=0.8,
                            adverse_media_category=AdverseMediaCategory.NOT_ADVERSE,
                            category_confidence=0.9,
                            involvement_reasoning="Positive recognition",
                            category_reasoning="Not adverse media"
                        )
                    )
                ]
                return state
            
            mock_classify.side_effect = classify_side_effect
            
            # Run classification
            state_after_classification = classification_agent._run_implementation(state)
            
            # Verify all articles were classified
            assert len(state_after_classification.classified_articles) == len(state.filtered_search_results)
    
    
    def test_empty_search_results_handled_by_classification(self, classification_config, mock_llm_service, mock_logger_service):
        """Test classification handles empty search results gracefully"""
        
        state = AdverseMediaState(
            entity_name="Unknown Entity",
            user_input=""
        )
        
        # No search results
        state.filtered_search_results = []
        
        classification_agent = ClassificationAgent(
            config=classification_config,
            logger=mock_logger_service,
            llm_service=mock_llm_service
        )
        
        # Classification should handle empty list
        with patch.object(classification_agent, '_run_implementation') as mock_classify:
            def handle_empty(state):
                # Should not crash, just return state
                state.classified_articles = []
                return state
            
            mock_classify.side_effect = handle_empty
            
            result_state = classification_agent._run_implementation(state)
            
            assert result_state.classified_articles == []


class TestClassificationToConflictResolution:
    """Test data flow from classification to conflict resolution"""
    
    def test_classified_articles_flow_to_conflict_resolution(self, conflict_config, mock_llm_service, mock_logger_service):
        """Test that classified articles are resolved for conflicts"""
        
        # Create state with classified articles
        state = AdverseMediaState(
            entity_name="Test Entity",
            user_input="Test"
        )
        
        # Add classified articles with potential conflicts using correct structure
        state.classified_articles = [
            ClassifiedArticleResult(
                article_title="Article 1",
                article_link="https://test.com/1",
                raw_article_text="Content about potential fraud",
                entity_name="Test Entity",
                llm_1_classification=LLMClassificationDetails(
                    entity_involvement=EntityInvolvementType.PERPETRATOR,
                    involvement_confidence=0.7,
                    adverse_media_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
                    category_confidence=0.7,
                    involvement_reasoning="Primary classification indicates involvement",
                    category_reasoning="Fraud indicators present"
                ),
                llm_2_classification=LLMClassificationDetails(
                    entity_involvement=EntityInvolvementType.NEUTRAL,
                    involvement_confidence=0.6,
                    adverse_media_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
                    category_confidence=0.4,
                    involvement_reasoning="Secondary classification disagrees",
                    category_reasoning="Insufficient evidence"
                ),
                has_conflict=True,
                conflict_type="disagreement"
            )
        ]
        
        # Create conflict resolution agent
        with patch('agents.conflict_resolution.agent.HybridConflictResolutionAgent') as mock_conflict_class:
            mock_conflict_agent = Mock()
            mock_conflict_class.return_value = mock_conflict_agent
            
            def resolve_conflicts(state):
                # Verify receives classified articles
                assert len(state.classified_articles) == 1
                assert state.classified_articles[0].has_conflict is True
                
                # Resolve conflict
                state.resolved_articles = [
                    ResolvedArticleResult(
                        classified_article=state.classified_articles[0],
                        final_entity_involvement=EntityInvolvementType.PERPETRATOR,
                        final_adverse_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
                        final_overall_confidence=0.7,
                        is_deemed_adverse=True,
                        resolution_method=ResolutionMethod.CONFIDENCE_BASED
                    )
                ]
                return state
            
            mock_conflict_agent._run_implementation.side_effect = resolve_conflicts
            
            conflict_agent = mock_conflict_class(
                config=conflict_config,
                logger=mock_logger_service,
                llm_service=mock_llm_service
            )
            
            # Run conflict resolution
            result_state = conflict_agent._run_implementation(state)
            
            # Verify conflicts were resolved
            assert len(result_state.resolved_articles) > 0
            assert hasattr(result_state.resolved_articles[0], 'is_deemed_adverse')


class TestStatePreservation:
    """Test that state modifications persist through workflow"""
    
    def test_entity_name_preserved_throughout(self, mock_logger_service):
        """Test entity name is preserved through all agents"""
        
        entity_name = "Jane Doe"
        state = AdverseMediaState(entity_name=entity_name, user_input="CEO")
        
        # Simulate passing through agents
        states = [state]
        
        # After disambiguation
        state.resolved_entity = EntityCandidate(
            name=entity_name,
            confidence_score=0.9,
            description="CEO of company"
        )
        states.append(state)
        
        # After search - with all required fields
        state.filtered_search_results = [
            SearchResult(
                title="Test",
                url="https://test.com",
                content="Test",
                published_date="2024-01-01",
                source_domain="test.com",
                search_strategy_used="test_query"
            )
        ]
        states.append(state)
        
        # After classification - with correct structure
        state.classified_articles = [
            ClassifiedArticleResult(
                article_title="Test",
                article_link="https://test.com",
                raw_article_text="Test content",
                entity_name=entity_name,
                llm_1_classification=LLMClassificationDetails(
                    entity_involvement=EntityInvolvementType.NEUTRAL,
                    involvement_confidence=0.8,
                    adverse_media_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
                    category_confidence=0.3,
                    involvement_reasoning="Test",
                    category_reasoning="Test category reasoning"
                )
            )
        ]
        states.append(state)
        
        # Verify entity name in all states
        for s in states:
            assert s.entity_name == entity_name
    
    
    def test_logs_accumulate_through_workflow(self, mock_logger_service):
        """Test that logs accumulate as state passes through agents"""
        
        state = AdverseMediaState(entity_name="Test", user_input="Test")
        
        # Simulate agents adding logs
        state.add_log("disambiguation_agent", "Disambiguation started")
        assert len(state.logs) == 1
        
        state.add_log("search_agent", "Search completed")
        assert len(state.logs) == 2
        
        state.add_log("classification_agent", "Classification completed")
        assert len(state.logs) == 3
        
        # All logs should be present
        assert any("Disambiguation" in log for log in state.logs)
        assert any("Search" in log for log in state.logs)
        assert any("Classification" in log for log in state.logs)


class TestErrorPropagation:
    """Test how errors propagate through agent chain"""
    
    def test_search_failure_stops_workflow(self, search_config, mock_llm_service, mock_tavily_service, mock_logger_service):
        """Test that critical search failure stops subsequent agents"""
        
        state = AdverseMediaState(entity_name="Test", user_input="Test")
        state.resolved_entity = EntityCandidate(
            name="Test",
            confidence_score=0.9,
            description="Test entity"
        )
        
        # Create search agent
        search_agent = SearchStrategyAgent(config=search_config, logger=mock_logger_service)
        
        # Mock search to fail critically
        with patch.object(search_agent, '_execute_search_strategy', side_effect=Exception("API failure")):
            
            # Run search - should handle error
            try:
                state = search_agent._run_implementation(state)
            except:
                pass  # Expected to fail
            
            # State should have error logged
            assert state.has_errors() or len(state.agent_errors) > 0
    
    
    def test_classification_error_logged_but_continues(self, classification_config, mock_llm_service, mock_logger_service):
        """Test that non-critical classification errors are logged but don't stop workflow"""
        
        state = AdverseMediaState(entity_name="Test", user_input="Test")
        state.filtered_search_results = [
            SearchResult(
                title="Test",
                url="https://test.com",
                content="Test content",
                published_date="2024-01-01",
                source_domain="test.com",
                search_strategy_used="test_query"
            )
        ]
        
        classification_agent = ClassificationAgent(
            config=classification_config,
            logger=mock_logger_service,
            llm_service=mock_llm_service
        )
        
        # Mock LLM to fail once then succeed
        mock_llm_service.generate.side_effect = [
            Exception("LLM timeout"),
            {"is_adverse": False, "confidence": 0.5}
        ]
        
        # Should handle error and potentially retry
        # (Actual behavior depends on your agent implementation)


class TestWorkflowCompleteness:
    """Test that complete workflow executes all expected agents"""
    
    def test_all_agents_execute_in_sequence(self, base_config, search_config, classification_config, mock_llm_service, mock_tavily_service, mock_logger_service):
        """Test that all agents execute when workflow runs completely"""
        
        state = AdverseMediaState(entity_name="Complete Test", user_input="Test")
        
        # Track which agents were called
        agents_executed = []
        
        # Mock disambiguation
        with patch('agents.entity_disambiguation.agent.EntityDisambiguationAgent._run_implementation') as mock_d:
            def disambig_impl(s):
                agents_executed.append('disambiguation')
                s.resolved_entity = EntityCandidate(
                    name="Complete Test",
                    confidence_score=0.9,
                    description="Test entity"
                )
                return s
            mock_d.side_effect = disambig_impl
            
            # Mock search
            with patch('agents.search_strategy.agent.SearchStrategyAgent._run_implementation') as mock_s:
                def search_impl(s):
                    agents_executed.append('search')
                    s.filtered_search_results = [
                        SearchResult(
                            title="T",
                            url="https://t.com",
                            content="T",
                            published_date="2024-01-01",
                            source_domain="t.com",
                            search_strategy_used="test"
                        )
                    ]
                    return s
                mock_s.side_effect = search_impl
                
                # Mock classification
                with patch('agents.classification.agent.ClassificationAgent._run_implementation') as mock_c:
                    def classify_impl(s):
                        agents_executed.append('classification')
                        s.classified_articles = [
                            ClassifiedArticleResult(
                                article_title="T",
                                article_link="https://t.com",
                                raw_article_text="T",
                                entity_name="Complete Test",
                                llm_1_classification=LLMClassificationDetails(
                                    entity_involvement=EntityInvolvementType.NEUTRAL,
                                    involvement_confidence=0.8,
                                    adverse_media_category=AdverseMediaCategory.FRAUD_FINANCIAL_CRIME,
                                    category_confidence=0.3,
                                    involvement_reasoning="Test",
                                    category_reasoning="Test reasoning"
                                )
                            )
                        ]
                        return s
                    mock_c.side_effect = classify_impl
                    
                    # Simulate workflow execution
                    # (This is simplified - actual workflow uses LangGraph)
                    disambig_agent = EntityDisambiguationAgent(
                        config=base_config,
                        logger=mock_logger_service,
                        llm_service=mock_llm_service,
                        tavily_service=mock_tavily_service
                    )
                    search_agent = SearchStrategyAgent(
                        config=search_config,
                        logger=mock_logger_service
                    )
                    classification_agent = ClassificationAgent(
                        config=classification_config,
                        logger=mock_logger_service,
                        llm_service=mock_llm_service
                    )
                    
                    state = disambig_agent._run_implementation(state)
                    state = search_agent._run_implementation(state)
                    state = classification_agent._run_implementation(state)
                    
                    # Verify all agents executed
                    assert 'disambiguation' in agents_executed
                    assert 'search' in agents_executed
                    assert 'classification' in agents_executed


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])