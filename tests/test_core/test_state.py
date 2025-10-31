import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch
from typing import Dict, Any, List
import uuid
import time

# Import the classes we're testing
from core.state import (
    AdverseMediaState, 
    AgentLogEntry, 
    AgentErrorEntry, 
    AgentResult,
    AgentStatus,
    ProcessingStatus
)
from core.exceptions import BaseAdverseMediaException, ErrorSeverity


class TestAdverseMediaState:
    """Test the main AdverseMediaState class"""
    
    def test_default_initialization(self):
        """Test that AdverseMediaState initializes with correct defaults"""
        # Arrange & Act
        state = AdverseMediaState()
        
        # Assert - Check all default values
        assert isinstance(state.workflow_id, str)
        assert len(state.workflow_id) > 0  # Should be a valid UUID string
        assert state.entity_name == ""
        assert state.user_input == ""
        assert state.status == ProcessingStatus.INITIALIZED
        assert isinstance(state.created_at, datetime)
        assert isinstance(state.updated_at, datetime)
        assert state.processing_start_time is None
        assert state.processing_end_time is None
        
        # Check collections are empty but initialized
        assert state.all_candidates == []
        assert state.raw_search_results == []
        assert state.filtered_search_results == []
        assert state.classified_articles == []
        assert state.resolved_articles == []
        assert state.agent_results == {}
        assert state.execution_order == []
        assert isinstance(state.completed_agents, set)
        assert len(state.completed_agents) == 0
        assert state.logs == []
        assert state.agent_logs == []
        assert state.agent_errors == []
        assert state.review_reasons == []
        
        # Check boolean flags
        assert state.human_review_required is False
        assert state.skip_to_final_report is False
        
        # Check numeric defaults
        assert state.disambiguation_confidence == 0.0
        assert state.classification_errors == 0

    def test_custom_initialization(self):
        """Test AdverseMediaState with custom values"""
        # Arrange
        custom_id = "test-workflow-123"
        entity_name = "John Smith"
        user_input = "CEO of TechCorp"
        
        # Act
        state = AdverseMediaState(
            workflow_id=custom_id,
            entity_name=entity_name,
            user_input=user_input,
            status=ProcessingStatus.IN_PROGRESS
        )
        
        # Assert
        assert state.workflow_id == custom_id
        assert state.entity_name == entity_name
        assert state.user_input == user_input
        assert state.status == ProcessingStatus.IN_PROGRESS

    def test_start_processing(self):
        """Test start_processing method updates state correctly"""
        # Arrange
        state = AdverseMediaState()
        initial_updated_at = state.updated_at
        
        # Act
        time.sleep(0.01)  # ADD THIS LINE
        state.start_processing()
        
        # Assert
        assert state.status == ProcessingStatus.IN_PROGRESS
        assert state.processing_start_time is not None
        assert isinstance(state.processing_start_time, datetime)
        assert state.updated_at > initial_updated_at

    def test_complete_processing(self):
        """Test complete_processing method with different statuses"""
        # Arrange
        state = AdverseMediaState()
        state.start_processing()
        state.current_agent = "test_agent"
        
        # Act - default completion
        state.complete_processing()
        
        # Assert
        assert state.status == ProcessingStatus.COMPLETED
        assert state.processing_end_time is not None
        assert isinstance(state.processing_end_time, datetime)
        assert state.current_agent is None
        
        # Act - custom status
        state.complete_processing(ProcessingStatus.NEEDS_REVIEW)
        
        # Assert
        assert state.status == ProcessingStatus.NEEDS_REVIEW

    def test_agent_lifecycle_start_agent(self):
        """Test starting an agent creates proper AgentResult"""
        # Arrange
        state = AdverseMediaState()
        agent_name = "test_agent"
        
        # Act
        state.start_agent(agent_name)
        
        # Assert
        assert state.current_agent == agent_name
        assert agent_name in state.agent_results
        assert agent_name in state.execution_order
        assert state.status == ProcessingStatus.IN_PROGRESS
        
        agent_result = state.agent_results[agent_name]
        assert agent_result.agent_name == agent_name
        assert agent_result.status == AgentStatus.IN_PROGRESS
        assert agent_result.start_time is not None
        assert agent_result.retry_count == 0

    def test_agent_lifecycle_start_agent_retry(self):
        """Test starting an agent that already exists increments retry count"""
        # Arrange
        state = AdverseMediaState()
        agent_name = "test_agent"
        state.start_agent(agent_name)
        original_retry_count = state.agent_results[agent_name].retry_count
        
        # Act - start the same agent again (retry scenario)
        state.start_agent(agent_name)
        
        # Assert
        assert state.agent_results[agent_name].retry_count == original_retry_count + 1
        assert len(state.execution_order) == 1  # Should not duplicate in execution order

    def test_agent_lifecycle_complete_agent(self):
        """Test completing an agent successfully"""
        # Arrange
        state = AdverseMediaState()
        agent_name = "test_agent"
        output_data = {"result": "success"}
        metrics = {"execution_time": 1.5}
        
        state.start_agent(agent_name)
        
        # Act
        state.complete_agent(agent_name, AgentStatus.COMPLETED, output_data, metrics)
        
        # Assert
        agent_result = state.agent_results[agent_name]
        assert agent_result.status == AgentStatus.COMPLETED
        assert agent_result.end_time is not None
        assert agent_result.output_data == output_data
        assert agent_result.metrics == metrics
        assert agent_name in state.completed_agents
        assert state.current_agent is None
        assert state.agent_outputs[agent_name] == output_data

    def test_agent_lifecycle_fail_agent(self):
        """Test failing an agent with error"""
        # Arrange
        state = AdverseMediaState()
        agent_name = "test_agent"
        error = BaseAdverseMediaException("Test error", ErrorSeverity.HIGH)
        
        state.start_agent(agent_name)
        
        # Act
        state.fail_agent(agent_name, error)
        
        # Assert
        agent_result = state.agent_results[agent_name]
        assert agent_result.status == AgentStatus.FAILED
        assert agent_result.error == error
        assert len(state.agent_errors) == 1
        assert state.agent_errors[0].agent_name == agent_name
        assert state.agent_errors[0].error == error

    def test_agent_lifecycle_fail_agent_critical_error(self):
        """Test failing an agent with critical error sets overall status to failed"""
        # Arrange
        state = AdverseMediaState()
        state.status = ProcessingStatus.IN_PROGRESS
        agent_name = "test_agent"
        critical_error = BaseAdverseMediaException("Critical error", ErrorSeverity.CRITICAL)
        
        state.start_agent(agent_name)
        
        # Act
        state.fail_agent(agent_name, critical_error)
        
        # Assert
        assert state.status == ProcessingStatus.FAILED

    def test_is_agent_completed(self):
        """Test checking if agent is completed"""
        # Arrange
        state = AdverseMediaState()
        completed_agent = "completed_agent"
        failed_agent = "failed_agent"
        pending_agent = "pending_agent"
        
        state.start_agent(completed_agent)
        state.complete_agent(completed_agent)
        
        state.start_agent(failed_agent)
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        state.fail_agent(failed_agent, error)
        
        state.start_agent(pending_agent)
        # Leave pending_agent in progress
        
        # Act & Assert
        assert state.is_agent_completed(completed_agent) is True
        assert state.is_agent_completed(failed_agent) is False
        assert state.is_agent_completed(pending_agent) is False
        assert state.is_agent_completed("nonexistent_agent") is False

    def test_get_failed_agents(self):
        """Test getting list of failed agents"""
        # Arrange
        state = AdverseMediaState()
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        
        state.start_agent("agent1")
        state.complete_agent("agent1")
        
        state.start_agent("agent2")
        state.fail_agent("agent2", error)
        
        state.start_agent("agent3")
        state.fail_agent("agent3", error)
        
        # Act
        failed_agents = state.get_failed_agents()
        
        # Assert
        assert len(failed_agents) == 2
        assert "agent2" in failed_agents
        assert "agent3" in failed_agents
        assert "agent1" not in failed_agents

    def test_can_proceed_to_agent(self):
        """Test checking if workflow can proceed to next agent"""
        # Arrange
        state = AdverseMediaState()
        
        state.start_agent("agent1")
        state.complete_agent("agent1")
        
        state.start_agent("agent2")
        # Leave agent2 in progress
        
        # Act & Assert
        assert state.can_proceed_to_agent("agent3", None) is True  # No requirements
        assert state.can_proceed_to_agent("agent3", ["agent1"]) is True  # agent1 completed
        assert state.can_proceed_to_agent("agent3", ["agent2"]) is False  # agent2 not completed
        assert state.can_proceed_to_agent("agent3", ["agent1", "agent2"]) is False  # agent2 not completed

    def test_update_timestamp(self):
        """Test that update_timestamp changes updated_at"""
        # Arrange
        state = AdverseMediaState()
        original_timestamp = state.updated_at
        
        # Act
        time.sleep(0.01) 
        state.update_timestamp()
        
        # Assert
        assert state.updated_at > original_timestamp

    def test_set_review_required(self):
        """Test setting review required with and without agent name"""
        # Arrange
        state = AdverseMediaState()
        state.status = ProcessingStatus.IN_PROGRESS
        reason = "Needs human verification"
        agent_name = "test_agent"
        
        # Act - with agent name
        state.set_review_required(reason, agent_name)
        
        # Assert
        assert state.human_review_required is True
        assert state.status == ProcessingStatus.NEEDS_REVIEW
        assert len(state.review_reasons) == 1
        assert f"[{agent_name}] {reason}" in state.review_reasons
        assert len(state.logs) == 1
        assert len(state.agent_logs) == 1
        
        # Act - without agent name
        reason2 = "General review needed"
        state.set_review_required(reason2)
        
        # Assert
        assert len(state.review_reasons) == 2
        assert reason2 in state.review_reasons

    def test_add_log(self):
        """Test adding log entries"""
        # Arrange
        state = AdverseMediaState()
        agent_name = "test_agent"
        message = "Test log message"
        level = "INFO"
        context = {"key": "value"}
        
        # Act
        state.add_log(agent_name, message, level, context=context)
        
        # Assert
        assert len(state.logs) == 1
        assert f"[{agent_name}] {message}" in state.logs
        assert len(state.agent_logs) == 1
        
        log_entry = state.agent_logs[0]
        assert log_entry.agent_name == agent_name
        assert log_entry.message == message
        assert log_entry.level == level
        assert log_entry.context == context

    def test_add_error(self):
        """Test adding error entries"""
        # Arrange
        state = AdverseMediaState()
        agent_name = "test_agent"
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        item_id = "item_123"
        
        # Act
        state.add_error(agent_name, error, item_id)
        
        # Assert
        assert len(state.agent_errors) == 1
        assert len(state.logs) == 1  # Should also add to simple logs
        
        error_entry = state.agent_errors[0]
        assert error_entry.agent_name == agent_name
        assert error_entry.error == error
        assert error_entry.item_id == item_id

    def test_get_processing_duration(self):
        """Test calculating processing duration"""
        # Arrange
        state = AdverseMediaState()
        
        # Act & Assert - no processing started
        assert state.get_processing_duration() is None
        
        # Start processing
        state.start_processing()
        
        # Should return a small positive duration
        duration = state.get_processing_duration()
        assert duration is not None
        assert duration >= 0
        assert duration < 1.0  # Should be very small for this test
        
        # Complete processing
        state.complete_processing()
        
        # Should return duration between start and end
        final_duration = state.get_processing_duration()
        assert final_duration is not None
        assert final_duration >= duration

    def test_has_errors(self):
        """Test checking if state has errors"""
        # Arrange
        state = AdverseMediaState()
        
        # Act & Assert - no errors initially
        assert state.has_errors() is False
        
        # Add an error
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        state.add_error("test_agent", error)
        
        # Should now have errors
        assert state.has_errors() is True

    def test_has_critical_errors(self):
        """Test checking for critical errors specifically"""
        # Arrange
        state = AdverseMediaState()
        
        # Add non-critical error
        medium_error = BaseAdverseMediaException("Medium error", ErrorSeverity.MEDIUM)
        state.add_error("agent1", medium_error)
        
        # Act & Assert - has errors but not critical
        assert state.has_errors() is True
        assert state.has_critical_errors() is False
        
        # Add critical error
        critical_error = BaseAdverseMediaException("Critical error", ErrorSeverity.CRITICAL)
        state.add_error("agent2", critical_error)
        
        # Should now have critical errors
        assert state.has_critical_errors() is True

    def test_get_agent_execution_summary(self):
        """Test getting agent execution summary statistics"""
        # Arrange
        state = AdverseMediaState()
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        
        state.start_agent("agent1")
        state.complete_agent("agent1")
        
        state.start_agent("agent2")
        state.fail_agent("agent2", error)
        
        state.start_agent("agent3")
        # Leave agent3 in progress
        
        # Act
        summary = state.get_agent_execution_summary()
        
        # Assert
        assert summary["total_agents"] == 3
        assert summary["completed"] == 1
        assert summary["failed"] == 1
        assert summary["in_progress"] == 1
        assert len(summary["execution_order"]) == 3
        assert "agent1" in summary["execution_order"]
        assert isinstance(summary["execution_times"], dict)

    def test_reset_for_retry(self):
        """Test resetting state for complete workflow retry"""
        # Arrange
        state = AdverseMediaState()
        original_entity_name = state.entity_name = "John Smith"
        original_workflow_id = state.workflow_id
        
        # Populate state with data
        state.start_processing()
        state.start_agent("agent1")
        state.complete_agent("agent1")
        state.add_log("agent1", "Test log")
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        state.add_error("agent1", error)
        state.set_review_required("Test review")
        state.skip_to_final_report = True
        
        # Act
        state.reset_for_retry()
        
        # Assert - should reset processing fields but keep identity
        assert state.entity_name == original_entity_name  # Should keep entity info
        assert state.workflow_id == original_workflow_id  # Should keep workflow ID
        assert state.status == ProcessingStatus.INITIALIZED
        assert state.processing_start_time is None
        assert state.processing_end_time is None
        assert state.current_agent is None
        assert len(state.completed_agents) == 0
        assert len(state.agent_results) == 0
        assert len(state.execution_order) == 0
        assert len(state.agent_outputs) == 0
        assert len(state.logs) == 0
        assert len(state.agent_logs) == 0
        assert len(state.agent_errors) == 0
        assert state.human_review_required is False
        assert len(state.review_reasons) == 0
        assert state.skip_to_final_report is False


class TestAgentLogEntry:
    """Test the AgentLogEntry dataclass"""
    
    def test_default_initialization(self):
        """Test AgentLogEntry with default values"""
        # Arrange & Act
        log_entry = AgentLogEntry("test_agent", "test message")
        
        # Assert
        assert log_entry.agent_name == "test_agent"
        assert log_entry.message == "test message"
        assert isinstance(log_entry.timestamp, datetime)
        assert log_entry.level == "INFO"
        assert log_entry.context == {}

    def test_custom_initialization(self):
        """Test AgentLogEntry with custom values"""
        # Arrange
        timestamp = datetime.now()
        context = {"key": "value"}
        
        # Act
        log_entry = AgentLogEntry(
            agent_name="custom_agent",
            message="custom message", 
            timestamp=timestamp,
            level="ERROR",
            context=context
        )
        
        # Assert
        assert log_entry.agent_name == "custom_agent"
        assert log_entry.message == "custom message"
        assert log_entry.timestamp == timestamp
        assert log_entry.level == "ERROR"
        assert log_entry.context == context

    def test_to_dict(self):
        """Test converting AgentLogEntry to dictionary"""
        # Arrange
        timestamp = datetime(2023, 1, 1, 12, 0, 0)
        context = {"key": "value"}
        log_entry = AgentLogEntry(
            agent_name="test_agent",
            message="test message",
            timestamp=timestamp,
            level="WARNING",
            context=context
        )
        
        # Act
        result_dict = log_entry.to_dict()
        
        # Assert
        assert result_dict["agent_name"] == "test_agent"
        assert result_dict["message"] == "test message"
        assert result_dict["timestamp"] == "2023-01-01T12:00:00"
        assert result_dict["level"] == "WARNING"
        assert result_dict["context"] == context

    def test_to_dict_with_string_timestamp(self):
        """Test to_dict handles string timestamps"""
        # Arrange
        log_entry = AgentLogEntry("agent", "message", timestamp="2023-01-01T12:00:00")
        
        # Act
        result_dict = log_entry.to_dict()
        
        # Assert
        assert result_dict["timestamp"] == "2023-01-01T12:00:00"


class TestAgentErrorEntry:
    """Test the AgentErrorEntry dataclass"""
    
    def test_default_initialization(self):
        """Test AgentErrorEntry with default values"""
        # Arrange
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        
        # Act
        error_entry = AgentErrorEntry("test_agent", error)
        
        # Assert
        assert error_entry.agent_name == "test_agent"
        assert error_entry.error == error
        assert isinstance(error_entry.timestamp, datetime)
        assert error_entry.item_id is None

    def test_custom_initialization(self):
        """Test AgentErrorEntry with custom values"""
        # Arrange
        error = BaseAdverseMediaException("Custom error", ErrorSeverity.HIGH)
        timestamp = datetime.now()
        item_id = "item_123"
        
        # Act
        error_entry = AgentErrorEntry(
            agent_name="custom_agent",
            error=error,
            timestamp=timestamp,
            item_id=item_id
        )
        
        # Assert
        assert error_entry.agent_name == "custom_agent"
        assert error_entry.error == error
        assert error_entry.timestamp == timestamp
        assert error_entry.item_id == item_id

    def test_to_dict(self):
        """Test converting AgentErrorEntry to dictionary"""
        # Arrange
        error = BaseAdverseMediaException("Test error", ErrorSeverity.HIGH)
        error.context = {"additional": "info"}  # Add context to error
        timestamp = datetime(2023, 1, 1, 12, 0, 0)
        
        error_entry = AgentErrorEntry(
            agent_name="test_agent",
            error=error,
            timestamp=timestamp,
            item_id="item_123"
        )
        
        # Act
        result_dict = error_entry.to_dict()
        
        # Assert
        assert result_dict["agent_name"] == "test_agent"
        assert result_dict["error_type"] == "BaseAdverseMediaException"
        assert result_dict["message"] == "Test error"
        assert result_dict["severity"] == "HIGH"
        assert result_dict["timestamp"] == "2023-01-01T12:00:00"
        assert result_dict["item_id"] == "item_123"
        assert result_dict["context"] == {"additional": "info"}


class TestAgentResult:
    """Test the AgentResult dataclass"""
    
    def test_default_initialization(self):
        """Test AgentResult with minimal required fields"""
        # Arrange & Act
        result = AgentResult("test_agent", AgentStatus.PENDING)
        
        # Assert
        assert result.agent_name == "test_agent"
        assert result.status == AgentStatus.PENDING
        assert result.start_time is None
        assert result.end_time is None
        assert result.error is None
        assert result.metrics is None
        assert result.output_data is None
        assert result.retry_count == 0

    def test_execution_time_property(self):
        """Test execution_time property calculation"""
        # Arrange
        start_time = datetime.now()
        end_time = start_time + timedelta(seconds=2.5)
        
        result = AgentResult(
            "test_agent", 
            AgentStatus.COMPLETED,
            start_time=start_time,
            end_time=end_time
        )
        
        # Act
        execution_time = result.execution_time
        
        # Assert
        assert execution_time is not None
        assert abs(execution_time - 2.5) < 0.1  # Should be close to 2.5 seconds

    def test_execution_time_property_incomplete(self):
        """Test execution_time property when times are missing"""
        # Arrange - no end time
        result = AgentResult("test_agent", AgentStatus.IN_PROGRESS, start_time=datetime.now())
        
        # Act & Assert
        assert result.execution_time is None
        
        # Arrange - no start time
        result = AgentResult("test_agent", AgentStatus.FAILED, end_time=datetime.now())
        
        # Act & Assert
        assert result.execution_time is None

    def test_mark_completed(self):
        """Test mark_completed method"""
        # Arrange
        result = AgentResult("test_agent", AgentStatus.IN_PROGRESS)
        output_data = {"result": "success"}
        metrics = {"duration": 1.5}
        
        # Act
        result.mark_completed(output_data, metrics)
        
        # Assert
        assert result.status == AgentStatus.COMPLETED
        assert result.end_time is not None
        assert isinstance(result.end_time, datetime)
        assert result.output_data == output_data
        assert result.metrics == metrics

    def test_mark_completed_minimal(self):
        """Test mark_completed with no optional parameters"""
        # Arrange
        result = AgentResult("test_agent", AgentStatus.IN_PROGRESS)
        
        # Act
        result.mark_completed()
        
        # Assert
        assert result.status == AgentStatus.COMPLETED
        assert result.end_time is not None
        assert result.output_data is None
        assert result.metrics is None

    def test_mark_failed(self):
        """Test mark_failed method"""
        # Arrange
        result = AgentResult("test_agent", AgentStatus.IN_PROGRESS)
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        
        # Act
        result.mark_failed(error)
        
        # Assert
        assert result.status == AgentStatus.FAILED
        assert result.end_time is not None
        assert isinstance(result.end_time, datetime)
        assert result.error == error


class TestAdverseMediaStateSerialization:
    """Test the serialization capabilities of AdverseMediaState"""
    
    def test_to_dict_minimal_state(self):
        """Test to_dict with minimal state"""
        # Arrange
        state = AdverseMediaState(entity_name="John Smith")
        
        # Act
        result_dict = state.to_dict()
        
        # Assert - Check required fields exist
        assert "workflow_id" in result_dict
        assert "entity_name" in result_dict
        assert result_dict["entity_name"] == "John Smith"
        assert "status" in result_dict
        assert result_dict["status"] == "initialized"  # Enum value
        assert "created_at" in result_dict
        assert "updated_at" in result_dict
        
        # Check datetime serialization
        assert isinstance(result_dict["created_at"], str)
        assert isinstance(result_dict["updated_at"], str)

    @patch('core.state.datetime')
    def test_to_dict_with_agent_results(self, mock_datetime):
        """Test to_dict with complex agent results"""
        # Arrange - Mock datetime for predictable testing
        fixed_time = datetime(2023, 1, 1, 12, 0, 0)
        mock_datetime.now.return_value = fixed_time
        
        state = AdverseMediaState()
        state.start_agent("test_agent")
        state.complete_agent("test_agent", output_data={"result": "success"})
        
        # Act
        result_dict = state.to_dict()
        
        # Assert
        assert "agent_results" in result_dict
        assert "test_agent" in result_dict["agent_results"]
        
        agent_result = result_dict["agent_results"]["test_agent"]
        assert agent_result["status"] == "completed"
        assert agent_result["output_data"] == {"result": "success"}
        assert "start_time" in agent_result
        assert "end_time" in agent_result

    def test_to_dict_enum_handling(self):
        """Test that enums are properly converted to strings"""
        # Arrange
        state = AdverseMediaState()
        state.status = ProcessingStatus.COMPLETED
        
        # Act
        result_dict = state.to_dict()
        
        # Assert
        assert result_dict["status"] == "completed"  # Should be string, not enum

    def test_str_and_repr_methods(self):
        """Test __str__ and __repr__ methods"""
        # Arrange
        state = AdverseMediaState(entity_name="John Smith")
        state.status = ProcessingStatus.COMPLETED
        state.completed_agents.add("agent1")
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        state.add_error("agent1", error)
        
        # Act
        str_repr = str(state)
        repr_str = repr(state)
        
        # Assert
        assert "John Smith" in str_repr
        assert "completed" in str_repr
        assert "agents_completed=1" in str_repr
        assert "errors=1" in str_repr
        assert str_repr == repr_str  # Should be the same

    def test_property_methods_for_agent_status(self):
        """Test property methods that check specific agent statuses"""
        # Arrange
        state = AdverseMediaState()
        
        # Test default values (should be PENDING)
        assert state.search_status == AgentStatus.PENDING
        assert state.classification_status == AgentStatus.PENDING
        assert state.disambiguation_status == AgentStatus.PENDING
        assert state.conflict_resolution_status == AgentStatus.PENDING
        
        # Start and complete search agent
        state.start_agent("search_agent")
        assert state.search_status == AgentStatus.IN_PROGRESS
        
        state.complete_agent("search_agent")
        assert state.search_status == AgentStatus.COMPLETED
        
        # Test classification agent
        state.start_agent("classification_agent") 
        assert state.classification_status == AgentStatus.IN_PROGRESS
        
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        state.fail_agent("classification_agent", error)
        assert state.classification_status == AgentStatus.FAILED


class TestEdgeCasesAndErrorHandling:
    """Test edge cases and error handling scenarios"""
    
    def test_state_with_none_values(self):
        """Test state handles None values gracefully"""
        # Arrange
        state = AdverseMediaState()
        
        # Set some fields to None
        state.resolved_entity = None
        state.disambiguation_result = None
        state.additional_context = None
        
        # Act & Assert - should not raise exceptions
        result_dict = state.to_dict()
        assert result_dict["resolved_entity"] is None
        assert result_dict["disambiguation_result"] is None

    def test_state_with_empty_collections(self):
        """Test state handles empty collections correctly"""
        # Arrange
        state = AdverseMediaState()
        
        # Ensure collections are empty
        state.all_candidates = []
        state.raw_search_results = []
        state.agent_results = {}
        state.completed_agents = set()
        
        # Act
        result_dict = state.to_dict()
        
        # Assert
        assert result_dict["all_candidates"] == []
        assert result_dict["raw_search_results"] == []
        assert result_dict["agent_results"] == {}
        assert result_dict["completed_agents"] == []  # Set converted to list

    def test_agent_operations_on_nonexistent_agent(self):
        """Test agent operations handle nonexistent agents gracefully"""
        # Arrange
        state = AdverseMediaState()
        
        # Act & Assert - should not raise exceptions
        assert state.is_agent_completed("nonexistent") is False
        
        # Complete agent that was never started
        state.complete_agent("nonexistent")
        assert "nonexistent" not in state.agent_results
        
        # Fail agent that was never started  
        error = BaseAdverseMediaException("Test error", ErrorSeverity.MEDIUM)
        state.fail_agent("nonexistent", error)
        assert "nonexistent" not in state.agent_results

    def test_large_retry_counts(self):
        """Test state handles large retry counts correctly"""
        # Arrange
        state = AdverseMediaState()
        agent_name = "retry_agent"
        
        # Act - simulate many retries
        for i in range(10):
            state.start_agent(agent_name)
        
        # Assert
        assert state.agent_results[agent_name].retry_count == 9  # 0-based, so 9 retries
        assert len(state.execution_order) == 1  # Should only appear once in execution order

    def test_processing_duration_edge_cases(self):
        """Test processing duration calculation edge cases"""
        # Arrange
        state = AdverseMediaState()
        
        # Test with only start time
        state.processing_start_time = datetime.now()
        duration = state.get_processing_duration()
        assert duration is not None
        assert duration >= 0
        
        # Test with both start and end time
        state.processing_end_time = state.processing_start_time + timedelta(seconds=5)
        duration = state.get_processing_duration()
        assert abs(duration - 5.0) < 0.1

    def test_context_fields(self):
        """Test context-related fields work correctly"""
        # Arrange
        state = AdverseMediaState()
        additional_context = {"key": "value"}
        context_request = {"type": "additional_info"}
        
        # Act
        state.additional_context = additional_context
        state.context_request = context_request
        
        # Assert
        assert state.additional_context == additional_context
        assert state.context_request == context_request
        
        # Test serialization
        result_dict = state.to_dict()
        # Note: to_dict doesn't include these fields in current implementation
        # This test documents the current behavior


class TestIntegrationScenarios:
    """Test realistic integration scenarios"""
    
    def test_complete_workflow_simulation(self):
        """Test a complete workflow from start to finish"""
        # Arrange
        state = AdverseMediaState(
            entity_name="John Smith",
            user_input="CEO of TechCorp"
        )
        
        # Act - Simulate complete workflow
        
        # 1. Start processing
        state.start_processing()
        assert state.status == ProcessingStatus.IN_PROGRESS
        
        # 2. Disambiguation agent
        state.start_agent("entity_disambiguation_agent")
        state.add_log("entity_disambiguation_agent", "Starting disambiguation")
        state.complete_agent("entity_disambiguation_agent", output_data={"confidence": 0.9})
        
        # 3. Search agent
        state.start_agent("search_agent")
        state.add_log("search_agent", "Searching for adverse media")
        state.complete_agent("search_agent", output_data={"articles_found": 5})
        
        # 4. Classification agent
        state.start_agent("classification_agent")
        state.add_log("classification_agent", "Classifying articles")
        state.complete_agent("classification_agent", output_data={"adverse_count": 2})
        
        # 5. Conflict resolution agent
        state.start_agent("conflict_resolution_agent")
        state.add_log("conflict_resolution_agent", "Resolving conflicts")
        state.complete_agent("conflict_resolution_agent", output_data={"final_assessment": "MEDIUM_RISK"})
        
        # 6. Complete processing
        state.complete_processing()
        
        # Assert - Final state validation
        assert state.status == ProcessingStatus.COMPLETED
        assert len(state.completed_agents) == 4
        assert len(state.execution_order) == 4
        assert state.get_processing_duration() is not None
        assert len(state.agent_logs) == 4
        assert state.has_errors() is False
        
        # Test serialization works with complex state
        result_dict = state.to_dict()
        assert result_dict["status"] == "completed"
        assert len(result_dict["agent_results"]) == 4

    def test_workflow_with_failures_and_retries(self):
        """Test workflow handling failures and retries"""
        # Arrange
        state = AdverseMediaState(entity_name="Jane Doe")
        error1 = BaseAdverseMediaException("Network timeout", ErrorSeverity.MEDIUM)
        error2 = BaseAdverseMediaException("Critical failure", ErrorSeverity.CRITICAL)
        
        # Act - Simulate workflow with failures
        
        state.start_processing()
        
        # Agent fails once, then succeeds on retry
        state.start_agent("search_agent")
        state.fail_agent("search_agent", error1)
        
        # Retry the same agent
        state.start_agent("search_agent")  # This should increment retry_count
        state.complete_agent("search_agent", output_data={"success": True})
        
        # Another agent has critical failure
        state.start_agent("classification_agent")
        state.fail_agent("classification_agent", error2)
        
        # Assert
        assert state.agent_results["search_agent"].retry_count == 1
        assert state.agent_results["search_agent"].status == AgentStatus.COMPLETED
        assert state.agent_results["classification_agent"].status == AgentStatus.FAILED
        assert state.status == ProcessingStatus.FAILED  # Due to critical error
        assert len(state.agent_errors) == 2
        assert state.has_critical_errors() is True

    def test_manual_review_workflow(self):
        """Test workflow requiring manual review"""
        # Arrange
        state = AdverseMediaState(entity_name="Ambiguous Person")
        
        # Act - Simulate disambiguation needing review
        state.start_processing()
        state.start_agent("entity_disambiguation_agent")
        state.set_review_required("Multiple candidates with similar confidence", "entity_disambiguation_agent")
        
        # Assert
        assert state.human_review_required is True
        assert state.status == ProcessingStatus.NEEDS_REVIEW
        assert len(state.review_reasons) == 1
        assert "Multiple candidates" in state.review_reasons[0]
        assert len(state.agent_logs) == 1  # Should have logged the review requirement

    def test_clean_entity_workflow(self):
        """Test workflow for clean entity (no adverse media)"""
        # Arrange
        state = AdverseMediaState(entity_name="Clean Person")
        
        # Act - Simulate clean entity detection
        state.start_processing()
        state.start_agent("search_agent")
        state.skip_to_final_report = True  # Search agent detected clean entity
        state.complete_agent("search_agent", output_data={"clean_entity": True})
        state.complete_processing()
        
        # Assert
        assert state.skip_to_final_report is True
        assert state.status == ProcessingStatus.COMPLETED
        assert state.is_agent_completed("search_agent") is True


# Test fixtures and utilities for running tests
@pytest.fixture
def sample_state():
    """Fixture providing a basic AdverseMediaState for testing"""
    return AdverseMediaState(
        entity_name="Test Entity",
        user_input="Sample input for testing"
    )

@pytest.fixture
def sample_error():
    """Fixture providing a sample error for testing"""
    return BaseAdverseMediaException("Sample test error", ErrorSeverity.MEDIUM)

@pytest.fixture
def sample_agent_result():
    """Fixture providing a sample AgentResult for testing"""
    return AgentResult("test_agent", AgentStatus.COMPLETED)


# Performance and memory tests
class TestPerformanceAndMemory:
    """Test performance characteristics and memory usage"""
    
    def test_large_log_collection(self):
        """Test state performance with large number of logs"""
        # Arrange
        state = AdverseMediaState()
        
        # Act - Add many log entries
        for i in range(1000):
            state.add_log(f"agent_{i % 10}", f"Log message {i}")
        
        # Assert - Should handle large collections without issues
        assert len(state.logs) == 1000
        assert len(state.agent_logs) == 1000
        
        # Test serialization performance
        start_time = datetime.now()
        result_dict = state.to_dict()
        duration = (datetime.now() - start_time).total_seconds()
        
        assert len(result_dict["logs"]) == 1000
        assert duration < 1.0  # Should serialize quickly

    def test_memory_cleanup_on_reset(self):
        """Test that reset_for_retry properly cleans up memory"""
        # Arrange
        state = AdverseMediaState()
        
        # Populate with data
        for i in range(100):
            state.add_log(f"agent_{i}", f"Message {i}")
            error = BaseAdverseMediaException(f"Error {i}", ErrorSeverity.LOW)
            state.add_error(f"agent_{i}", error)
        
        # Act
        state.reset_for_retry()
        
        # Assert - All collections should be empty
        assert len(state.logs) == 0
        assert len(state.agent_logs) == 0
        assert len(state.agent_errors) == 0
        assert len(state.agent_results) == 0
        assert len(state.completed_agents) == 0


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])