"""
Utility functions for the Streamlit application.
Includes session state management, formatters, and helpers.
"""

import streamlit as st
from typing import Dict, Any, Optional
from datetime import datetime, timedelta

def initialize_session_state():
    """
    Initialize all session state variables with default values.
    Call this at the start of the app to ensure all required state exists.
    """
    
    defaults = {
        # Analysis state
        'analysis_running': False,
        'analysis_complete': False,
        'analysis_error': None,
        'current_agent': None,
        'current_progress': 0.0,
        'current_results': None,
        'analysis_history': [],
        
        'entity_name': None,
        'entity_context': None,
        'additional_context': None,
        # UI state
        'show_advanced_options': False,
        'selected_tab_index': 0,
        
        # Workflow tracking (for progress)
        'workflow_started_at': None,
        'completed_agents': [],
    }
    
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value

def reset_analysis_state():
    """
    Reset analysis-specific state before starting new analysis.
    Preserves history and UI settings.
    """
    st.session_state.analysis_running = False
    st.session_state.analysis_complete = False
    st.session_state.analysis_error = None
    st.session_state.current_agent = None
    st.session_state.current_progress = 0.0
    st.session_state.workflow_started_at = None
    st.session_state.completed_agents = []
    # Don't reset current_results - might be viewing previous result

def mark_analysis_started():
    """Mark that analysis has started"""
    st.session_state.analysis_running = True
    st.session_state.analysis_complete = False
    st.session_state.analysis_error = None
    st.session_state.workflow_started_at = datetime.now()

def mark_analysis_complete(results: Dict[str, Any]):
    """Mark analysis as successfully completed"""
    st.session_state.analysis_running = False
    st.session_state.analysis_complete = True
    st.session_state.current_results = results
    st.session_state.current_progress = 1.0

def mark_analysis_failed(error: Exception):
    """Mark analysis as failed"""
    st.session_state.analysis_running = False
    st.session_state.analysis_complete = False
    st.session_state.analysis_error = str(error)

def format_processing_time(start_time: datetime, end_time: Optional[datetime] = None) -> str:
    """
    Format processing time duration.
    
    Args:
        start_time: Processing start timestamp
        end_time: Processing end timestamp (defaults to now)
    
    Returns:
        Formatted duration string (e.g., "2m 35s")
    """
    
    if end_time is None:
        end_time = datetime.now()
    
    duration = end_time - start_time
    
    total_seconds = int(duration.total_seconds())
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    
    if minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"

def format_confidence(confidence: float) -> str:
    """
    Format confidence score as percentage with color coding.
    
    Args:
        confidence: Confidence score (0.0 to 1.0)
    
    Returns:
        Formatted HTML string with color
    """
    
    percentage = confidence * 100
    
    if percentage >= 80:
        color = "#00cc88"  # Green
    elif percentage >= 60:
        color = "#ffaa00"  # Orange
    else:
        color = "#ff4b4b"  # Red
    
    return f'<span style="color: {color}; font-weight: bold;">{percentage:.0f}%</span>'

def format_risk_level(adverse_count: int, total_count: int) -> tuple[str, str]:
    """
    Determine risk level based on adverse article count.
    
    Args:
        adverse_count: Number of adverse articles
        total_count: Total articles analyzed
    
    Returns:
        Tuple of (risk_level_text, risk_color)
    """
    
    if adverse_count == 0:
        return ("LOW", "green")
    elif adverse_count <= 2:
        return ("MEDIUM", "orange")
    else:
        return ("HIGH", "red")

def format_category_label(category: str) -> str:
    """
    Format adverse media category for display.
    
    Args:
        category: Category enum value (e.g., "FINANCIAL_CRIME")
    
    Returns:
        Human-readable label (e.g., "Financial Crime")
    """
    
    if not category or category == "UNKNOWN":
        return "Uncategorized"
    
    # Replace underscores and title case
    return category.replace('_', ' ').title()

def format_involvement_label(involvement: str) -> str:
    """
    Format entity involvement type for display.
    
    Args:
        involvement: Involvement enum value (e.g., "DIRECT_PERPETRATOR")
    
    Returns:
        Human-readable label with emoji
    """
    
    involvement_map = {
        "DIRECT_PERPETRATOR": "🔴 Direct Perpetrator",
        "INDIRECT_INVOLVEMENT": "🟡 Indirect Involvement",
        "VICTIM": "🔵 Victim",
        "WITNESS": "⚪ Witness",
        "ASSOCIATE": "🟠 Associate",
        "NO_INVOLVEMENT": "✅ No Involvement",
        "UNKNOWN": "❓ Unknown"
    }
    
    return involvement_map.get(involvement, f"❓ {involvement}")

def format_resolution_method(method: str) -> str:
    """
    Format conflict resolution method for display.
    
    Args:
        method: Resolution method enum value
    
    Returns:
        Human-readable description
    """
    
    method_descriptions = {
        "no_conflict": "✅ No Conflict - Single Classification",
        "confidence_based": "📊 Confidence-Based Resolution",
        "reasoning_arbitration": "🤖 LLM Arbitration",
        "conservative_default": "🛡️ Conservative Default",
        "external_search_context": "🔍 External Search Validation",
        "human_review_required": "👤 Requires Human Review",
        "low_confidence_agreement": "⚠️ Low Confidence Agreement",
        "external_validation": "✓ Externally Validated",
        "external_context_analysis": "🔎 External Context Analysis"
    }
    
    return method_descriptions.get(method, method.replace('_', ' ').title())

def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.
    
    Args:
        text: Input text
        max_length: Maximum length before truncation
        suffix: Suffix to add when truncated
    
    Returns:
        Truncated text
    """
    
    if not text or len(text) <= max_length:
        return text
    
    return text[:max_length].rsplit(' ', 1)[0] + suffix

def safe_get_nested(data: Dict[str, Any], *keys, default=None) -> Any:
    """
    Safely get nested dictionary values.
    
    Args:
        data: Dictionary to search
        *keys: Sequence of keys to traverse
        default: Default value if key path doesn't exist
    
    Returns:
        Value at key path or default
    
    Example:
        safe_get_nested(data, 'classified_article', 'article_title', default='No title')
    """
    
    result = data
    for key in keys:
        if isinstance(result, dict) and key in result:
            result = result[key]
        else:
            return default
    return result

def extract_article_title(article: Dict[str, Any]) -> str:
    """
    Extract article title from nested structure.
    Handles both top-level and nested 'classified_article' structures.
    
    Args:
        article: Article dictionary
    
    Returns:
        Article title or 'Untitled'
    """
    
    # Try top level first
    if 'article_title' in article:
        return article['article_title']
    
    # Try nested classified_article
    classified = article.get('classified_article', {})
    if isinstance(classified, dict) and 'article_title' in classified:
        return classified['article_title']
    
    return 'Untitled Article'

def extract_is_adverse(article: Dict[str, Any]) -> bool:
    """
    Extract is_deemed_adverse flag from nested structure.
    Handles both top-level and nested structures.
    
    Args:
        article: Article dictionary
    
    Returns:
        True if article is deemed adverse
    """
    
    # Check top level first
    if 'is_deemed_adverse' in article:
        return article['is_deemed_adverse']
    
    # Check nested classified_article
    classified = article.get('classified_article', {})
    if isinstance(classified, dict) and 'is_deemed_adverse' in classified:
        return classified['is_deemed_adverse']
    
    return False

def get_severity_color(severity: str) -> str:
    """
    Get color code for conflict severity.
    
    Args:
        severity: Severity level (CRITICAL, HIGH, MEDIUM, LOW)
    
    Returns:
        Hex color code
    """
    
    severity_colors = {
        "CRITICAL": "#8b0000",  # Dark red
        "HIGH": "#ff4b4b",      # Red
        "MEDIUM": "#ffaa00",    # Orange
        "LOW": "#ffd700"        # Yellow
    }
    
    return severity_colors.get(severity, "#666666")

def format_timestamp(timestamp_str: str) -> str:
    """
    Format ISO timestamp string to readable format.
    
    Args:
        timestamp_str: ISO format timestamp
    
    Returns:
        Human-readable timestamp
    """
    
    try:
        dt = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        return dt.strftime('%Y-%m-%d %H:%M:%S')
    except:
        return timestamp_str

def calculate_statistics(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculate key statistics from analysis results.
    
    Args:
        results: Analysis results dictionary
    
    Returns:
        Dictionary of calculated statistics
    """
    
    classifications = results.get('classifications', [])
    
    total_articles = len(classifications)
    adverse_articles = [a for a in classifications if extract_is_adverse(a)]
    adverse_count = len(adverse_articles)
    
    # Calculate average confidence
    confidences = [
        a.get('final_overall_confidence', 0.0) 
        for a in classifications
    ]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    
    # Count by category
    category_counts = {}
    for article in adverse_articles:
        category = article.get('final_adverse_category', 'UNKNOWN')
        category_counts[category] = category_counts.get(category, 0) + 1
    
    # Count by involvement
    involvement_counts = {}
    for article in adverse_articles:
        involvement = article.get('final_entity_involvement', 'UNKNOWN')
        involvement_counts[involvement] = involvement_counts.get(involvement, 0) + 1
    
    # Risk level
    risk_level, risk_color = format_risk_level(adverse_count, total_articles)
    
    return {
        'total_articles': total_articles,
        'adverse_count': adverse_count,
        'clean_count': total_articles - adverse_count,
        'adverse_percentage': (adverse_count / total_articles * 100) if total_articles > 0 else 0,
        'average_confidence': avg_confidence,
        'risk_level': risk_level,
        'risk_color': risk_color,
        'category_counts': category_counts,
        'involvement_counts': involvement_counts,
        'top_category': max(category_counts.items(), key=lambda x: x[1])[0] if category_counts else None,
        'top_involvement': max(involvement_counts.items(), key=lambda x: x[1])[0] if involvement_counts else None
    }

def validate_entity_name(entity_name: str) -> tuple[bool, Optional[str]]:
    """
    Validate entity name input.
    
    Args:
        entity_name: Entity name to validate
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    
    if not entity_name or not entity_name.strip():
        return (False, "Entity name cannot be empty")
    
    if len(entity_name) < 2:
        return (False, "Entity name must be at least 2 characters")
    
    if len(entity_name) > 200:
        return (False, "Entity name must be less than 200 characters")
    
    # Check for suspicious patterns (basic validation)
    suspicious_patterns = ['<script', 'javascript:', 'onclick=']
    if any(pattern in entity_name.lower() for pattern in suspicious_patterns):
        return (False, "Invalid characters detected in entity name")
    
    return (True, None)

def format_error_message(error: Exception) -> str:
    """
    Format exception for user-friendly display.
    
    Args:
        error: Exception object
    
    Returns:
        User-friendly error message
    """
    
    error_str = str(error)
    
    # Map common errors to friendly messages
    if "API key" in error_str or "authentication" in error_str.lower():
        return "⚠️ API authentication failed. Please check your API keys."
    
    if "timeout" in error_str.lower():
        return "⏱️ Request timed out. Please try again."
    
    if "rate limit" in error_str.lower():
        return "🚦 Rate limit exceeded. Please wait a moment and try again."
    
    if "validation" in error_str.lower():
        return f"❌ Input validation failed: {error_str}"
    
    # Return original error for unknown cases
    return f"❌ An error occurred: {error_str}"

def create_download_filename(entity_name: str, file_type: str) -> str:
    """
    Create standardized filename for downloads.
    
    Args:
        entity_name: Entity name
        file_type: File extension (json, csv, txt)
    
    Returns:
        Formatted filename
    """
    
    # Sanitize entity name for filename
    safe_name = "".join(c for c in entity_name if c.isalnum() or c in (' ', '-', '_'))
    safe_name = safe_name.replace(' ', '_')[:50]  # Limit length
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    return f"adverse_media_{safe_name}_{timestamp}.{file_type}"

def get_color_for_category(category: str) -> str:
    """
    Get consistent color for adverse media category.
    
    Args:
        category: Category name
    
    Returns:
        Hex color code
    """
    
    category_colors = {
        "FINANCIAL_CRIME": "#ff4b4b",
        "CORRUPTION": "#8b0000",
        "FRAUD": "#ff6b6b",
        "MONEY_LAUNDERING": "#d32f2f",
        "TERRORISM": "#000000",
        "HUMAN_RIGHTS": "#9c27b0",
        "SANCTIONS": "#ff9800",
        "REGULATORY": "#ffc107",
        "LEGAL": "#2196f3",
        "REPUTATIONAL": "#ffeb3b",
        "OTHER": "#9e9e9e",
        "UNKNOWN": "#757575"
    }
    
    return category_colors.get(category, "#666666")

def format_list_with_bullets(items: list, max_items: int = 5) -> str:
    """
    Format list as bullet points with truncation.
    
    Args:
        items: List of items to format
        max_items: Maximum items to show before truncation
    
    Returns:
        Formatted string with bullets
    """
    
    if not items:
        return "None"
    
    visible_items = items[:max_items]
    formatted = "\n".join([f"• {item}" for item in visible_items])
    
    if len(items) > max_items:
        formatted += f"\n• ... and {len(items) - max_items} more"
    
    return formatted

def get_agent_display_name(agent_name: str) -> str:
    """
    Convert internal agent names to user-friendly display names.
    Based on your actual workflow output.
    """
    agent_map = {
        'entity_disambiguation_agent': '🔍 Entity Disambiguation',
        'search_agent': '🔎 Search Strategy',
        'classification_agent': '📝 Classification',
        'conflict_resolution_agent': '⚖️ Conflict Resolution',
    }
    return agent_map.get(agent_name, f'🤖 {agent_name}')

def calculate_workflow_progress(completed_agents: list, current_agent: str = None) -> tuple[float, str]:
    """
    Calculate workflow progress based on completed agents.
    
    Args:
        completed_agents: List of completed agent names
        current_agent: Currently executing agent name
    
    Returns:
        Tuple of (progress_fraction, display_message)
    """
    # Define workflow sequence (from your workflow.py)
    workflow_sequence = [
        'entity_disambiguation_agent',
        'search_agent',
        'classification_agent',
        'conflict_resolution_agent'
    ]
    
    total_agents = len(workflow_sequence)
    completed_count = len(completed_agents)
    
    # Calculate progress
    if current_agent and current_agent not in completed_agents:
        # Currently executing agent counts as partial progress
        progress = (completed_count + 0.5) / total_agents
    else:
        progress = completed_count / total_agents
    
    # Generate display message
    if current_agent:
        display_name = get_agent_display_name(current_agent)
        message = f"{display_name} ({completed_count + 1}/{total_agents})"
    elif completed_count == total_agents:
        message = "✅ Analysis Complete"
    else:
        message = f"Processing... ({completed_count}/{total_agents} agents completed)"
    
    return (progress, message)