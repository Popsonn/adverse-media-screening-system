"""
Reusable UI components for the Streamlit application.
Contains widgets for input forms, progress tracking, and results display.
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime
import json

def render_entity_input_form() -> Optional[Dict[str, Any]]:
    """
    Render the entity input form with context fields.
    
    Returns:
        Dict with entity_name, entity_context, additional_context or None
    """
    
    with st.form("entity_input_form"):
        # Basic entity information
        entity_name = st.text_input(
            "Entity Name *",
            placeholder="e.g., John Smith, Acme Corporation",
            help="Enter the name of the person or organization to screen"
        )
        
        entity_context = st.text_area(
            "Basic Context (Optional)",
            placeholder="e.g., CEO of TechCorp, Former government official",
            help="Provide any known context about the entity",
            height=100
        )
        
        # Additional context (expandable)
        with st.expander("➕ Additional Context (Optional)", expanded=False):
            st.markdown("*Provide additional details to improve entity disambiguation*")
            
            col1, col2 = st.columns(2)
            
            with col1:
                dob = st.text_input("Date of Birth", placeholder="YYYY-MM-DD")
                occupation = st.text_input("Occupation", placeholder="e.g., Software Engineer")
                nationality = st.text_input("Nationality", placeholder="e.g., United States")
            
            with col2:
                location = st.text_input("Location", placeholder="e.g., San Francisco, CA")
                organization = st.text_input("Organization", placeholder="e.g., Google Inc.")
                other_info = st.text_input("Other Identifiers", placeholder="Any other relevant info")
        
        # Submit button
        submitted = st.form_submit_button("Continue", type="primary", use_container_width=True)
        
        if submitted:
            if not entity_name:
                st.error("⚠️ Entity name is required")
                return None
            
            # Build additional context dict
            additional_context = {}
            if dob:
                additional_context['date_of_birth'] = dob
            if occupation:
                additional_context['occupation'] = occupation
            if nationality:
                additional_context['nationality'] = nationality
            if location:
                additional_context['location'] = location
            if organization:
                additional_context['organization'] = organization
            if other_info:
                additional_context['other_identifiers'] = other_info
            
            return {
                'entity_name': entity_name,
                'entity_context': entity_context,
                'additional_context': additional_context if additional_context else None
            }
    
    return None

def render_agent_progress(current_agent: str):
    """
    Render real-time agent progress indicator.
    
    Args:
        current_agent: Name of currently executing agent
    """
    
    agents = [
        "Entity Disambiguation",
        "Search Strategy", 
        "Classification",
        "Conflict Resolution"
    ]
    
    st.markdown("### 🤖 Agent Activity")
    
    # Progress bar
    current_idx = agents.index(current_agent) if current_agent in agents else 0
    progress = (current_idx + 1) / len(agents)
    st.progress(progress)
    
    # Agent status cards
    cols = st.columns(4)
    
    for i, (col, agent) in enumerate(zip(cols, agents)):
        with col:
            if i < current_idx:
                st.success(f"✅ {agent}")
            elif i == current_idx:
                st.info(f"⏳ {agent}")
            else:
                st.text(f"⏸️ {agent}")

def render_results_dashboard(results: Dict[str, Any]):
    """
    Render comprehensive results dashboard.
    
    Args:
        results: Analysis results dictionary from main.py
    """
    
    entity_name = results.get('entity_name', 'Unknown')
    status = results.get('status', 'UNKNOWN')
    
    # Header
    st.markdown(f"## 📊 Analysis Results: {entity_name}")
    
    # Status-specific rendering
    if status == "CLEAN":
        render_clean_entity_results(results)
    elif status == "COMPLETED":
        render_completed_analysis_results(results)
    elif status == "NEEDS_CONTEXT":
        render_context_request(results)
    elif status == "MANUAL_REVIEW":
        render_manual_review_needed(results)
    elif status == "FAILED":
        render_failed_analysis(results)
    else:
        st.warning(f"⚠️ Unknown status: {status}")
    
    # Processing logs (expandable)
    render_processing_logs(results)
    
    # Export options
    render_export_options(results)

def render_clean_entity_results(results: Dict[str, Any]):
    """Render results for clean entities"""
    
    st.success("✅ **Entity appears clean - No adverse media found**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Risk Level", "CLEAN", delta="No Risk")
    
    with col2:
        search_count = results.get('search_results_count', 0)
        st.metric("Sources Searched", search_count)
    
    with col3:
        st.metric("Adverse Articles", 0, delta="0 found")
    
    # Show final assessment
    final_assessment = results.get('final_assessment', {})
    if final_assessment:
        st.markdown("#### 📝 Assessment Details")
        st.info(final_assessment.get('assessment_summary', 'No adverse content detected'))

def render_completed_analysis_results(results: Dict[str, Any]):
    """Render results for completed analyses with findings"""
    
    classifications = results.get('classifications', [])
    
    # Calculate metrics
    total_articles = len(classifications)
    adverse_articles = [a for a in classifications if a.get('is_deemed_adverse', False)]
    adverse_count = len(adverse_articles)
    
    # Overall risk assessment
    if adverse_count == 0:
        st.success("✅ **No adverse media found after detailed analysis**")
        risk_level = "LOW"
        risk_color = "green"
    elif adverse_count <= 2:
        st.warning("⚠️ **Limited adverse media found - Review recommended**")
        risk_level = "MEDIUM"
        risk_color = "orange"
    else:
        st.error("🚨 **Significant adverse media found - Action required**")
        risk_level = "HIGH"
        risk_color = "red"
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Risk Level", risk_level)
    
    with col2:
        st.metric("Total Articles", total_articles)
    
    with col3:
        st.metric("Adverse Articles", adverse_count, delta=f"{(adverse_count/total_articles*100):.0f}%" if total_articles > 0 else "0%")
    
    with col4:
        search_count = results.get('search_results_count', 0)
        st.metric("Sources Searched", search_count)
    
    # Articles table
    if classifications:
        st.markdown("### 📰 Article Analysis")
        render_articles_table(classifications)
    
    # Category breakdown
    if adverse_articles:
        st.markdown("### 📊 Category Breakdown")
        render_category_breakdown(adverse_articles)

def render_articles_table(classifications: List[Dict[str, Any]]):
    """Render table of classified articles"""
    
    # Prepare data for table
    table_data = []
    
    for article in classifications:
        # Handle nested structure
        classified_article = article.get('classified_article', {})
        
        title = classified_article.get('article_title', 'No title')
        link = classified_article.get('article_link', '#')
        
        # Check top-level first, then nested
        is_adverse = article.get('is_deemed_adverse', False)
        if not is_adverse:
            is_adverse = classified_article.get('is_deemed_adverse', False)
        
        final_involvement = article.get('final_entity_involvement', 'UNKNOWN')
        final_category = article.get('final_adverse_category', 'UNKNOWN')
        confidence = article.get('final_overall_confidence', 0.0)
        
        table_data.append({
            'Status': '🚨 Adverse' if is_adverse else '✅ Clean',
            'Title': title[:60] + '...' if len(title) > 60 else title,
            'Involvement': final_involvement,
            'Category': final_category,
            'Confidence': f"{confidence:.0%}",
            'Link': link
        })
    
    # Create DataFrame
    df = pd.DataFrame(table_data)
    
    # Display with styling
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Link": st.column_config.LinkColumn("Source"),
        }
    )
    
    # Detailed view expanders
    st.markdown("#### 🔍 Detailed Analysis")
    for i, article in enumerate(classifications):
        classified_article = article.get('classified_article', {})
        title = classified_article.get('article_title', f'Article {i+1}')
        
        is_adverse = article.get('is_deemed_adverse', False)
        if not is_adverse:
            is_adverse = classified_article.get('is_deemed_adverse', False)
        
        badge = "🚨 ADVERSE" if is_adverse else "✅ CLEAN"
        
        with st.expander(f"{badge} | {title}", expanded=False):
            render_article_details(article)

def render_article_details(article: Dict[str, Any]):
    """Render detailed article information"""
    
    classified_article = article.get('classified_article', {})
    
    # Basic info
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Final Classification**")
        st.write(f"Involvement: {article.get('final_entity_involvement', 'N/A')}")
        st.write(f"Category: {article.get('final_adverse_category', 'N/A')}")
        st.write(f"Confidence: {article.get('final_overall_confidence', 0):.0%}")
    
    with col2:
        st.markdown("**Resolution Details**")
        st.write(f"Method: {article.get('resolution_method', 'N/A')}")
        
        conflict_severity = article.get('conflict_severity')
        if conflict_severity:
            st.write(f"Conflict Severity: {conflict_severity}")
    
    # Reasoning
    resolution_reasoning = article.get('resolution_reasoning')
    if resolution_reasoning:
        st.markdown("**Resolution Reasoning**")
        st.info(resolution_reasoning)
    
    # Article text preview
    raw_text = classified_article.get('raw_article_text', '')
    if raw_text:
        st.markdown("**Article Preview**")
        st.text_area("Content", raw_text[:500] + "..." if len(raw_text) > 500 else raw_text, height=150, disabled=True)

def render_category_breakdown(adverse_articles: List[Dict[str, Any]]):
    """Render visual breakdown of adverse categories"""
    
    # Count categories
    categories = {}
    for article in adverse_articles:
        category = article.get('final_adverse_category', 'UNKNOWN')
        categories[category] = categories.get(category, 0) + 1
    
    # Display as metrics
    cols = st.columns(min(len(categories), 4))
    for col, (category, count) in zip(cols, categories.items()):
        with col:
            st.metric(category.replace('_', ' ').title(), count)

def render_context_request(results: Dict[str, Any]):
    """Render context request interface WITH INPUT FORM"""
    
    st.warning("📝 **Additional Context Required**")
    
    context_request = results.get('context_request', {})
    message = context_request.get('message', 'Additional context needed for entity identification')
    workflow_id = context_request.get('workflow_id')
    
    st.info(message)
    
    # Show what was found
    col1, col2 = st.columns(2)
    with col1:
        candidates = context_request.get('candidates_found', 0)
        st.metric("Potential Matches Found", candidates)
    
    with col2:
        confidence = context_request.get('top_candidate_confidence', 0.0)
        st.metric("Top Match Confidence", f"{confidence:.0%}")
    
    # Suggested fields
    suggested = context_request.get('suggested_fields', [])
    if suggested:
        st.markdown("**Please provide:**")
        for field in suggested:
            st.write(f"• {field.replace('_', ' ').title()}")
    
    # ✅ NEW: Form to collect additional context
    st.markdown("---")
    st.markdown("### 📝 Provide Additional Context")
    
    with st.form("additional_context_form"):
        additional_context = {}
        
        # Dynamically create inputs based on suggested fields
        if suggested:
            for field in suggested:
                field_label = field.replace('_', ' ').title()
                value = st.text_input(field_label, key=f"context_{field}")
                if value:
                    additional_context[field] = value
        else:
            # If no specific fields suggested, show common ones
            dob = st.text_input("Date of Birth", placeholder="YYYY-MM-DD")
            occupation = st.text_input("Occupation", placeholder="e.g., Software Engineer")
            location = st.text_input("Location", placeholder="e.g., San Francisco, CA")
            nationality = st.text_input("Nationality", placeholder="e.g., United States")
            organization = st.text_input("Organization", placeholder="e.g., Google Inc.")
            
            if dob: additional_context['date_of_birth'] = dob
            if occupation: additional_context['occupation'] = occupation
            if location: additional_context['location'] = location
            if nationality: additional_context['nationality'] = nationality
            if organization: additional_context['organization'] = organization
        
        # Free-form context option
        st.markdown("**Or provide any additional information:**")
        free_form_context = st.text_area("Additional Context", height=100)
        
        submitted = st.form_submit_button("🔄 Resume Analysis", type="primary")
        
        if submitted:
            # Validate that some context was provided
            if not additional_context and not free_form_context:
                st.error("⚠️ Please provide at least some additional context")
                return
            
            # If free-form provided, add it
            if free_form_context:
                additional_context['additional_info'] = free_form_context
            
            # Store in session state for resume
            st.session_state.resume_workflow_id = workflow_id
            st.session_state.resume_context = additional_context
            st.session_state.needs_resume = True
            st.session_state.resume_entity = results.get('entity_name')
            st.rerun()

def render_manual_review_needed(results: Dict[str, Any]):
    """Render manual review notification"""
    
    st.warning("👤 **Manual Review Required**")
    
    review_reasons = results.get('workflow_metadata', {}).get('review_reasons', [])
    
    if review_reasons:
        st.markdown("**Review Reasons:**")
        for reason in review_reasons:
            st.write(f"• {reason}")
    else:
        st.info("The analysis requires manual review due to complexity or conflicts.")

def render_failed_analysis(results: Dict[str, Any]):
    """Render failed analysis information"""
    
    st.error("❌ **Analysis Failed**")
    
    errors = results.get('workflow_metadata', {}).get('errors', [])
    
    if errors:
        st.markdown("**Errors Encountered:**")
        for error in errors:
            with st.expander(f"Error: {error.get('agent_name', 'Unknown agent')}", expanded=True):
                st.code(error.get('error', 'Unknown error'))

def render_processing_logs(results: Dict[str, Any]):
    """Render processing logs in expandable section"""
    
    logs = results.get('processing_logs', [])
    
    if logs:
        with st.expander("📋 Processing Logs", expanded=False):
            for log in logs:
                st.text(log)

def render_export_options(results: Dict[str, Any]):
    """Render export/download options"""
    
    st.markdown("---")
    st.markdown("### 💾 Export Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # JSON export
        json_data = json.dumps(results, indent=2, default=str)
        st.download_button(
            label="📥 Download JSON",
            data=json_data,
            file_name=f"adverse_media_report_{results.get('entity_name', 'entity')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    with col2:
        # CSV export (articles only)
        classifications = results.get('classifications', [])
        if classifications:
            csv_data = prepare_csv_export(classifications)
            st.download_button(
                label="📥 Download CSV",
                data=csv_data,
                file_name=f"adverse_media_articles_{results.get('entity_name', 'entity')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col3:
        # Summary report (text)
        summary = generate_text_summary(results)
        st.download_button(
            label="📥 Download Summary",
            data=summary,
            file_name=f"adverse_media_summary_{results.get('entity_name', 'entity')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )

def prepare_csv_export(classifications: List[Dict[str, Any]]) -> str:
    """Prepare CSV data for export"""
    
    import io
    import csv
    
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Headers
    writer.writerow(['Title', 'Link', 'Is Adverse', 'Involvement', 'Category', 'Confidence', 'Resolution Method'])
    
    # Data rows
    for article in classifications:
        classified_article = article.get('classified_article', {})
        
        is_adverse = article.get('is_deemed_adverse', False)
        if not is_adverse:
            is_adverse = classified_article.get('is_deemed_adverse', False)
        
        writer.writerow([
            classified_article.get('article_title', ''),
            classified_article.get('article_link', ''),
            'Yes' if is_adverse else 'No',
            article.get('final_entity_involvement', ''),
            article.get('final_adverse_category', ''),
            f"{article.get('final_overall_confidence', 0):.2%}",
            article.get('resolution_method', '')
        ])
    
    return output.getvalue()

def generate_text_summary(results: Dict[str, Any]) -> str:
    """Generate text summary report"""
    
    entity_name = results.get('entity_name', 'Unknown')
    status = results.get('status', 'UNKNOWN')
    classifications = results.get('classifications', [])
    
    adverse_count = sum(1 for a in classifications if a.get('is_deemed_adverse', False))
    
    summary = f"""
ADVERSE MEDIA SCREENING REPORT
================================

Entity: {entity_name}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Status: {status}

SUMMARY
-------
Total Articles Analyzed: {len(classifications)}
Adverse Articles Found: {adverse_count}
Risk Level: {'HIGH' if adverse_count > 2 else 'MEDIUM' if adverse_count > 0 else 'LOW'}

"""
    
    if adverse_count > 0:
        summary += "\nADVERSE ARTICLES\n" + "-" * 50 + "\n\n"
        
        for i, article in enumerate(classifications):
            if article.get('is_deemed_adverse', False):
                classified_article = article.get('classified_article', {})
                title = classified_article.get('article_title', 'No title')
                link = classified_article.get('article_link', 'No link')
                category = article.get('final_adverse_category', 'Unknown')
                involvement = article.get('final_entity_involvement', 'Unknown')
                
                summary += f"{i+1}. {title}\n"
                summary += f"   Category: {category}\n"
                summary += f"   Involvement: {involvement}\n"
                summary += f"   Source: {link}\n\n"
    
    return summary

def render_sidebar_config():
    """Render sidebar configuration options"""
    
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        st.markdown("### System Info")
        st.info("🤖 Multi-Agent System\n\n4 specialized AI agents working together")
        
        # Agent details
        with st.expander("🔍 Agent Details"):
            st.markdown("""
            **1. Entity Disambiguation**
            - Identifies correct entity
            - Handles name ambiguity
            
            **2. Search Strategy**
            - Finds relevant sources
            - Quality filtering
            
            **3. Classification**
            - Dual-LLM analysis
            - Conflict detection
            
            **4. Conflict Resolution**
            - Resolves disagreements
            - Final assessment
            """)
        
        st.markdown("---")
        st.markdown("### 📚 Help & Resources")
        
        if st.button("📖 User Guide"):
            st.info("Entity screening system for KYC/AML compliance. Enter entity details and run analysis.")
        
        if st.button("🐛 Report Issue"):
            st.info("Contact: support@example.com")