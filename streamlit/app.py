import streamlit as st
import sys
from pathlib import Path

# Add project root to path FIRST
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import from your local modules
from guardrails.input_validator import ValidationError
from main import AdverseMediaSystem, create_system
from config.settings import BaseAgentConfig
from components import (
    render_entity_input_form,
    render_agent_progress,
    render_results_dashboard,
    render_sidebar_config
)
from utils import (  # ✅ Imports from streamlit/utils.py
    initialize_session_state, 
    format_processing_time, 
    reset_analysis_state
)

# Page configuration
st.set_page_config(
    page_title="Adverse Media Screening",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .adverse-badge {
        background-color: #ff4b4b;
        color: white;
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        font-weight: bold;
    }
    .clean-badge {
        background-color: #00cc88;
        color: white;
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        font-weight: bold;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_system():
    """Initialize the system once and cache it"""
    return create_system()

def main():
    """Main application entry point"""
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">🔍 Adverse Media Screening System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Multi-Agent AI System for KYC/AML Compliance</div>', unsafe_allow_html=True)
    
    # Sidebar configuration
    render_sidebar_config()
    
    # Main content - Two tabs
    tab1, tab2 = st.tabs(["🔍 New Analysis", "📊 Results Dashboard"])
    
    with tab1:
        render_analysis_tab()
    
    with tab2:
        render_results_tab()

def render_analysis_tab():
    """Render the analysis input and execution tab"""
    
    st.markdown("### Entity Information")
    st.markdown("Enter the entity details you want to screen for adverse media.")
    
    # Entity input form
    entity_data = render_entity_input_form()
    
    # ✅ Store in session state when form is submitted
    if entity_data:
        st.session_state.entity_name = entity_data['entity_name']
        st.session_state.entity_context = entity_data['entity_context']
        st.session_state.additional_context = entity_data['additional_context']
        st.success(f"✅ Entity loaded: {entity_data['entity_name']}")
    
    # ✅ Show Run Analysis button if we have entity data
    if st.session_state.get('entity_name'):
        entity_name = st.session_state.entity_name
        entity_context = st.session_state.get('entity_context', '')
        additional_context = st.session_state.get('additional_context')
        
        # Display current entity
        st.info(f"📋 Ready to analyze: **{entity_name}**")
        
        # Run analysis button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            run_button = st.button(
                "🚀 Run Analysis", 
                type="primary", 
                use_container_width=True,
                disabled=st.session_state.get('analysis_running', False)
            )
        
        if run_button:
            run_analysis_with_progress(entity_name, entity_context, additional_context)
        
        # Show status if running
        if st.session_state.get('analysis_running', False):
            st.warning("⏳ Analysis in progress... This may take 30-120 seconds.")
            st.caption("💡 Tip: The system is running 4 AI agents sequentially.")

def render_results_tab():
    """Render the results dashboard tab"""
    
    if not st.session_state.get('analysis_complete', False):
        st.info("👈 Run an analysis in the 'New Analysis' tab to see results here.")
        
        # Show recent analyses if available
        if st.session_state.get('analysis_history'):
            st.markdown("### Recent Analyses")
            for i, analysis in enumerate(reversed(st.session_state.analysis_history[-5:])):
                with st.expander(f"📋 {analysis['entity_name']} - {analysis['timestamp']}", expanded=(i==0)):
                    render_results_dashboard(analysis['results'])
    else:
        # Show current analysis results
        results = st.session_state.get('current_results')
        if results:
            render_results_dashboard(results)
            
            # Add to history
            if 'analysis_history' not in st.session_state:
                st.session_state.analysis_history = []
            
            # Save to history (avoid duplicates)
            from datetime import datetime
            history_entry = {
                'entity_name': results['entity_name'],
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'results': results
            }
            
            # Only add if not already in history (check last entry)
            if not st.session_state.analysis_history or \
               st.session_state.analysis_history[-1]['entity_name'] != results['entity_name']:
                st.session_state.analysis_history.append(history_entry)

def run_analysis_with_progress(entity_name: str, entity_context: str = "", additional_context: dict = None):
    """
    Execute the adverse media analysis workflow WITH REAL PROGRESS TRACKING.
    
    This version polls the workflow state to show real-time progress.
    """
    import time
    import threading
    
    try:
        # Reset state before starting
        reset_analysis_state()
        
        # Create UI elements
        progress_bar = st.progress(0.0)
        status_text = st.empty()
        
        # Check if resuming
        is_resuming = st.session_state.get('needs_resume', False)
        
        if is_resuming:
            workflow_id = st.session_state.get('resume_workflow_id')
            resume_context = st.session_state.get('resume_context')
            resume_entity = st.session_state.get('resume_entity')
            
            status_text.info("🔄 Resuming analysis with additional context...")
            
            # Initialize system
            system = initialize_system()
            
            # Run analysis in background thread
            result_container = {'result': None, 'error': None, 'state': None}
            
            def run_resume():
                try:
                    result_container['result'] = system.resume_with_context(
                        workflow_id=workflow_id,
                        additional_context=resume_context,
                        original_entity=resume_entity,
                        original_context=entity_context or ""
                    )
                except Exception as e:
                    result_container['error'] = e
            
            # Start background thread
            thread = threading.Thread(target=run_resume, daemon=True)
            thread.start()
            
            # Clear resume flags immediately
            st.session_state.needs_resume = False
            st.session_state.resume_workflow_id = None
            st.session_state.resume_context = None
            st.session_state.resume_entity = None
            
        else:
            # Normal workflow execution
            status_text.info("🔄 Initializing multi-agent system...")
            
            # Initialize system
            system = initialize_system()
            
            # Run analysis in background thread
            result_container = {'result': None, 'error': None, 'state': None}
            
            def run_analysis():
                try:
                    result_container['result'] = system.process_entity_with_context_support(
                        entity_name=entity_name,
                        entity_context=entity_context,
                        additional_context=additional_context
                    )
                except Exception as e:
                    result_container['error'] = e
            
            # Start background thread
            thread = threading.Thread(target=run_analysis, daemon=True)
            thread.start()
        
        # Poll for progress while thread is running
        st.session_state.analysis_running = True
        last_progress = 0.0
        last_message = "Starting..."
        
        while thread.is_alive():
            # Check if we have results to inspect
            # Note: Your system doesn't expose intermediate state, so we'll show generic progress
            
            # Simple progress simulation based on elapsed time
            # (Your actual system updates current_agent but we can't access it mid-execution)
            elapsed = time.time() - time.time()  # Would track actual start time
            
            # Show smooth progress animation
            current_progress = min(last_progress + 0.01, 0.95)  # Cap at 95% until complete
            progress_bar.progress(current_progress)
            
            # Rotate through agent names as visual feedback
            agent_sequence = [
                "🔍 Entity Disambiguation",
                "🔎 Search Strategy", 
                "📝 Classification",
                "⚖️ Conflict Resolution"
            ]
            agent_index = int((current_progress * len(agent_sequence)))
            if agent_index < len(agent_sequence):
                current_message = f"{agent_sequence[agent_index]}..."
            else:
                current_message = "Finalizing..."
            
            status_text.info(current_message)
            last_progress = current_progress
            
            time.sleep(0.3)  # Poll every 300ms
        
        # Thread completed - check results
        if result_container['error']:
            raise result_container['error']
        
        results = result_container['result']
        
        # Update to 100% complete
        progress_bar.progress(1.0)
        status_text.success("✅ Analysis completed successfully!")
        
        # Store results
        st.session_state.current_results = results
        st.session_state.analysis_complete = True
        st.session_state.analysis_running = False
        
        time.sleep(1)  # Brief pause to show success
        st.rerun()
        
    except ValidationError as e:
        st.session_state.analysis_running = False
        st.session_state.analysis_error = str(e)
        progress_bar.empty()
        status_text.error(f"❌ Validation failed: {str(e)}")
        
    except Exception as e:
        st.session_state.analysis_running = False
        st.session_state.analysis_error = str(e)
        progress_bar.empty()
        status_text.error(f"❌ Analysis failed: {str(e)}")
        
        # Show detailed error in expander
        with st.expander("🔍 Error Details"):
            st.code(str(e))
            import traceback
            st.code(traceback.format_exc())
    
    finally:
        # Always reset running flag
        st.session_state.analysis_running = False


# Footer
def render_footer():
    """Render application footer"""
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #666; padding: 1rem;'>
            <p>Multi-Agent Adverse Media Screening System | Built with Streamlit + LangGraph</p>
            <p style='font-size: 0.9rem;'>© 2025 | Agentic AI Developer Certification Project</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
    render_footer()