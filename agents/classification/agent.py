import dspy
import logging
from typing import Literal, List, Dict, Optional, Callable
from dspy import Signature, ChainOfThought, Predict
from dspy.signatures import InputField, OutputField
from dataclasses import dataclass

from core.base_agent import BaseDSPyAgent, AgentMetrics
from core.state import AdverseMediaState, AgentStatus
from core.exceptions import (
    AgentExecutionError, 
    AgentConfigurationError, 
    DSPyExecutionError,
    ErrorSeverity
)
from config.settings import BaseAgentConfig
from services.llm_service import LLMService
from config.settings import ClassificationAgentConfig
from agents.classification.modules import AdverseMediaArticleClassifier 
from models.results import dict_to_classified_article_result

# ✅ Validation imports (using convenience function)
from guardrails.output_validator import validate_llm_classification
from guardrails.validation_rules import get_default_config, ValidationRuleConfig
from guardrails.bias_checker import check_classification_bias  



class ClassificationAgent(BaseDSPyAgent):
    """
    Agent responsible for classifying articles using one or two LLMs.
    ✅ Integrated output validation guardrails with per-LLM validation.
    """
    
    def __init__(self, 
                 config: ClassificationAgentConfig, 
                 logger: logging.Logger,
                 llm_service: LLMService,
                 validation_config: Optional[ValidationRuleConfig] = None):
        """
        Initialize the ClassificationAgent with dependency injection.
        
        Args:
            config: ClassificationAgentConfig instance
            logger: Logger instance
            llm_service: LLM service providing access to configured models
            validation_config: Optional validation configuration (uses defaults if None)
        """
        super().__init__(config, logger, llm_service=llm_service)
        self._validate_configuration()
        
        self.llm_service = llm_service
        self.config: ClassificationAgentConfig = config

        # ✅ FIX 1: Only store config, remove unused validator instances
        self.validation_config = validation_config or get_default_config()
        self.logger.info("✅ Output validation configured")
        
        # Create classifiers using the service
        self.primary_classifier = AdverseMediaArticleClassifier(
            llm_service=self.llm_service, 
            llm_role=self.config.primary_llm_role
        )
        
        # Create secondary classifier if configured and available
        self.secondary_classifier = None
        if self.config.require_secondary_llm or self._has_secondary_model():
            try:
                self.secondary_classifier = AdverseMediaArticleClassifier(
                    llm_service=self.llm_service, 
                    llm_role=self.config.secondary_llm_role
                )
            except ValueError as e:
                self.logger.warning(f"Secondary LLM role '{self.config.secondary_llm_role}' not available: {e}")
                if self.config.require_secondary_llm:
                    raise AgentConfigurationError(
                        f"Secondary LLM is required but not available: {e}",
                        config_key="require_secondary_llm",
                        agent_name=self.agent_name,
                        severity=ErrorSeverity.CRITICAL
                    )
        
        self.logger.info(f"🔍 SECONDARY LLM DEBUG:")
        self.logger.info(f"  require_secondary_llm = {self.config.require_secondary_llm}")
        self.logger.info(f"  secondary_llm_role = '{self.config.secondary_llm_role}'")
        self.logger.info(f"  _has_secondary_model() = {self._has_secondary_model()}")
        self.logger.info(f"  Available models in service: {list(self.llm_service.models.keys())}")
        self.logger.info(f"  secondary_classifier created = {self.secondary_classifier is not None}")

    def _validate_configuration(self):
        """Validate configuration parameters"""
        if not (0 <= self.config.confidence_threshold <= 1):
            raise AgentConfigurationError(
                f"Confidence threshold must be between 0 and 1, got {self.config.confidence_threshold}",
                config_key="confidence_threshold",
                agent_name=self.agent_name,
                severity=ErrorSeverity.CRITICAL
            )
    
        if self.config.max_classification_errors < 1:
            raise AgentConfigurationError(
                f"Max classification errors must be at least 1, got {self.config.max_classification_errors}",
                config_key="max_classification_errors",
                agent_name=self.agent_name,
                severity=ErrorSeverity.CRITICAL
            )
    
    def _has_secondary_model(self) -> bool:
        """Check if secondary model is available in the service"""
        try:
            self.llm_service.get_model(self.config.secondary_llm_role)
            return True
        except ValueError:
            return False

    def _run_implementation(self, state: AdverseMediaState) -> AdverseMediaState:
        """Main implementation of the classification logic with unified state management."""
        agent_name = "classification_agent"
        state.start_agent(agent_name)
        self._update_agent_status(state, f"Starting classification for entity: {getattr(state, 'entity_name', 'Unknown')}")

        try:
            self._validate_input_state(state)
            
            if not state.entity_name:
                error = AgentConfigurationError(
                    "No entity name provided for classification.",
                    config_key="entity_name",
                    agent_name=agent_name,
                    severity=ErrorSeverity.CRITICAL
                )
                self._handle_error(state, error)
                state.fail_agent(agent_name, error)
                return state
                
            if not state.filtered_search_results:
                self._update_agent_status(state, "No articles received for classification.", "WARNING")
                state.complete_agent(agent_name, AgentStatus.COMPLETED)
                return state

            state.classified_articles = []
            state.classification_errors = 0
            state.classification_metrics = {}
            
            articles_to_process = [
                (i, article_data) for i, article_data in enumerate(state.filtered_search_results)
                if self._should_process_article(article_data, state)
            ]
            
            if not articles_to_process:
                self._update_agent_status(state, "No valid articles found for classification.", "WARNING")
                state.complete_agent(agent_name, AgentStatus.COMPLETED)
                return state
            
            self._process_articles_batch(state, articles_to_process)
            self._finalize_classification_status(state)
            
            state.complete_agent(
                agent_name,
                AgentStatus.COMPLETED,
                output_data={
                    "classified_articles": state.classified_articles,
                    "classification_metrics": state.classification_metrics
                }
            )
            return state
            
        except Exception as e:
            error = AgentExecutionError(
                f"Classification failed: {e}",
                agent_name=agent_name,
                severity=ErrorSeverity.CRITICAL,
                context={"entity_name": getattr(state, 'entity_name', 'unknown')}
            )
            self._handle_error(state, error)
            state.fail_agent(agent_name, error)
            return state

    def _should_process_article(self, article_data, state: AdverseMediaState) -> bool:
        article_content = getattr(article_data, 'content', '').strip()
        article_title = getattr(article_data, 'title', 'Unknown')

        if not article_content:
            if self.config.skip_articles_without_content:
                self._update_agent_status(
                    state,
                    f"Skipping article '{article_title}' due to missing content",
                    "WARNING"
                )
                return False
        return True

    def _process_articles_batch(self, state: AdverseMediaState, articles_to_process: List[tuple]):
        """
        Process articles using BaseAgent's safe processing methods with validation tracking.
        
        ✅ FIX 3: Separate tracking for validation failures vs review requirements
        """
        classification_errors = 0
        validation_failures = 0      # Hard validation failures (critical issues)
        requires_review_count = 0    # Articles needing human review (warnings/low confidence)
        total_processed = 0
        
        for i, article_data in articles_to_process:
            article_title = getattr(article_data, 'title', f'Article {i+1}')
            
            result = self._safe_process_item(
                func=lambda article: self._classify_single_article(state.entity_name, article),
                state=state,
                item=article_data,
                item_id=article_title
            )
            
            if result is not None:
                total_processed += 1
                
                # Track validation failures (critical issues that invalidate output)
                if not result.get("validation_passed", True):
                    validation_failures += 1
                    self.logger.warning(
                        f"⚠️ Validation failed for '{article_title}': "
                        f"{result.get('validation_failure_reason', 'Unknown reason')}"
                    )
                
                # Track human review requirements (may pass validation but need review)
                if result.get("requires_review", False):
                    requires_review_count += 1
                    self.logger.info(f"👁️ Human review required for '{article_title}'")
                
                classified_article = dict_to_classified_article_result(result, state.entity_name)
                state.classified_articles.append(classified_article)
                self._update_agent_status(state, f"Successfully classified: {article_title}")
            else:
                classification_errors += 1
                state.classification_errors += 1
                
                if classification_errors >= self.config.max_classification_errors:
                    error = AgentExecutionError(
                        f"Too many classification errors ({classification_errors}) - stopping processing.",
                        agent_name=self.agent_name,
                        severity=ErrorSeverity.HIGH,
                        context={"max_errors": self.config.max_classification_errors}
                    )
                    self._handle_error(state, error)
                    state.set_review_required("Multiple classification failures", self.agent_name)
                    return
        
        # Store validation metrics
        if hasattr(state, 'classification_metrics'):
            state.classification_metrics["validation_failures"] = validation_failures
            state.classification_metrics["requires_review_count"] = requires_review_count
            state.classification_metrics["total_processed"] = total_processed
            state.classification_metrics["validation_success_rate"] = (
                (total_processed - validation_failures) / total_processed
                if total_processed > 0 else 1.0
            )

    def _classify_single_article(self, entity_name: str, article_data) -> Dict:
        """
        Classify a single article using primary (and optionally secondary) LLM.
        ✅ Validates each LLM output immediately for early failure detection.
        ✅ Checks for bias indicators (name-based, confidence, entity mention patterns).
        """
        article_text = article_data.content
        article_title = getattr(article_data, 'title', 'Unknown')
        article_link = getattr(article_data, 'url', '')
        
        processed_article_text = self._preprocess_article_content(article_text, entity_name)
        
        # PRIMARY LLM CLASSIFICATION + VALIDATION
        primary_analysis = self._execute_with_llm(
            self.primary_classifier,
            entity_name=entity_name,
            article_text=processed_article_text
        )
        
        # Validate primary LLM output immediately
        primary_validation = validate_llm_classification(
            primary_analysis,
            entity_name=entity_name,
            article_text=processed_article_text,
            article_url=article_link,
            config=self.validation_config
        )
        
        # Handle validation failure for primary LLM (early return)
        if not primary_validation.is_valid:
            self.logger.error(
                f"❌ Primary LLM validation failed for '{article_title}': "
                f"{primary_validation.review_reason}"
            )
            
            critical_issues = [i for i in primary_validation.issues 
                            if i.severity.value in ['critical', 'high']]
            for issue in critical_issues:
                self.logger.error(f"  [{issue.severity.value.upper()}] {issue.message}")
            
            return {
                "entity_name": entity_name,
                "article_title": article_title,
                "article_link": article_link,
                "raw_article_text": article_text,
                "processed_article_text": processed_article_text,
                "llm_1_classification": {
                    "entity_involvement": primary_analysis.entity_involvement,
                    "adverse_media_category": primary_analysis.adverse_media_category,
                    "involvement_reasoning": primary_analysis.involvement_reasoning,
                    "category_reasoning": primary_analysis.category_reasoning,
                    "involvement_confidence": primary_analysis.involvement_confidence,
                    "category_confidence": primary_analysis.category_confidence,
                },
                "has_conflict": False,
                "validation_result": primary_validation.to_dict(),
                "validation_passed": False,
                "requires_review": True,
                "validation_failure_reason": primary_validation.review_reason
            }
        
        # Log warnings if any
        if primary_validation.warnings:
            for warning in primary_validation.warnings[:3]:
                self.logger.debug(f"Primary LLM warning: {warning}")
        
        # Build classified_info with primary results
        classified_info = {
            "entity_name": entity_name,
            "article_title": article_title,
            "article_link": article_link,
            "raw_article_text": article_text,
            "processed_article_text": processed_article_text,
            "llm_1_classification": {
                "entity_involvement": primary_analysis.entity_involvement,
                "adverse_media_category": primary_analysis.adverse_media_category,
                "involvement_reasoning": primary_analysis.involvement_reasoning,
                "category_reasoning": primary_analysis.category_reasoning,
                "involvement_confidence": primary_analysis.involvement_confidence,
                "category_confidence": primary_analysis.category_confidence,
            },
            "has_conflict": False,
            "validation_result": primary_validation.to_dict(),
            "validation_passed": True,
            "requires_review": primary_validation.requires_human_review,
            "validation_failure_reason": primary_validation.review_reason or None
        }
        
        # SECONDARY LLM CLASSIFICATION + VALIDATION (if available)
        if self.secondary_classifier:
            try:
                secondary_analysis = self._execute_with_llm(
                    self.secondary_classifier,
                    entity_name=entity_name,
                    article_text=processed_article_text
                )
                self.logger.info(f"✅ SECONDARY CLASSIFICATION SUCCESSFUL for: {article_title}")
                
                # Validate secondary LLM output
                secondary_validation = validate_llm_classification(
                    secondary_analysis,
                    entity_name=entity_name,
                    article_text=processed_article_text,
                    article_url=article_link,
                    config=self.validation_config
                )
                
                if not secondary_validation.is_valid:
                    self.logger.warning(
                        f"⚠️ Secondary LLM validation failed for '{article_title}': "
                        f"{secondary_validation.review_reason}"
                    )
                    
                    classified_info["llm_2_classification"] = {
                        "error": "Validation failed",
                        "status": "validation_failed",
                        "validation_issues": [i.message for i in secondary_validation.issues]
                    }
                    classified_info["requires_review"] = True
                else:
                    classified_info["llm_2_classification"] = {
                        "entity_involvement": secondary_analysis.entity_involvement,
                        "adverse_media_category": secondary_analysis.adverse_media_category,
                        "involvement_reasoning": secondary_analysis.involvement_reasoning,
                        "category_reasoning": secondary_analysis.category_reasoning,
                        "involvement_confidence": secondary_analysis.involvement_confidence,
                        "category_confidence": secondary_analysis.category_confidence,
                    }
                    
                    conflict_info = self._detect_conflicts(primary_analysis, secondary_analysis)
                    classified_info.update(conflict_info)
                    
                    if secondary_validation.requires_human_review:
                        classified_info["requires_review"] = True
            
            except Exception as e:
                self.logger.error(f"❌ SECONDARY LLM FAILED for article '{article_title}': {str(e)}")
                self.logger.warning(
                    f"Secondary LLM failed for article '{article_title}': {str(e)}. "
                    f"Continuing with primary classification only."
                )
                classified_info["llm_2_classification"] = {
                    "error": str(e),
                    "status": "failed",
                    "message": f"Secondary LLM processing failed: {str(e)}"
                }
        
        # ============================================================================
        # 🛡️ BIAS CHECKING (NEW - Added here)
        # ============================================================================
        
        try:
            # Run bias check on classification results
            bias_check = check_classification_bias(
                entity_name=entity_name,
                classification=classified_info["llm_1_classification"],
                article_text=processed_article_text,  # Use processed text (same as LLM saw)
                article_url=article_link,
                secondary_classification=classified_info.get("llm_2_classification") if self.secondary_classifier else None,
                config=self.validation_config
            )
            
            # Add bias check results to classified_info
            classified_info['bias_check'] = bias_check.to_dict()
            
            # If bias indicators found, log them
            if bias_check.has_bias_indicators:
                self.logger.warning(
                    f"⚠️ Bias indicators detected for '{entity_name}' in '{article_title}'"
                )
                
                # Log critical and high severity indicators
                for indicator in bias_check.indicators:
                    if indicator.severity.value in ['critical', 'high']:
                        self.logger.warning(
                            f"  [{indicator.severity.value.upper()}] {indicator.indicator_type.value}: "
                            f"{indicator.message}"
                        )
            
            # If bias check requires human review, update classified_info
            if bias_check.requires_human_review:
                classified_info["requires_review"] = True
                
                # Add bias review reason if no other reason exists
                if not classified_info.get("validation_failure_reason"):
                    classified_info["validation_failure_reason"] = bias_check.review_reason
                else:
                    # Append bias reason to existing reason
                    classified_info["validation_failure_reason"] = (
                        f"{classified_info['validation_failure_reason']}; "
                        f"Bias: {bias_check.review_reason}"
                    )
                
                self.logger.warning(
                    f"👁️ Bias check requires human review for '{entity_name}': "
                    f"{bias_check.review_reason}"
                )
            
            # Log recommendations if any
            if bias_check.recommendations:
                for rec in bias_check.recommendations[:3]:  # First 3 recommendations
                    self.logger.info(f"💡 Bias check recommendation: {rec}")
        
        except Exception as e:
            # Don't let bias checking break classification
            self.logger.error(f"❌ Bias check failed for '{entity_name}': {str(e)}")
            classified_info['bias_check'] = {
                'checked': False,
                'error': str(e),
                'has_bias_indicators': False,
                'requires_human_review': False
            }
        
        # ============================================================================
        # END BIAS CHECKING
        # ============================================================================
        
        # Log final validation status
        if classified_info["requires_review"]:
            self.logger.info(
                f"👁️ Article '{article_title}' flagged for human review: "
                f"{classified_info.get('validation_failure_reason', 'Low confidence or validation warnings')}"
            )
        
        return classified_info
    
    def _preprocess_article_content(self, article_text: str, entity_name: str) -> str:
        """Preprocess article content to stay within token limits while preserving relevance."""
        if not article_text or not article_text.strip():
            return article_text
        
        MAX_TOKENS = 4000
        MAX_CHARS = MAX_TOKENS * 4
        
        if len(article_text) <= MAX_CHARS:
            return article_text
        
        entity_paragraphs = []
        other_paragraphs = []
        
        paragraphs = article_text.split('\n\n')
        entity_name_lower = entity_name.lower()
        
        for para in paragraphs:
            if entity_name_lower in para.lower():
                entity_paragraphs.append(para)
            else:
                other_paragraphs.append(para)
        
        result_text = '\n\n'.join(entity_paragraphs)
        
        for para in other_paragraphs:
            potential_text = result_text + '\n\n' + para
            if len(potential_text) <= MAX_CHARS:
                result_text = potential_text
            else:
                break
        
        if len(result_text) > MAX_CHARS:
            first_part = result_text[:MAX_CHARS//2]
            last_part = result_text[-MAX_CHARS//2:]
            result_text = first_part + "\n\n[... content truncated ...]\n\n" + last_part
        
        if len(result_text) > MAX_CHARS:
            result_text = result_text[:MAX_CHARS-50] + "\n\n[... truncated for length ...]"
        
        self.logger.info(f"Article preprocessed: {len(article_text)} -> {len(result_text)} chars")
        return result_text
    
    def _detect_conflicts(self, primary_analysis, secondary_analysis) -> dict:
        """Detect conflicts between primary and secondary LLM analyses."""
        has_disagreement = (
            primary_analysis.entity_involvement != secondary_analysis.entity_involvement or
            primary_analysis.adverse_media_category != secondary_analysis.adverse_media_category
        )
    
        min_involvement_confidence = min(
            primary_analysis.involvement_confidence, 
            secondary_analysis.involvement_confidence
        )
        min_category_confidence = min(
            primary_analysis.category_confidence, 
            secondary_analysis.category_confidence
        )
    
        has_low_confidence = (
            min_involvement_confidence < self.config.confidence_threshold or
            min_category_confidence < self.config.confidence_threshold
        )
    
        conflict_type = "disagreement" if has_disagreement else ("low_confidence" if has_low_confidence else "none")
    
        return {
            "has_conflict": has_disagreement or has_low_confidence,
            "conflict_type": conflict_type,
            "min_involvement_confidence": min_involvement_confidence,
            "min_category_confidence": min_category_confidence,
            "confidence_details": {
                "primary_involvement": primary_analysis.involvement_confidence,
                "secondary_involvement": secondary_analysis.involvement_confidence,
                "primary_category": primary_analysis.category_confidence,
                "secondary_category": secondary_analysis.category_confidence,
            }
        }

    def _finalize_classification_status(self, state: AdverseMediaState):
        """
        Set final classification status based on results.
        
        ✅ FIX 4: Log both validation metrics (failures and reviews)
        """
        if state.classified_articles:
            self._update_agent_status(
                state, 
                f"Classification completed successfully. Processed {len(state.classified_articles)} articles."
            )
        else:
            self._update_agent_status(state, "Classification completed - no articles processed.", "WARNING")

        total_articles = len(state.classified_articles)
        conflicted_articles = [a for a in state.classified_articles if a.has_conflict]

        if total_articles > 0:
            conflict_stats = {
                "total_articles": total_articles,
                "conflicted_articles": len(conflicted_articles),
                "conflict_rate": len(conflicted_articles) / total_articles,
                "disagreement_conflicts": len([a for a in conflicted_articles if a.conflict_type == "disagreement"]),
                "low_confidence_conflicts": len([a for a in conflicted_articles if a.conflict_type == "low_confidence"])
            }
            
            self.logger.info(f"Classification conflict statistics: {conflict_stats}")
            
            # ✅ Log both validation metrics
            validation_failures = state.classification_metrics.get("validation_failures", 0)
            requires_review = state.classification_metrics.get("requires_review_count", 0)
            validation_success_rate = state.classification_metrics.get("validation_success_rate", 1.0)
            
            self.logger.info(
                f"Validation statistics: {validation_failures} hard failures, "
                f"{requires_review} require review, "
                f"{validation_success_rate:.1%} success rate"
            )
            
            state.classification_metrics.update(conflict_stats)
        else:
            state.classification_metrics = {
                "total_articles": 0, 
                "conflicted_articles": 0, 
                "conflict_rate": 0.0,
                "validation_failures": 0,
                "requires_review_count": 0,
                "validation_success_rate": 1.0
            }

    def get_classification_metrics(self, state: AdverseMediaState = None) -> Dict:
        base_metrics = self.get_metrics()
        available_models = self.llm_service.list_models()
    
        static_metrics = {
            "primary_llm_role": self.config.primary_llm_role,
            "secondary_llm_role": self.config.secondary_llm_role if self.secondary_classifier else None,
            "primary_llm_model": available_models.get(self.config.primary_llm_role, "Unknown"),
            "secondary_llm_model": available_models.get(self.config.secondary_llm_role, "None") if self.secondary_classifier else None,
            "has_secondary_llm": self.secondary_classifier is not None,
            "available_models": list(available_models.keys()),
            "confidence_threshold": self.config.confidence_threshold,
        }
    
        dynamic_metrics = {}
        if state and hasattr(state, 'classification_metrics'):
            dynamic_metrics = {
                "conflict_metrics": state.classification_metrics,
                "total_articles_processed": len(getattr(state, 'classified_articles', [])),
                "classification_errors": getattr(state, 'classification_errors', 0),
                "validation_failures": state.classification_metrics.get("validation_failures", 0),
                "requires_review_count": state.classification_metrics.get("requires_review_count", 0),
                "validation_success_rate": state.classification_metrics.get("validation_success_rate", 1.0),
            }
    
        return {
            **base_metrics.__dict__,
            **static_metrics,
            **dynamic_metrics
        }