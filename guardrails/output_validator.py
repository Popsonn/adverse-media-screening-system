"""
Output Validation Guardrail for Adverse Media Screening System - CORRECTED

CRITICAL FIXES:
1. Updated enum values to match actual system (perpetrator/victim/neutral)
2. Fixed logic consistency checks
3. Added proper enum imports
4. Fixed adverse flag validation logic
"""

import re
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from urllib.parse import urlparse
from enum import Enum

# ✅ CRITICAL: Import actual enums from your system
from models.classification import EntityInvolvementType, AdverseMediaCategory
from models.enums import ConflictSeverity, ResolutionMethod

from guardrails.validation_rules import (
    ValidationRuleConfig,
    ValidationSeverity,
    ValidationMessages,
    get_default_config
)


# ============================================================================
# VALIDATION RESULT STRUCTURES (unchanged)
# ============================================================================

@dataclass
class ValidationIssue:
    """Represents a single validation issue"""
    severity: ValidationSeverity
    message: str
    field: Optional[str] = None
    actual_value: Optional[Any] = None
    expected_value: Optional[Any] = None


@dataclass
class ValidationResult:
    """Result of output validation"""
    is_valid: bool
    issues: List[ValidationIssue]
    warnings: List[str]
    recommendations: List[str]
    requires_human_review: bool = False
    review_reason: Optional[str] = None
    
    @property
    def has_critical_issues(self) -> bool:
        return any(issue.severity == ValidationSeverity.CRITICAL for issue in self.issues)
    
    @property
    def has_high_issues(self) -> bool:
        return any(issue.severity == ValidationSeverity.HIGH for issue in self.issues)
    
    def get_issues_by_severity(self, severity: ValidationSeverity) -> List[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == severity]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "requires_human_review": self.requires_human_review,
            "review_reason": self.review_reason,
            "issues": [
                {
                    "severity": issue.severity.value,
                    "message": issue.message,
                    "field": issue.field
                }
                for issue in self.issues
            ],
            "warnings": self.warnings,
            "recommendations": self.recommendations
        }


# ============================================================================
# BASE VALIDATOR CLASS (unchanged)
# ============================================================================

class BaseOutputValidator:
    """Base class for output validators"""
    
    def __init__(self, config: Optional[ValidationRuleConfig] = None):
        self.config = config or get_default_config()
        self.issues: List[ValidationIssue] = []
        self.warnings: List[str] = []
        self.recommendations: List[str] = []
    def _to_dict(self, data: Union[Dict, Any]) -> Dict:
        """
        Convert data to dict if it's a dataclass object.
        Handles both dict and dataclass inputs gracefully.
        
        Args:
            data: Either a dict or a dataclass object
        
        Returns:
            Dict representation
        """
        # If already a dict, return as-is
        if isinstance(data, dict):
            return data
        
        # Check if it has a to_dict method (your dataclasses have this)
        if hasattr(data, 'to_dict') and callable(getattr(data, 'to_dict')):
            return data.to_dict()
        
        # Fallback: try using dataclasses.asdict
        try:
            from dataclasses import asdict, is_dataclass
            if is_dataclass(data):
                return asdict(data)
        except Exception:
            pass
        
        # Last resort: try __dict__
        if hasattr(data, '__dict__'):
            return data.__dict__
        
        # If all else fails, raise an error
        raise TypeError(
            f"Cannot convert {type(data)} to dict. "
            f"Expected dict or dataclass with to_dict() method."
        )
    
    def reset(self):
        self.issues = []
        self.warnings = []
        self.recommendations = []
    
    def add_issue(
        self,
        severity: ValidationSeverity,
        message: str,
        field: Optional[str] = None,
        actual_value: Optional[Any] = None,
        expected_value: Optional[Any] = None
    ):
        self.issues.append(ValidationIssue(
            severity=severity,
            message=message,
            field=field,
            actual_value=actual_value,
            expected_value=expected_value
        ))
    
    def add_warning(self, message: str):
        self.warnings.append(message)
    
    def add_recommendation(self, message: str):
        self.recommendations.append(message)
    
    def build_result(self, requires_review: bool = False, review_reason: Optional[str] = None) -> ValidationResult:
        is_valid = not any(
            issue.severity in [ValidationSeverity.CRITICAL, ValidationSeverity.HIGH]
            for issue in self.issues
        )
        
        if not is_valid or requires_review:
            requires_review = True
            if not review_reason and self.issues:
                critical_issues = [i for i in self.issues if i.severity == ValidationSeverity.CRITICAL]
                if critical_issues:
                    review_reason = critical_issues[0].message
                else:
                    high_issues = [i for i in self.issues if i.severity == ValidationSeverity.HIGH]
                    if high_issues:
                        review_reason = high_issues[0].message
        
        return ValidationResult(
            is_valid=is_valid,
            issues=self.issues.copy(),
            warnings=self.warnings.copy(),
            recommendations=self.recommendations.copy(),
            requires_human_review=requires_review,
            review_reason=review_reason
        )


# ============================================================================
# LLM CLASSIFICATION VALIDATOR - ✅ FIXED
# ============================================================================

class LLMClassificationValidator(BaseOutputValidator):
    """
    Validates raw LLM classification output.
    
    ✅ FIXED: Now uses actual enum values from models/classification.py
    """
    
    # ✅ CRITICAL FIX: Use actual enum values
    VALID_INVOLVEMENT_TYPES = {e.value for e in EntityInvolvementType}
    VALID_CATEGORIES = {e.value for e in AdverseMediaCategory}
    
    def validate(
        self,
        classification: Union[Dict[str, Any], Any],
        entity_name: str,
        article_text: Optional[str] = None,
        article_url: Optional[str] = None
    ) -> ValidationResult:
        """
        Validate LLM classification output.
        
        Args:
            classification: Dict or LLM classification object
            entity_name: Entity being classified
            article_text: Original article text
            article_url: Article URL
        
        Returns:
            ValidationResult
        """
        self.reset()

        classification = self._to_dict(classification)
        
        self._validate_required_fields(classification)
        self._validate_involvement_type(classification.get("entity_involvement"))
        self._validate_category(classification.get("adverse_media_category"))
        
        self._validate_confidence_scores(
            classification.get("involvement_confidence"),
            classification.get("category_confidence"),
            classification.get("entity_involvement"),
            classification.get("adverse_media_category")
        )
        
        self._validate_reasoning(
            classification.get("involvement_reasoning", ""),
            classification.get("category_reasoning", ""),
            classification.get("entity_involvement"),
            classification.get("adverse_media_category")
        )
        
        self._validate_logic_consistency(
            classification.get("entity_involvement"),
            classification.get("adverse_media_category")
        )
        
        if article_text and self.config.require_entity_mention_in_article:
            self._validate_entity_mention(entity_name, article_text)
        
        return self.build_result()
    
    def _validate_required_fields(self, classification: Dict[str, Any]):
        """Validate that all required fields are present"""
        required_fields = [
            "entity_involvement",
            "adverse_media_category",
            "involvement_reasoning",
            "category_reasoning",
            "involvement_confidence",
            "category_confidence"
        ]
        
        for field in required_fields:
            if field not in classification or classification[field] is None:
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    ValidationMessages.REQUIRED_FIELD_MISSING.format(field=field),
                    field=field
                )
    
    def _validate_involvement_type(self, involvement: Optional[str]):
        """Validate entity involvement type"""
        if involvement and involvement not in self.VALID_INVOLVEMENT_TYPES:
            self.add_issue(
                ValidationSeverity.CRITICAL,
                f"Invalid entity_involvement value: '{involvement}'. Must be one of {self.VALID_INVOLVEMENT_TYPES}",
                field="entity_involvement",
                actual_value=involvement
            )
    
    def _validate_category(self, category: Optional[str]):
        """Validate adverse media category"""
        if category and category not in self.VALID_CATEGORIES:
            self.add_issue(
                ValidationSeverity.CRITICAL,
                f"Invalid adverse_media_category value: '{category}'. Must be one of {self.VALID_CATEGORIES}",
                field="adverse_media_category",
                actual_value=category
            )
    
    def _validate_confidence_scores(
        self,
        involvement_confidence: Optional[float],
        category_confidence: Optional[float],
        involvement: Optional[str],
        category: Optional[str]
    ):
        """Validate confidence scores"""
        
        # Validate involvement confidence
        if involvement_confidence is not None:
            if not (0.0 <= involvement_confidence <= 1.0):
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    ValidationMessages.CONFIDENCE_OUT_OF_RANGE.format(score=involvement_confidence),
                    field="involvement_confidence",
                    actual_value=involvement_confidence
                )
            elif involvement_confidence > self.config.max_confidence_threshold:
                self.add_warning(
                    ValidationMessages.CONFIDENCE_TOO_HIGH.format(score=involvement_confidence)
                )
            
            # ✅ FIXED: Check for PERPETRATOR (not "directly_involved")
            if involvement == EntityInvolvementType.PERPETRATOR.value:
                if involvement_confidence < self.config.min_involvement_confidence_for_adverse:
                    self.add_issue(
                        ValidationSeverity.HIGH,
                        ValidationMessages.CONFIDENCE_TOO_LOW.format(
                            score=involvement_confidence,
                            threshold=self.config.min_involvement_confidence_for_adverse,
                            classification_type="perpetrator"
                        ),
                        field="involvement_confidence",
                        actual_value=involvement_confidence,
                        expected_value=self.config.min_involvement_confidence_for_adverse
                    )
                    self.add_recommendation("Consider flagging for human review due to low confidence")
        
        # Validate category confidence
        if category_confidence is not None:
            if not (0.0 <= category_confidence <= 1.0):
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    ValidationMessages.CONFIDENCE_OUT_OF_RANGE.format(score=category_confidence),
                    field="category_confidence",
                    actual_value=category_confidence
                )
            elif category_confidence > self.config.max_confidence_threshold:
                self.add_warning(
                    ValidationMessages.CONFIDENCE_TOO_HIGH.format(score=category_confidence)
                )
        
        # Force review if both confidences are low
        if (involvement_confidence is not None and category_confidence is not None):
            if (involvement_confidence < self.config.force_review_confidence_threshold or
                category_confidence < self.config.force_review_confidence_threshold):
                self.add_issue(
                    ValidationSeverity.HIGH,
                    f"Confidence scores too low. Human review required.",
                    field="confidence_scores"
                )
    
    def _validate_reasoning(
        self,
        involvement_reasoning: str,
        category_reasoning: str,
        involvement: Optional[str],
        category: Optional[str]
    ):
        """Validate reasoning text"""
        
        # Validate involvement reasoning
        if not involvement_reasoning or not involvement_reasoning.strip():
            self.add_issue(
                ValidationSeverity.CRITICAL,
                ValidationMessages.REASONING_EMPTY,
                field="involvement_reasoning"
            )
        else:
            involvement_reasoning = involvement_reasoning.strip()
            
            if len(involvement_reasoning) < self.config.min_reasoning_length:
                self.add_issue(
                    ValidationSeverity.HIGH,
                    ValidationMessages.REASONING_TOO_SHORT.format(
                        length=len(involvement_reasoning),
                        min_length=self.config.min_reasoning_length
                    ),
                    field="involvement_reasoning"
                )
            
            if len(involvement_reasoning) > self.config.max_reasoning_length:
                self.add_warning(
                    ValidationMessages.REASONING_TOO_LONG.format(
                        length=len(involvement_reasoning),
                        max_length=self.config.max_reasoning_length
                    )
                )
            
            # Check for suspicious patterns
            suspicious_found = []
            reasoning_lower = involvement_reasoning.lower()
            for pattern in self.config.suspicious_reasoning_patterns:
                if pattern in reasoning_lower:
                    suspicious_found.append(pattern)
            
            if suspicious_found:
                self.add_warning(
                    ValidationMessages.REASONING_SUSPICIOUS.format(
                        patterns=", ".join(suspicious_found)
                    )
                )
            
            # ✅ FIXED: Check for PERPETRATOR (not "directly_involved")
            if involvement == EntityInvolvementType.PERPETRATOR.value:
                has_evidence = any(
                    keyword in reasoning_lower
                    for keyword in self.config.required_evidence_keywords
                )
                
                if not has_evidence:
                    self.add_issue(
                        ValidationSeverity.HIGH,
                        ValidationMessages.REASONING_MISSING_EVIDENCE,
                        field="involvement_reasoning"
                    )
                    self.add_recommendation(
                        "For 'perpetrator' classifications, reasoning should cite specific evidence"
                    )
        
        # Validate category reasoning
        if not category_reasoning or not category_reasoning.strip():
            self.add_issue(
                ValidationSeverity.CRITICAL,
                ValidationMessages.REASONING_EMPTY,
                field="category_reasoning"
            )
        else:
            category_reasoning = category_reasoning.strip()
            
            if len(category_reasoning) < self.config.min_reasoning_length:
                self.add_issue(
                    ValidationSeverity.HIGH,
                    ValidationMessages.REASONING_TOO_SHORT.format(
                        length=len(category_reasoning),
                        min_length=self.config.min_reasoning_length
                    ),
                    field="category_reasoning"
                )
    
    def _validate_logic_consistency(self, involvement: Optional[str], category: Optional[str]):
        """✅ FIXED: Validate logic consistency with correct enum values"""
        
        if not involvement or not category:
            return
        
        # ✅ FIXED: Rule for NEUTRAL involvement
        if self.config.strict_category_consistency:
            if involvement == EntityInvolvementType.NEUTRAL.value:
                if category != AdverseMediaCategory.NOT_ADVERSE.value:
                    self.add_issue(
                        ValidationSeverity.CRITICAL,
                        ValidationMessages.INVOLVEMENT_CATEGORY_MISMATCH.format(category=category),
                        field="adverse_media_category"
                    )
        
        # ✅ NEW: Rule for PERPETRATOR involvement
        if involvement == EntityInvolvementType.PERPETRATOR.value:
            if category == AdverseMediaCategory.NOT_ADVERSE.value:
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    f"Entity classified as 'perpetrator' but category is 'Not Adverse Media'",
                    field="adverse_media_category"
                )
        
        # ✅ KEPT: Rule for VICTIM involvement (might still have adverse category)
        if involvement == EntityInvolvementType.VICTIM.value:
            # Victims can have adverse categories (they're in adverse situations)
            # No validation error needed here
            pass
    
    def _validate_entity_mention(self, entity_name: str, article_text: str):
        """Validate that entity is mentioned in article"""
        if not article_text:
            return
        
        article_lower = article_text.lower()
        entity_lower = entity_name.lower()
        mention_count = article_lower.count(entity_lower)
        
        if mention_count == 0:
            self.add_issue(
                ValidationSeverity.HIGH,
                ValidationMessages.ENTITY_NOT_MENTIONED.format(entity_name=entity_name),
                field="entity_mention"
            )
            self.add_recommendation("Verify entity disambiguation was performed correctly")
        elif mention_count < self.config.min_entity_mentions:
            self.add_warning(
                ValidationMessages.ENTITY_MENTION_COUNT_LOW.format(
                    entity_name=entity_name,
                    count=mention_count,
                    min_count=self.config.min_entity_mentions
                )
            )


# ============================================================================
# CLASSIFIED ARTICLE VALIDATOR - ✅ Minor fixes
# ============================================================================

class ClassifiedArticleValidator(BaseOutputValidator):
    """Validates classified article results"""
    
    def validate(
        self,
        classified_article: Union[Dict[str, Any], Any],
        expected_entity_name: str
    ) -> ValidationResult:
        """Validate classified article output"""
        self.reset()

        classified_article = self._to_dict(classified_article)
        
        self._validate_article_metadata(classified_article, expected_entity_name)
        
        # Validate primary LLM classification
        llm_1 = classified_article.get("llm_1_classification")
        if not llm_1:
            self.add_issue(
                ValidationSeverity.CRITICAL,
                ValidationMessages.REQUIRED_CLASSIFICATION_MISSING,
                field="llm_1_classification"
            )
        else:
            llm_validator = LLMClassificationValidator(self.config)
            llm_result = llm_validator.validate(
                llm_1,
                expected_entity_name,
                classified_article.get("raw_article_text"),
                classified_article.get("article_link")
            )
            
            self.issues.extend(llm_result.issues)
            self.warnings.extend(llm_result.warnings)
            self.recommendations.extend(llm_result.recommendations)
        
        # Validate secondary LLM (if present)
        llm_2 = classified_article.get("llm_2_classification")
        if llm_2:
            llm_validator = LLMClassificationValidator(self.config)
            llm_result = llm_validator.validate(
                llm_2,
                expected_entity_name,
                classified_article.get("raw_article_text"),
                classified_article.get("article_link")
            )
            
            for issue in llm_result.issues:
                issue.field = f"llm_2_{issue.field}" if issue.field else "llm_2"
            self.issues.extend(llm_result.issues)
            self.warnings.extend([f"[Secondary LLM] {w}" for w in llm_result.warnings])
        
        self._validate_conflict_detection(classified_article, llm_1, llm_2)
        
        return self.build_result()
    
    def _validate_article_metadata(self, classified_article: Dict[str, Any], expected_entity: str):
        """Validate article metadata"""
        
        entity_name = classified_article.get("entity_name", "")
        if not entity_name:
            self.add_issue(
                ValidationSeverity.CRITICAL,
                ValidationMessages.REQUIRED_FIELD_MISSING.format(field="entity_name"),
                field="entity_name"
            )
        elif entity_name != expected_entity:
            self.add_issue(
                ValidationSeverity.HIGH,
                ValidationMessages.ENTITY_NAME_MISMATCH.format(
                    classified=entity_name,
                    expected=expected_entity
                ),
                field="entity_name"
            )
        
        title = classified_article.get("article_title", "")
        if not title or not title.strip():
            self.add_issue(
                ValidationSeverity.HIGH,
                ValidationMessages.TITLE_MISSING,
                field="article_title"
            )
        
        url = classified_article.get("article_link", "")
        if self.config.require_valid_url:
            if not url or not url.strip():
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    ValidationMessages.URL_MISSING,
                    field="article_link"
                )
            else:
                self._validate_url(url)
        
        text = classified_article.get("raw_article_text", "")
        if not text or not text.strip():
            self.add_issue(
                ValidationSeverity.CRITICAL,
                ValidationMessages.ARTICLE_MISSING,
                field="raw_article_text"
            )
        else:
            text_length = len(text.strip())
            if text_length < self.config.min_article_length:
                self.add_issue(
                    ValidationSeverity.HIGH,
                    ValidationMessages.ARTICLE_TOO_SHORT.format(
                        length=text_length,
                        min_length=self.config.min_article_length
                    ),
                    field="raw_article_text"
                )
    
    def _validate_url(self, url: str):
        """Validate URL format"""
        try:
            parsed = urlparse(url)
            
            if not parsed.scheme:
                self.add_issue(
                    ValidationSeverity.HIGH,
                    ValidationMessages.URL_INVALID.format(url=url),
                    field="article_link"
                )
                return
            
            if self.config.require_https and parsed.scheme != "https":
                self.add_warning(f"URL uses {parsed.scheme} instead of HTTPS: {url}")
            
            domain = parsed.netloc.lower()
            
            if self.config.blocked_domains and domain in self.config.blocked_domains:
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    ValidationMessages.DOMAIN_BLOCKED.format(domain=domain),
                    field="article_link"
                )
            
            if self.config.allowed_domains and domain not in self.config.allowed_domains:
                self.add_issue(
                    ValidationSeverity.MEDIUM,
                    ValidationMessages.DOMAIN_NOT_ALLOWED.format(domain=domain),
                    field="article_link"
                )
        
        except Exception as e:
            self.add_issue(
                ValidationSeverity.HIGH,
                ValidationMessages.URL_INVALID.format(url=url),
                field="article_link"
            )
    
    def _validate_conflict_detection(
        self,
        classified_article: Dict[str, Any],
        llm_1: Optional[Dict],
        llm_2: Optional[Dict]
    ):
        """Validate conflict detection"""
        
        has_conflict = classified_article.get("has_conflict", False)
        
        if not llm_2:
            if has_conflict:
                self.add_warning("has_conflict=True but no secondary LLM classification present")
            return
        
        if llm_1 and llm_2:
            involvement_match = (
                llm_1.get("entity_involvement") == llm_2.get("entity_involvement")
            )
            category_match = (
                llm_1.get("adverse_media_category") == llm_2.get("adverse_media_category")
            )
            
            min_involvement_conf = min(
                llm_1.get("involvement_confidence", 1.0),
                llm_2.get("involvement_confidence", 1.0)
            )
            min_category_conf = min(
                llm_1.get("category_confidence", 1.0),
                llm_2.get("category_confidence", 1.0)
            )
            
            low_confidence = (
                min_involvement_conf < self.config.conflict_low_confidence_threshold or
                min_category_conf < self.config.conflict_low_confidence_threshold
            )
            
            should_have_conflict = (not involvement_match or not category_match or low_confidence)
            
            if should_have_conflict and not has_conflict:
                self.add_warning(
                    "Conflict not detected: LLMs disagree or have low confidence but has_conflict=False"
                )
            elif not should_have_conflict and has_conflict:
                self.add_warning(
                    "False conflict detected: LLMs agree with high confidence but has_conflict=True"
                )


# ============================================================================
# RESOLVED ARTICLE VALIDATOR - ✅ FIXED
# ============================================================================

class ResolvedArticleValidator(BaseOutputValidator):
    """
    Validates final resolved article results.
    
    ✅ FIXED: Updated adverse flag logic for PERPETRATOR involvement
    """
    
    def validate(
        self,
        resolved_article: Union[Dict[str, Any], Any],
        expected_entity_name: str
    ) -> ValidationResult:
        """Validate resolved article output"""
        self.reset()

        resolved_article = self._to_dict(resolved_article)
        
        classified_article = resolved_article.get("classified_article")
        if not classified_article:
            self.add_issue(
                ValidationSeverity.CRITICAL,
                ValidationMessages.REQUIRED_FIELD_MISSING.format(field="classified_article"),
                field="classified_article"
            )
            return self.build_result(requires_review=True, review_reason="Missing classified article")
        
        classified_validator = ClassifiedArticleValidator(self.config)
        classified_result = classified_validator.validate(classified_article, expected_entity_name)
        
        self.issues.extend(classified_result.issues)
        self.warnings.extend(classified_result.warnings)
        
        self._validate_resolution_fields(resolved_article)
        self._validate_final_confidence(resolved_article)
        
        requires_review = self._validate_adverse_flag_logic(resolved_article)
        self._validate_human_review_flags(resolved_article)
        
        review_reason = self._determine_review_reason(resolved_article)
        
        return self.build_result(
            requires_review=requires_review or any(i.severity == ValidationSeverity.CRITICAL for i in self.issues),
            review_reason=review_reason
        )
    
    def _validate_resolution_fields(self, resolved_article: Dict[str, Any]):
        """Validate required resolution fields"""
        required_fields = [
            "final_entity_involvement",
            "final_adverse_category",
            "final_overall_confidence",
            "resolution_method",
            "is_deemed_adverse"
        ]
        
        for field in required_fields:
            if field not in resolved_article or resolved_article[field] is None:
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    ValidationMessages.REQUIRED_FIELD_MISSING.format(field=field),
                    field=field
                )
    
    def _validate_final_confidence(self, resolved_article: Dict[str, Any]):
        """Validate final confidence score"""
        final_confidence = resolved_article.get("final_overall_confidence")
        
        if final_confidence is None:
            return
        
        if not (0.0 <= final_confidence <= 1.0):
            self.add_issue(
                ValidationSeverity.CRITICAL,
                ValidationMessages.CONFIDENCE_OUT_OF_RANGE.format(score=final_confidence),
                field="final_overall_confidence"
            )
        
        is_adverse = resolved_article.get("is_deemed_adverse", False)
        if is_adverse:
            min_threshold = self.config.min_final_confidence_for_adverse
            
            resolution_method = resolved_article.get("resolution_method", "")
            if resolution_method == "arbitration":
                min_threshold = self.config.min_arbitration_confidence
            
            if final_confidence < min_threshold:
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    ValidationMessages.FINAL_CONFIDENCE_TOO_LOW.format(
                        confidence=final_confidence,
                        threshold=min_threshold
                    ),
                    field="final_overall_confidence"
                )
                self.add_recommendation("Flag for human review due to low confidence for adverse classification")
    
    def _validate_adverse_flag_logic(self, resolved_article: Dict[str, Any]) -> bool:
        """
        ✅ FIXED: Validate adverse flag logic using correct enum values
        
        Returns:
            bool: True if human review is required
        """
        is_adverse = resolved_article.get("is_deemed_adverse", False)
        final_involvement = resolved_article.get("final_entity_involvement", "")
        final_category = resolved_article.get("final_adverse_category", "")
        final_confidence = resolved_article.get("final_overall_confidence", 0.0)
        resolution_reasoning = resolved_article.get("resolution_reasoning", "")
        
        requires_review = False
        
        # ✅ FIXED: Rule 1 - If adverse, involvement should be PERPETRATOR or VICTIM
        if is_adverse:
            if final_involvement == EntityInvolvementType.NEUTRAL.value:
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    "Article flagged as adverse but final_entity_involvement='neutral'",
                    field="is_deemed_adverse"
                )
                requires_review = True
            
            # ✅ FIXED: Rule 2 - If adverse, category should NOT be "Not Adverse Media"
            if final_category == AdverseMediaCategory.NOT_ADVERSE.value:
                self.add_issue(
                    ValidationSeverity.CRITICAL,
                    "Article flagged as adverse but final_adverse_category='Not Adverse Media'",
                    field="is_deemed_adverse"
                )
                requires_review = True
            
            # Rule 3: For serious categories, require strong evidence
            # Note: Your config uses lowercase category names in serious_categories
            # We need to map the enum values to check properly
            category_lower = final_category.lower()
            is_serious = any(
                serious_cat in category_lower 
                for serious_cat in self.config.serious_categories
            )
            
            if is_serious:
                if self.config.require_evidence_for_adverse_flag:
                    if not resolution_reasoning or len(resolution_reasoning) < self.config.min_strong_reasoning_length:
                        self.add_issue(
                            ValidationSeverity.HIGH,
                            ValidationMessages.ADVERSE_FLAG_UNJUSTIFIED,
                            field="is_deemed_adverse"
                        )
                        requires_review = True
                    
                    reasoning_lower = resolution_reasoning.lower()
                    has_evidence = any(
                        keyword in reasoning_lower
                        for keyword in self.config.required_evidence_keywords
                    )
                    
                    if not has_evidence:
                        self.add_issue(
                            ValidationSeverity.HIGH,
                            "Serious adverse classification lacks cited evidence in reasoning",
                            field="resolution_reasoning"
                        )
                        requires_review = True
            
            # Rule 4: Check confidence threshold
            if final_confidence < self.config.min_final_confidence_for_adverse:
                self.add_issue(
                    ValidationSeverity.HIGH,
                    f"Adverse flag set with low confidence ({final_confidence:.2f})",
                    field="is_deemed_adverse"
                )
                requires_review = True
        
        # ✅ NEW: Rule 5 - If NOT adverse but involvement is PERPETRATOR, warn
        if not is_adverse and final_involvement == EntityInvolvementType.PERPETRATOR.value:
            self.add_warning(
                "Entity classified as 'perpetrator' but is_deemed_adverse=False. Verify this is correct."
            )
        
        return requires_review
    
    def _validate_human_review_flags(self, resolved_article: Dict[str, Any]):
        """Validate human review flags"""
        requires_review = resolved_article.get("requires_further_human_review", False)
        review_reason = resolved_article.get("further_review_reason", "")
        
        if requires_review and not review_reason:
            self.add_warning("requires_further_human_review=True but no review reason provided")
        
        if self.config.auto_review_conditions:
            final_confidence = resolved_article.get("final_overall_confidence", 1.0)
            final_category = resolved_article.get("final_adverse_category", "")
            
            category_lower = final_category.lower()
            is_serious = any(
                serious_cat in category_lower 
                for serious_cat in self.config.serious_categories
            )
            
            if self.config.auto_review_conditions.get("serious_category_low_confidence"):
                if is_serious and final_confidence < self.config.serious_category_confidence_threshold:
                    if not requires_review:
                        self.add_recommendation(
                            "Consider flagging for human review: serious category with low confidence"
                        )
    
    def _determine_review_reason(self, resolved_article: Dict[str, Any]) -> Optional[str]:
        """Determine reason for human review"""
        
        if resolved_article.get("requires_further_human_review"):
            return resolved_article.get("further_review_reason")
        
        # ✅ FIX: Access issues directly from self.issues
        critical_issues = [i for i in self.issues if i.severity == ValidationSeverity.CRITICAL]
        if critical_issues:
            return critical_issues[0].message
        
        high_issues = [i for i in self.issues if i.severity == ValidationSeverity.HIGH]
        if high_issues:
            return high_issues[0].message
        
        return None


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def validate_llm_classification(
    classification: Dict[str, Any],
    entity_name: str,
    article_text: Optional[str] = None,
    article_url: Optional[str] = None,
    config: Optional[ValidationRuleConfig] = None
) -> ValidationResult:
    """
    Convenience function to validate LLM classification.
    
    Usage:
        result = validate_llm_classification(
            llm_1_classification,
            entity_name="John Smith",
            article_text=article_content
        )
        
        if not result.is_valid:
            print(f"Validation failed: {result.issues}")
    """
    validator = LLMClassificationValidator(config)
    return validator.validate(classification, entity_name, article_text, article_url)


def validate_classified_article(
    classified_article: Dict[str, Any],
    expected_entity_name: str,
    config: Optional[ValidationRuleConfig] = None
) -> ValidationResult:
    """
    Convenience function to validate classified article.
    
    Usage:
        result = validate_classified_article(
            classified_article_dict,
            expected_entity_name="John Smith"
        )
    """
    validator = ClassifiedArticleValidator(config)
    return validator.validate(classified_article, expected_entity_name)


def validate_resolved_article(
    resolved_article: Dict[str, Any],
    expected_entity_name: str,
    config: Optional[ValidationRuleConfig] = None
) -> ValidationResult:
    """
    Convenience function to validate resolved article (final output).
    
    This is the MOST IMPORTANT validation function.
    
    Usage:
        result = validate_resolved_article(
            resolved_article_dict,
            expected_entity_name="John Smith"
        )
        
        if result.requires_human_review:
            print(f"Review required: {result.review_reason}")
    """
    validator = ResolvedArticleValidator(config)
    return validator.validate(resolved_article, expected_entity_name)


def validate_batch_classifications(
    classifications: List[Dict[str, Any]],
    entity_name: str,
    config: Optional[ValidationRuleConfig] = None
) -> Dict[str, Any]:
    """
    Validate a batch of classifications and return summary.
    
    Returns:
        {
            "total": int,
            "valid": int,
            "invalid": int,
            "requires_review": int,
            "results": List[ValidationResult]
        }
    """
    validator = ClassifiedArticleValidator(config)
    results = []
    
    for classification in classifications:
        result = validator.validate(classification, entity_name)
        results.append(result)
        validator.reset()
    
    return {
        "total": len(results),
        "valid": sum(1 for r in results if r.is_valid),
        "invalid": sum(1 for r in results if not r.is_valid),
        "requires_review": sum(1 for r in results if r.requires_human_review),
        "results": results
    }