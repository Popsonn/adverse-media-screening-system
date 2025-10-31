"""
Validation Rules Configuration for Output Validator - CORRECTED

✅ FIXED: Updated serious_categories to match actual enum values
✅ FIXED: Updated required_evidence_keywords for better matching
"""

from enum import Enum
from typing import Dict, List, Optional, Set
from dataclasses import dataclass


class ValidationSeverity(Enum):
    """Severity levels for validation failures"""
    CRITICAL = "critical"    # Must block/flag for review
    HIGH = "high"            # Should flag for review
    MEDIUM = "medium"        # Warning, log but allow
    LOW = "low"              # Informational only


@dataclass
class ValidationRuleConfig:
    """
    Configuration for output validation rules.
    
    Usage:
        config = ValidationRuleConfig()
        # Customize for your use case:
        config.min_involvement_confidence_for_adverse = 0.80  # Stricter
    """
    
    # ============================================================================
    # CONFIDENCE THRESHOLDS
    # ============================================================================
    
    # Minimum confidence for "perpetrator" classification
    min_involvement_confidence_for_adverse: float = 0.70
    
    # Minimum confidence for category classification
    min_category_confidence: float = 0.60
    
    # Below this confidence, FORCE human review regardless of classification
    force_review_confidence_threshold: float = 0.50
    
    # For serious categories, require higher confidence
    serious_category_confidence_threshold: float = 0.75
    
    # If both LLMs disagree AND both have low confidence, force review
    conflict_low_confidence_threshold: float = 0.55
    
    # Maximum acceptable confidence (detect overfitting/hallucination)
    max_confidence_threshold: float = 0.99
    
    # ============================================================================
    # REASONING REQUIREMENTS
    # ============================================================================
    
    # Minimum length for reasoning text (characters)
    min_reasoning_length: int = 30
    
    # Maximum length for reasoning (detect rambling/hallucination)
    max_reasoning_length: int = 1000
    
    # Keywords that MUST appear in reasoning for "perpetrator" classification
    required_evidence_keywords: List[str] = None
    
    # Suspicious patterns in reasoning (possible hallucination)
    suspicious_reasoning_patterns: List[str] = None
    
    # ============================================================================
    # ARTICLE VALIDATION
    # ============================================================================
    
    # Minimum article text length
    min_article_length: int = 100
    
    # Maximum article text length
    max_article_length: int = 50000
    
    # Minimum title length
    min_title_length: int = 10
    
    # Require valid URL format
    require_valid_url: bool = True
    
    # Require HTTPS URLs only
    require_https: bool = False
    
    # Whitelist of allowed domains (None = allow all)
    allowed_domains: Optional[Set[str]] = None
    
    # Blacklist of suspicious domains
    blocked_domains: Set[str] = None
    
    # ============================================================================
    # LOGIC CONSISTENCY CHECKS
    # ============================================================================
    
    # If entity_involvement = "neutral", category MUST be "Not Adverse Media"
    strict_category_consistency: bool = True
    
    # Require entity name to appear in article text
    require_entity_mention_in_article: bool = True
    
    # Minimum number of times entity should be mentioned
    min_entity_mentions: int = 1
    
    # ============================================================================
    # CONFLICT RESOLUTION VALIDATION
    # ============================================================================
    
    # For resolved articles, final_confidence must be >= this for "adverse"
    min_final_confidence_for_adverse: float = 0.65
    
    # If resolution method is "arbitration", require higher confidence
    min_arbitration_confidence: float = 0.70
    
    # If "is_deemed_adverse" is True, reasoning must contain evidence
    require_evidence_for_adverse_flag: bool = True
    
    # ============================================================================
    # FALSE POSITIVE PREVENTION
    # ============================================================================
    
    # ✅ FIXED: Serious categories (using lowercase for matching)
    # These are matched against the enum values (e.g., "Fraud & Financial Crime")
    serious_categories: Set[str] = None
    
    # For serious categories, require strong reasoning
    min_strong_reasoning_length: int = 50
    
    # Automatically flag for review if ANY of these conditions
    auto_review_conditions: Dict[str, bool] = None
    
    def __post_init__(self):
        """Set default values for complex fields"""
        
        if self.required_evidence_keywords is None:
            self.required_evidence_keywords = [
                "according to",
                "reported that",
                "charged with",
                "convicted of",
                "accused of",
                "investigation",
                "evidence",
                "court documents",
                "official",
                "authorities",
                "police",
                "prosecutor",
                "lawsuit",
                "indictment",
                "arrested",
                "sentenced",
                "pleaded guilty",
                "found guilty",
                "regulatory action"
            ]
        
        if self.suspicious_reasoning_patterns is None:
            self.suspicious_reasoning_patterns = [
                "i think",
                "i believe",
                "probably",
                "maybe",
                "might be",
                "could be",
                "it seems",
                "appears to be",
                "likely",
                "possibly"
            ]
        
        if self.serious_categories is None:
            # ✅ FIXED: Use lowercase keywords that match parts of enum values
            # This allows matching "Fraud & Financial Crime" with "fraud"
            self.serious_categories = {
                "fraud",
                "corruption",
                "bribery",
                "organized crime",
                "terrorism",
                "extremism",
                "sanctions",
                "serious crimes"
            }
        
        if self.blocked_domains is None:
            self.blocked_domains = set()
        
        if self.auto_review_conditions is None:
            self.auto_review_conditions = {
                "serious_category_low_confidence": True,
                "conflicting_llms": True,
                "weak_reasoning": True,
                "entity_not_mentioned": True,
                "missing_evidence_keywords": True,
                "suspicious_reasoning_patterns": True
            }


# ============================================================================
# PRESET CONFIGURATIONS
# ============================================================================

class ValidationPresets:
    """Pre-configured validation rule sets for different use cases"""
    
    @staticmethod
    def get_high_risk() -> ValidationRuleConfig:
        """
        High-risk preset: Stricter rules, minimize false positives.
        
        Use for:
        - Banking/financial institutions
        - Government/regulatory compliance
        - Legal proceedings
        """
        config = ValidationRuleConfig()
        config.min_involvement_confidence_for_adverse = 0.80
        config.serious_category_confidence_threshold = 0.85
        config.force_review_confidence_threshold = 0.60
        config.min_strong_reasoning_length = 75
        config.require_https = True
        config.strict_category_consistency = True
        config.require_evidence_for_adverse_flag = True
        return config
    
    @staticmethod
    def get_balanced() -> ValidationRuleConfig:
        """
        Balanced preset: Default settings, moderate risk.
        
        Use for:
        - General adverse media screening
        - Due diligence
        - Background checks
        """
        return ValidationRuleConfig()
    
    @staticmethod
    def get_permissive() -> ValidationRuleConfig:
        """
        Permissive preset: Looser rules, more automation.
        
        Use for:
        - Internal risk assessment
        - Preliminary screening
        - High-volume processing
        
        WARNING: Higher false positive rate!
        """
        config = ValidationRuleConfig()
        config.min_involvement_confidence_for_adverse = 0.60
        config.serious_category_confidence_threshold = 0.65
        config.force_review_confidence_threshold = 0.40
        config.min_reasoning_length = 20
        config.require_https = False
        config.strict_category_consistency = False
        return config
    
    @staticmethod
    def get_custom(
        risk_level: str = "balanced",
        **overrides
    ) -> ValidationRuleConfig:
        """
        Create custom configuration based on risk level with overrides.
        
        Args:
            risk_level: "high_risk", "balanced", or "permissive"
            **overrides: Any field from ValidationRuleConfig to override
        
        Example:
            config = ValidationPresets.get_custom(
                risk_level="balanced",
                min_involvement_confidence_for_adverse=0.75,
                require_https=True
            )
        """
        if risk_level == "high_risk":
            config = ValidationPresets.get_high_risk()
        elif risk_level == "permissive":
            config = ValidationPresets.get_permissive()
        else:
            config = ValidationPresets.get_balanced()
        
        # Apply overrides
        for key, value in overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        return config


# ============================================================================
# VALIDATION MESSAGES
# ============================================================================

class ValidationMessages:
    """Standard validation error messages"""
    
    # Confidence-related
    CONFIDENCE_TOO_LOW = "Confidence score {score:.2f} is below threshold {threshold:.2f} for {classification_type}"
    CONFIDENCE_TOO_HIGH = "Confidence score {score:.2f} is suspiciously high (possible overfitting)"
    CONFIDENCE_OUT_OF_RANGE = "Confidence score {score:.2f} must be between 0.0 and 1.0"
    
    # Reasoning-related
    REASONING_TOO_SHORT = "Reasoning text is too short ({length} chars, minimum {min_length})"
    REASONING_TOO_LONG = "Reasoning text is too long ({length} chars, maximum {max_length})"
    REASONING_EMPTY = "Reasoning text cannot be empty"
    REASONING_SUSPICIOUS = "Reasoning contains suspicious patterns: {patterns}"
    REASONING_MISSING_EVIDENCE = "Reasoning lacks evidence keywords for serious classification"
    
    # Article-related
    ARTICLE_TOO_SHORT = "Article text is too short ({length} chars, minimum {min_length})"
    ARTICLE_MISSING = "Article text is required but missing"
    TITLE_MISSING = "Article title is required but missing"
    URL_INVALID = "Article URL is invalid: {url}"
    URL_MISSING = "Article URL is required but missing"
    DOMAIN_BLOCKED = "Article URL domain is blocked: {domain}"
    DOMAIN_NOT_ALLOWED = "Article URL domain is not in whitelist: {domain}"
    
    # Entity-related
    ENTITY_NOT_MENTIONED = "Entity '{entity_name}' not found in article text"
    ENTITY_MENTION_COUNT_LOW = "Entity '{entity_name}' mentioned only {count} times (minimum {min_count})"
    ENTITY_NAME_MISMATCH = "Entity name in classification '{classified}' doesn't match input '{expected}'"
    
    # Logic consistency
    CATEGORY_INCONSISTENT = "Category '{category}' inconsistent with involvement '{involvement}'"
    INVOLVEMENT_CATEGORY_MISMATCH = "Neutral entities cannot have adverse category '{category}'"
    
    # Resolution-related
    FINAL_CONFIDENCE_TOO_LOW = "Final confidence {confidence:.2f} too low to flag as adverse (minimum {threshold:.2f})"
    ADVERSE_FLAG_UNJUSTIFIED = "Article flagged as adverse (is_deemed_adverse=True) but lacks sufficient evidence"
    RESOLUTION_LOGIC_ERROR = "Resolution logic error: {details}"
    
    # Required fields
    REQUIRED_FIELD_MISSING = "Required field '{field}' is missing"
    REQUIRED_CLASSIFICATION_MISSING = "Primary LLM classification (llm_1_classification) is required"


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_default_config() -> ValidationRuleConfig:
    """
    Get default balanced configuration.
    
    Use for:
    - General adverse media screening
    - Due diligence
    - Background checks
    
    Returns:
        ValidationRuleConfig with balanced defaults
    """
    return ValidationPresets.get_balanced()


def get_strict_config() -> ValidationRuleConfig:
    """
    Get strict validation configuration for high-risk scenarios.
    
    Use for:
    - Banking/financial institutions
    - Government/regulatory compliance
    - Legal proceedings
    
    Returns:
        ValidationRuleConfig with stricter thresholds
    """
    return ValidationPresets.get_high_risk()


def get_permissive_config() -> ValidationRuleConfig:
    """
    Get permissive validation configuration for high-volume processing.
    
    Use for:
    - Internal risk assessment
    - Preliminary screening
    - High-volume processing
    
    WARNING: Higher false positive rate!
    
    Returns:
        ValidationRuleConfig with more lenient thresholds
    """
    return ValidationPresets.get_permissive()


def get_config_for_environment(env: str = "production") -> ValidationRuleConfig:
    """
    Get configuration appropriate for environment.
    
    Args:
        env: "development", "staging", or "production"
    
    Returns:
        ValidationRuleConfig appropriate for the environment
    """
    if env == "production":
        return get_strict_config()
    elif env == "development":
        return get_permissive_config()
    else:  # staging
        return get_default_config()