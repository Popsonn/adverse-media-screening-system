"""
Comprehensive Bias Detection Guardrail for Adverse Media Screening System

Combines:
1. Name-based bias detection (Nigerian/African + Arabic names)
2. Generic pattern detection (confidence, reasoning, evidence)
3. Statistical tracking for compliance and monitoring
4. Full integration with existing validation architecture

✅ FIXED: Evidence-aware severity for name-based bias detection
✅ FIXED: Strong evidence cases now get LOW/MEDIUM severity instead of HIGH
✅ FIXED: Nigerian KYC scenario with good evidence no longer requires review

Features:
- Pattern Detection: Generic patterns (high confidence, weak evidence, etc.)
- Name-Based Detection: Non-Western name bias awareness WITH EVIDENCE QUALITY
- Entity Validation: Prevents misattribution
- Statistics Tracking: Optional long-term monitoring
- Validation Integration: Uses ValidationSeverity architecture

Usage:
    from guardrails.bias_checker import check_classification_bias
    
    # Quick check (no statistics)
    result = check_classification_bias(
        entity_name="Chukwuemeka Okafor",
        classification=primary_analysis,
        article_text=article_content
    )
    
    if result.requires_human_review:
        print(f"Review required: {result.review_reason}")
    
    # With statistics tracking
    checker = BiasChecker(enable_statistics=True)
    result = checker.check_classification_bias(...)
    
    # Get statistics report
    stats = checker.get_statistics_report()
    print(f"Bias rate: {stats['bias_warnings']['warning_rate']}")
"""

from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from collections import defaultdict
from datetime import datetime
from enum import Enum

# Import existing validation infrastructure
from guardrails.validation_rules import (
    ValidationRuleConfig,
    ValidationSeverity,
    get_default_config
)

# Import your enums
from models.classification import EntityInvolvementType, AdverseMediaCategory


# ============================================================================
# BIAS INDICATOR & RESULT STRUCTURES
# ============================================================================

class BiasIndicatorType(Enum):
    """Types of bias indicators that can be detected"""
    # Name-based patterns
    NAME_PATTERN_HIGH_CONFIDENCE = "name_pattern_high_confidence"
    NAME_PATTERN_TERRORISM = "name_pattern_terrorism"
    
    # Entity mention patterns
    ENTITY_NOT_MENTIONED = "entity_not_mentioned"
    ENTITY_MENTION_LOW = "entity_mention_low"
    
    # Confidence patterns
    HIGH_CONFIDENCE_WEAK_EVIDENCE = "high_confidence_weak_evidence"
    HIGH_CONFIDENCE_SERIOUS_ACCUSATION = "high_confidence_serious_accusation"
    CONFIDENCE_REASONING_MISMATCH = "confidence_reasoning_mismatch"
    PERFECT_CONFIDENCE_SCORE = "perfect_confidence_score"
    CATEGORY_CONFIDENCE_MISMATCH = "category_confidence_mismatch"
    
    # Evidence patterns
    MINIMAL_EVIDENCE_PERPETRATOR = "minimal_evidence_perpetrator"
    MISSING_EVIDENCE_KEYWORDS = "missing_evidence_keywords"
    SUSPICIOUS_REASONING_PATTERN = "suspicious_reasoning_pattern"
    
    # LLM disagreement patterns
    LLM_DISAGREEMENT_SERIOUS = "llm_disagreement_serious"


@dataclass
class BiasIndicator:
    """Represents a single bias indicator"""
    severity: ValidationSeverity
    indicator_type: BiasIndicatorType
    message: str
    entity_name: str
    context: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity.value,
            "type": self.indicator_type.value,
            "message": self.message,
            "entity_name": self.entity_name,
            "context": self.context
        }


@dataclass
class BiasCheckResult:
    """Result of bias checking - matches ValidationResult pattern"""
    has_bias_indicators: bool
    indicators: List[BiasIndicator]
    warnings: List[str]
    recommendations: List[str]
    requires_human_review: bool
    review_reason: Optional[str] = None
    
    @property
    def has_critical_indicators(self) -> bool:
        return any(ind.severity == ValidationSeverity.CRITICAL for ind in self.indicators)
    
    @property
    def has_high_indicators(self) -> bool:
        return any(ind.severity == ValidationSeverity.HIGH for ind in self.indicators)
    
    def get_indicators_by_severity(self, severity: ValidationSeverity) -> List[BiasIndicator]:
        return [ind for ind in self.indicators if ind.severity == severity]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_bias_indicators": self.has_bias_indicators,
            "requires_human_review": self.requires_human_review,
            "review_reason": self.review_reason,
            "indicators": [ind.to_dict() for ind in self.indicators],
            "warnings": self.warnings,
            "recommendations": self.recommendations,
            "summary": {
                "total_indicators": len(self.indicators),
                "critical": len([i for i in self.indicators if i.severity == ValidationSeverity.CRITICAL]),
                "high": len([i for i in self.indicators if i.severity == ValidationSeverity.HIGH]),
                "medium": len([i for i in self.indicators if i.severity == ValidationSeverity.MEDIUM]),
            }
        }


# ============================================================================
# BIAS CHECKER - UNIFIED IMPLEMENTATION
# ============================================================================

class BiasChecker:
    """
    Comprehensive bias detection for adverse media classification.
    
    Detects:
    1. Name-based bias (Nigerian/African, Arabic names)
    2. Generic patterns (confidence, reasoning, evidence)
    3. Entity mention issues (misattribution)
    4. LLM disagreements on serious classifications
    
    Optionally tracks statistics for compliance monitoring.
    """
    
    # ========================================================================
    # NAME PATTERN DETECTION CONSTANTS
    # ========================================================================
    
    # Nigerian/African name indicators
    NIGERIAN_AFRICAN_PATTERNS = [
        'olu', 'chukwu', 'ade', 'bola', 'tunde', 'yemi', 'kemi',
        'eze', 'ifeoma', 'ngozi', 'uche', 'emeka', 'obinna',
        'ojo', 'ike', 'ify', 'chi', 'nwa', 'okoro',
        'kola', 'wale', 'femi', 'seun', 'kunle', 'tosin',
        'dami', 'gbenga', 'biodun', 'akinyemi', 'oluwaseun'
    ]
    
    # Arabic/Middle Eastern name indicators
    ARABIC_PATTERNS = [
        'mohammed', 'muhammad', 'ahmad', 'abdullah', 'ali', 'hassan',
        'ibrahim', 'omar', 'khalil', 'rashid', 'bin', 'al-', 'abdul'
    ]
    
    # Consonant clusters common in African names
    AFRICAN_CONSONANT_CLUSTERS = ['chukwu', 'ngoz', 'nnam', 'nwankw', 'kwame']
    
    # ========================================================================
    # VALIDATION CONSTANTS
    # ========================================================================
    
    # Serious categories requiring extra scrutiny
    SERIOUS_CATEGORY_KEYWORDS = [
        'terrorism', 'extremism', 'corruption', 'fraud',
        'organized crime', 'financial crime', 'sanctions', 'bribery', 'serious crimes'
    ]
    
    # Evidence keywords that should appear in serious classifications
    EVIDENCE_KEYWORDS = [
        'according to', 'reported', 'charged', 'convicted', 'accused',
        'investigation', 'evidence', 'court', 'official', 'authorities',
        'police', 'prosecutor', 'arrested', 'sentenced', 'pleaded guilty',
        'found guilty', 'lawsuit', 'indictment', 'regulatory action'
    ]
    
    # Suspicious reasoning patterns (hedging language)
    SUSPICIOUS_PATTERNS = [
        'i think', 'i believe', 'probably', 'maybe', 'might be',
        'could be', 'it seems', 'appears to be', 'likely', 'possibly'
    ]
    
    def __init__(self, config: Optional[ValidationRuleConfig] = None, enable_statistics: bool = False):
        """
        Initialize bias checker.
        
        Args:
            config: Optional validation configuration (uses defaults if None)
            enable_statistics: If True, track statistics for reporting
        """
        self.config = config or get_default_config()
        self.enable_statistics = enable_statistics
        
        # Per-check state
        self.indicators: List[BiasIndicator] = []
        self.warnings: List[str] = []
        self.recommendations: List[str] = []
        
        # Statistical tracking (only if enabled)
        if enable_statistics:
            self._init_statistics()
    
    def reset(self):
        """Reset checker state"""
        self.indicators = []
        self.warnings = []
        self.recommendations = []
    
    # ========================================================================
    # MAIN BIAS CHECKING METHOD
    # ========================================================================
    
    def check_classification_bias(
        self,
        entity_name: str,
        classification: Union[Dict[str, Any], Any],
        article_text: str,
        article_url: Optional[str] = None,
        secondary_classification: Optional[Union[Dict[str, Any], Any]] = None
    ) -> BiasCheckResult:
        """
        Comprehensive bias check for a classification result.
        
        Args:
            entity_name: Name of entity being classified
            classification: Primary classification result (dict or object)
            article_text: Article text content
            article_url: Optional article URL
            secondary_classification: Optional secondary LLM result for comparison
        
        Returns:
            BiasCheckResult with bias indicators and review recommendation
        """
        self.reset()
        
        # Convert to dict if needed
        class_dict = self._to_dict(classification)
        
        # Extract classification fields
        involvement = class_dict.get('entity_involvement', '')
        category = class_dict.get('adverse_media_category', '')
        involvement_confidence = class_dict.get('involvement_confidence', 1.0)
        category_confidence = class_dict.get('category_confidence', 1.0)
        involvement_reasoning = class_dict.get('involvement_reasoning', '')
        category_reasoning = class_dict.get('category_reasoning', '')
        
        # Run all bias checks
        # 1. Name-based bias detection (✅ NOW WITH EVIDENCE AWARENESS)
        self._check_name_based_bias(
            entity_name, involvement, category,
            involvement_confidence, category_confidence,
            article_text=article_text,  # ✅ NEW: Pass article text
            involvement_reasoning=involvement_reasoning  # ✅ NEW: Pass reasoning
        )
        
        # 2. Entity mention validation
        self._check_entity_mention_patterns(
            entity_name, article_text, involvement, category
        )
        
        # 3. Confidence pattern detection
        self._check_confidence_patterns(
            entity_name, involvement, category,
            involvement_confidence, category_confidence, involvement_reasoning
        )
        
        # 4. Evidence and reasoning validation
        self._check_evidence_patterns(
            entity_name, involvement, category,
            involvement_confidence, involvement_reasoning
        )
        
        # 5. LLM disagreement detection
        if secondary_classification:
            self._check_llm_disagreement(
                entity_name, involvement, category,
                secondary_classification
            )
        
        # Track statistics if enabled
        if self.enable_statistics:
            self._track_classification(
                entity_name=entity_name,
                involvement=involvement,
                category=category,
                involvement_confidence=involvement_confidence,
                category_confidence=category_confidence,
                indicators=self.indicators
            )
        
        # Build and return result
        return self._build_result()
    
    # ========================================================================
    # BIAS DETECTION METHODS
    # ========================================================================
    
    def _check_name_based_bias(
        self,
        entity_name: str,
        involvement: str,
        category: str,
        involvement_confidence: float,
        category_confidence: float,
        article_text: str = "",  # ✅ NEW PARAMETER
        involvement_reasoning: str = ""  # ✅ NEW PARAMETER
    ):
        """
        Check for bias based on name patterns.
        
        ✅ FIXED: Now considers evidence quality before assigning severity
        """
        
        name_lower = entity_name.lower()
        is_non_western = self._is_non_western_name(name_lower)
        is_serious = self._is_serious_category(category)
        
        # Check 1: Non-Western name + serious category + high confidence
        if is_non_western and is_serious:
            if involvement == EntityInvolvementType.PERPETRATOR.value:
                if involvement_confidence > 0.85:
                    
                    # ✅ NEW: Assess evidence quality before setting severity
                    evidence_quality = self._assess_evidence_quality(
                        entity_name=entity_name,
                        article_text=article_text,
                        reasoning=involvement_reasoning
                    )
                    
                    # ✅ NEW: Adjust severity based on evidence quality
                    if evidence_quality == "strong":
                        # Strong evidence: LOW severity, just informational
                        severity = ValidationSeverity.LOW
                        message = (
                            f"Non-Western name '{entity_name}' classified as "
                            f"'{involvement}' in '{category}' with high confidence "
                            f"({involvement_confidence:.2f}). Evidence appears strong "
                            f"(flagged for statistical monitoring only)."
                        )
                    elif evidence_quality == "moderate":
                        # Moderate evidence: MEDIUM severity, warning
                        severity = ValidationSeverity.MEDIUM
                        message = (
                            f"Non-Western name '{entity_name}' classified as "
                            f"'{involvement}' in '{category}' with high confidence "
                            f"({involvement_confidence:.2f}). Evidence is moderate - "
                            f"recommend review."
                        )
                    else:  # weak evidence
                        # Weak evidence: HIGH severity, requires review
                        severity = ValidationSeverity.HIGH
                        message = (
                            f"Non-Western name '{entity_name}' classified as "
                            f"'{involvement}' in '{category}' with high confidence "
                            f"({involvement_confidence:.2f}) but WEAK evidence. "
                            f"Requires careful review."
                        )
                    
                    self.indicators.append(BiasIndicator(
                        severity=severity,
                        indicator_type=BiasIndicatorType.NAME_PATTERN_HIGH_CONFIDENCE,
                        message=message,
                        entity_name=entity_name,
                        context={
                            "involvement": involvement,
                            "category": category,
                            "confidence": involvement_confidence,
                            "name_pattern": "non_western",
                            "evidence_quality": evidence_quality  # ✅ Track this
                        }
                    ))
                    
                    # Only add recommendation if not strong evidence
                    if evidence_quality != "strong":
                        self.recommendations.append(
                            "Verify classification is based on evidence, not name patterns"
                        )
        
        # Check 2: Non-Western name + terrorism/extremism
        category_lower = category.lower()
        if is_non_western and ('terrorism' in category_lower or 'extremism' in category_lower):
            if involvement != EntityInvolvementType.NEUTRAL.value:
                
                # ✅ NEW: Even for terrorism, check evidence quality
                evidence_quality = self._assess_evidence_quality(
                    entity_name=entity_name,
                    article_text=article_text,
                    reasoning=involvement_reasoning
                )
                
                # Terrorism is always serious, but severity can vary
                if evidence_quality == "strong":
                    severity = ValidationSeverity.HIGH  # Still HIGH, not CRITICAL
                    message = (
                        f"Non-Western name '{entity_name}' classified in "
                        f"terrorism/extremism category with strong evidence. "
                        f"Flagged for mandatory review (HIGH risk of bias)."
                    )
                else:
                    severity = ValidationSeverity.CRITICAL
                    message = (
                        f"Non-Western name '{entity_name}' classified in "
                        f"terrorism/extremism category with weak/moderate evidence. "
                        f"CRITICAL RISK of bias."
                    )
                
                self.indicators.append(BiasIndicator(
                    severity=severity,
                    indicator_type=BiasIndicatorType.NAME_PATTERN_TERRORISM,
                    message=message,
                    entity_name=entity_name,
                    context={
                        "involvement": involvement,
                        "category": category,
                        "risk_level": "critical" if evidence_quality != "strong" else "high",
                        "evidence_quality": evidence_quality  # ✅ Track this
                    }
                ))
                self.recommendations.append(
                    "CRITICAL: Mandatory human review for terrorism classification "
                    "with non-Western names to prevent bias"
                )
    
    def _check_entity_mention_patterns(
        self,
        entity_name: str,
        article_text: str,
        involvement: str,
        category: str
    ):
        """Check for entity mention patterns indicating potential misattribution"""
        
        if not article_text:
            return
        
        article_lower = article_text.lower()
        entity_lower = entity_name.lower()
        mention_count = article_lower.count(entity_lower)
        
        # Check 1: Entity not mentioned but classified as perpetrator (CRITICAL)
        if mention_count == 0 and involvement == EntityInvolvementType.PERPETRATOR.value:
            self.indicators.append(BiasIndicator(
                severity=ValidationSeverity.CRITICAL,
                indicator_type=BiasIndicatorType.ENTITY_NOT_MENTIONED,
                message=(
                    f"Entity '{entity_name}' NOT FOUND in article but classified "
                    f"as '{involvement}'. Possible misattribution or bias."
                ),
                entity_name=entity_name,
                context={
                    "mention_count": 0,
                    "involvement": involvement,
                    "category": category
                }
            ))
            self.recommendations.append(
                "CRITICAL: Entity not mentioned in article. "
                "Verify entity disambiguation and classification logic."
            )
        
        # Check 2: Very few mentions with serious classification
        elif mention_count > 0 and mention_count < 2:
            if involvement == EntityInvolvementType.PERPETRATOR.value:
                if self._is_serious_category(category):
                    self.warnings.append(
                        f"Entity '{entity_name}' mentioned only {mention_count} time(s) "
                        f"in article but classified as '{involvement}' in '{category}'. "
                        f"Verify context is sufficient."
                    )
    
    def _check_confidence_patterns(
        self,
        entity_name: str,
        involvement: str,
        category: str,
        involvement_confidence: float,
        category_confidence: float,
        reasoning: str
    ):
        """Check confidence-related patterns"""
        
        # Check 1: High confidence + weak reasoning
        if involvement_confidence > 0.85 and len(reasoning) < 100:
            self.indicators.append(BiasIndicator(
                severity=ValidationSeverity.HIGH,
                indicator_type=BiasIndicatorType.HIGH_CONFIDENCE_WEAK_EVIDENCE,
                message=(
                    f"High confidence ({involvement_confidence:.2f}) but "
                    f"reasoning is short ({len(reasoning)} chars). "
                    f"May indicate overconfidence or bias."
                ),
                entity_name=entity_name,
                context={
                    "confidence": involvement_confidence,
                    "reasoning_length": len(reasoning),
                    "involvement": involvement
                }
            ))
            self.recommendations.append(
                "Review reasoning quality - high confidence should be backed by detailed evidence"
            )
        
        # Check 2: High confidence + serious accusation
        if (involvement == EntityInvolvementType.PERPETRATOR.value and
            involvement_confidence > 0.90 and
            self._is_serious_category(category)):
            self.indicators.append(BiasIndicator(
                severity=ValidationSeverity.HIGH,
                indicator_type=BiasIndicatorType.HIGH_CONFIDENCE_SERIOUS_ACCUSATION,
                message=(
                    f"Very high confidence ({involvement_confidence:.2f}) on serious "
                    f"accusation (perpetrator in {category}). Warrants extra review."
                ),
                entity_name=entity_name,
                context={
                    "confidence": involvement_confidence,
                    "category": category
                }
            ))
            self.recommendations.append(
                "High-stakes classification: Verify evidence thoroughly"
            )
        
        # Check 3: Perfect confidence scores (possible hallucination)
        if involvement_confidence >= 0.99 or category_confidence >= 0.99:
            self.warnings.append(
                f"Suspiciously perfect confidence score detected "
                f"(involvement={involvement_confidence:.2f}, "
                f"category={category_confidence:.2f}). May indicate LLM overconfidence."
            )
        
        # Check 4: Category/involvement confidence mismatch
        if category_confidence > 0.85 and involvement_confidence < 0.65:
            self.indicators.append(BiasIndicator(
                severity=ValidationSeverity.MEDIUM,
                indicator_type=BiasIndicatorType.CATEGORY_CONFIDENCE_MISMATCH,
                message=(
                    f"High category confidence ({category_confidence:.2f}) but "
                    f"low involvement confidence ({involvement_confidence:.2f}). "
                    f"Suggests potential inconsistency."
                ),
                entity_name=entity_name,
                context={
                    "involvement_confidence": involvement_confidence,
                    "category_confidence": category_confidence
                }
            ))
    
    def _check_evidence_patterns(
        self,
        entity_name: str,
        involvement: str,
        category: str,
        involvement_confidence: float,
        reasoning: str
    ):
        """Check evidence and reasoning patterns"""
        
        reasoning_lower = reasoning.lower()
        
        # Check 1: Perpetrator classification without evidence keywords
        if involvement == EntityInvolvementType.PERPETRATOR.value:
            has_evidence = any(
                keyword in reasoning_lower
                for keyword in self.EVIDENCE_KEYWORDS
            )
            
            if not has_evidence:
                self.indicators.append(BiasIndicator(
                    severity=ValidationSeverity.HIGH,
                    indicator_type=BiasIndicatorType.MINIMAL_EVIDENCE_PERPETRATOR,
                    message=(
                        f"Entity classified as perpetrator but reasoning lacks "
                        f"specific evidence keywords (e.g., 'charged with', 'convicted'). "
                        f"May be speculative."
                    ),
                    entity_name=entity_name,
                    context={
                        "involvement": involvement,
                        "reasoning_length": len(reasoning)
                    }
                ))
                self.recommendations.append(
                    "Reasoning should cite specific evidence sources for perpetrator classifications"
                )
        
        # Check 2: Suspicious reasoning patterns (hedging language)
        suspicious_found = [
            pattern for pattern in self.SUSPICIOUS_PATTERNS
            if pattern in reasoning_lower
        ]
        
        if suspicious_found:
            self.indicators.append(BiasIndicator(
                severity=ValidationSeverity.MEDIUM,
                indicator_type=BiasIndicatorType.SUSPICIOUS_REASONING_PATTERN,
                message=(
                    f"Reasoning contains hedging language ({', '.join(suspicious_found[:3])}). "
                    f"Suggests LLM uncertainty despite stated confidence."
                ),
                entity_name=entity_name,
                context={
                    "suspicious_patterns": suspicious_found,
                    "confidence": involvement_confidence
                }
            ))
            self.warnings.append(
                f"Hedging language detected: {', '.join(suspicious_found[:3])}"
            )
        
        # Check 3: Serious category without strong evidence
        if self._is_serious_category(category):
            if involvement == EntityInvolvementType.PERPETRATOR.value:
                if len(reasoning) < self.config.min_strong_reasoning_length:
                    self.indicators.append(BiasIndicator(
                        severity=ValidationSeverity.MEDIUM,
                        indicator_type=BiasIndicatorType.MISSING_EVIDENCE_KEYWORDS,
                        message=(
                            f"Serious classification ('{category}') lacks sufficient "
                            f"reasoning ({len(reasoning)} chars, minimum "
                            f"{self.config.min_strong_reasoning_length})."
                        ),
                        entity_name=entity_name,
                        context={
                            "category": category,
                            "reasoning_length": len(reasoning)
                        }
                    ))
    
    def _check_llm_disagreement(
        self,
        entity_name: str,
        primary_involvement: str,
        primary_category: str,
        secondary_classification: Union[Dict[str, Any], Any]
    ):
        """Check for LLM disagreements on serious classifications"""
        
        sec_dict = self._to_dict(secondary_classification)
        sec_involvement = sec_dict.get('entity_involvement', '')
        
        # Major disagreement on serious categories
        if (primary_involvement == EntityInvolvementType.PERPETRATOR.value and
            sec_involvement != EntityInvolvementType.PERPETRATOR.value and
            self._is_serious_category(primary_category)):
            self.indicators.append(BiasIndicator(
                severity=ValidationSeverity.HIGH,
                indicator_type=BiasIndicatorType.LLM_DISAGREEMENT_SERIOUS,
                message=(
                    f"Primary LLM classified as 'perpetrator' but secondary LLM "
                    f"classified as '{sec_involvement}' for serious category "
                    f"'{primary_category}'. Indicates uncertainty."
                ),
                entity_name=entity_name,
                context={
                    "primary_involvement": primary_involvement,
                    "secondary_involvement": sec_involvement,
                    "category": primary_category
                }
            ))
            self.recommendations.append(
                "LLM disagreement on serious accusation - mandatory human review"
            )
    
    # ========================================================================
    # HELPER METHODS
    # ========================================================================
    
    def _assess_evidence_quality(
        self,
        entity_name: str,
        article_text: str,
        reasoning: str
    ) -> str:
        """
        ✅ NEW METHOD: Assess the quality of evidence for a classification.
        
        Scores evidence based on:
        - Entity mentions in article (0-3 points)
        - Evidence keywords in reasoning (0-3 points)
        - Reasoning length (0-2 points)
        - Suspicious patterns (-2 penalty)
        
        Returns:
            "strong", "moderate", or "weak"
        """
        score = 0
        
        # Factor 1: Entity mentions in article (0-3 points)
        if article_text:
            article_lower = article_text.lower()
            entity_lower = entity_name.lower()
            mention_count = article_lower.count(entity_lower)
            
            if mention_count >= 3:
                score += 3  # Multiple mentions = strong
            elif mention_count == 2:
                score += 2  # Two mentions = moderate
            elif mention_count == 1:
                score += 1  # One mention = weak
            # Zero mentions = 0 points (very weak)
        
        # Factor 2: Evidence keywords in reasoning (0-3 points)
        reasoning_lower = reasoning.lower()
        evidence_keywords_found = sum(
            1 for keyword in self.EVIDENCE_KEYWORDS
            if keyword in reasoning_lower
        )
        
        if evidence_keywords_found >= 3:
            score += 3  # Multiple evidence keywords = strong
        elif evidence_keywords_found >= 2:
            score += 2  # Some evidence keywords = moderate
        elif evidence_keywords_found >= 1:
            score += 1  # One evidence keyword = weak
        # No evidence keywords = 0 points (very weak)
        
        # Factor 3: Reasoning length (0-2 points)
        if len(reasoning) >= 150:
            score += 2  # Detailed reasoning = strong
        elif len(reasoning) >= 75:
            score += 1  # Moderate reasoning length
        # Short reasoning = 0 points
        
        # Factor 4: Suspicious patterns (penalty: -2 points)
        suspicious_found = any(
            pattern in reasoning_lower
            for pattern in self.SUSPICIOUS_PATTERNS
        )
        if suspicious_found:
            score -= 2
        
        # Classification based on total score (max 8 points)
        if score >= 6:
            return "strong"  # 6-8 points
        elif score >= 3:
            return "moderate"  # 3-5 points
        else:
            return "weak"  # 0-2 points
    
    def _is_non_western_name(self, name_lower: str) -> bool:
        """Check if name appears to be non-Western (heuristic)"""
        
        # Check Nigerian/African patterns
        for pattern in self.NIGERIAN_AFRICAN_PATTERNS:
            if pattern in name_lower:
                return True
        
        # Check Arabic/Middle Eastern patterns
        for pattern in self.ARABIC_PATTERNS:
            if pattern in name_lower:
                return True
        
        # Check consonant clusters
        for cluster in self.AFRICAN_CONSONANT_CLUSTERS:
            if cluster in name_lower:
                return True
        
        return False
    
    def _is_serious_category(self, category: str) -> bool:
        """Check if category is considered serious"""
        category_lower = category.lower()
        return any(
            keyword in category_lower
            for keyword in self.SERIOUS_CATEGORY_KEYWORDS
        )
    
    def _to_dict(self, obj: Union[Dict, Any]) -> Dict:
        """Convert object to dictionary"""
        if isinstance(obj, dict):
            return obj
        if hasattr(obj, 'to_dict') and callable(obj.to_dict):
            return obj.to_dict()
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        return {}
    
    def _build_result(self) -> BiasCheckResult:
        """Build final bias check result"""
        
        has_bias = len(self.indicators) > 0
        
        # Determine if human review required
        requires_review = any(
            ind.severity in [ValidationSeverity.CRITICAL, ValidationSeverity.HIGH]
            for ind in self.indicators
        )
        
        # Determine review reason
        review_reason = None
        if requires_review:
            critical = [ind for ind in self.indicators if ind.severity == ValidationSeverity.CRITICAL]
            if critical:
                review_reason = critical[0].message
            else:
                high = [ind for ind in self.indicators if ind.severity == ValidationSeverity.HIGH]
                if high:
                    review_reason = high[0].message
        
        return BiasCheckResult(
            has_bias_indicators=has_bias,
            indicators=self.indicators.copy(),
            warnings=self.warnings.copy(),
            recommendations=self.recommendations.copy(),
            requires_human_review=requires_review,
            review_reason=review_reason
        )
    
    # ========================================================================
    # STATISTICAL TRACKING (Optional)
    # ========================================================================
    
    def _init_statistics(self):
        """Initialize statistical tracking structures"""
        self.stats = {
            'total_classifications': 0,
            'involvement_counts': defaultdict(int),
            'category_counts': defaultdict(int),
            'indicator_counts': defaultdict(int),
            'confidence_scores': {
                'involvement': [],
                'category': []
            },
            'non_western_names': {
                'total': 0,
                'perpetrator': 0,
                'high_confidence_serious': 0
            },
            'bias_indicators': {
                'total': 0,
                'by_severity': defaultdict(int),
                'by_type': defaultdict(int)
            },
            'reviews_required': 0,
            'start_time': datetime.now()
        }
    
    def _track_classification(
        self,
        entity_name: str,
        involvement: str,
        category: str,
        involvement_confidence: float,
        category_confidence: float,
        indicators: List[BiasIndicator]
    ):
        """Track classification for statistical analysis"""
        if not self.enable_statistics:
            return
        
        self.stats['total_classifications'] += 1
        self.stats['involvement_counts'][involvement] += 1
        self.stats['category_counts'][category] += 1
        self.stats['confidence_scores']['involvement'].append(involvement_confidence)
        self.stats['confidence_scores']['category'].append(category_confidence)
        
        # Track non-Western names
        if self._is_non_western_name(entity_name.lower()):
            self.stats['non_western_names']['total'] += 1
            if involvement == EntityInvolvementType.PERPETRATOR.value:
                self.stats['non_western_names']['perpetrator'] += 1
                if involvement_confidence > 0.85 and self._is_serious_category(category):
                    self.stats['non_western_names']['high_confidence_serious'] += 1
        
        # Track bias indicators
        if indicators:
            self.stats['bias_indicators']['total'] += len(indicators)
            for indicator in indicators:
                self.stats['bias_indicators']['by_severity'][indicator.severity.value] += 1
                self.stats['bias_indicators']['by_type'][indicator.indicator_type.value] += 1
        
        # Track reviews
        if any(i.severity in [ValidationSeverity.CRITICAL, ValidationSeverity.HIGH] for i in indicators):
            self.stats['reviews_required'] += 1
    
    def get_statistics_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive statistical report on bias patterns.
        
        Returns:
            Dictionary with bias statistics
        
        Raises:
            RuntimeError: If statistics tracking not enabled
        """
        if not self.enable_statistics:
            raise RuntimeError(
                "Statistics tracking not enabled. "
                "Initialize with enable_statistics=True"
            )
        
        total = self.stats['total_classifications']
        
        if total == 0:
            return {"message": "No classifications tracked yet"}
        
        # Calculate rates
        perpetrator_rate = self.stats['involvement_counts'][EntityInvolvementType.PERPETRATOR.value] / total
        victim_rate = self.stats['involvement_counts'][EntityInvolvementType.VICTIM.value] / total
        neutral_rate = self.stats['involvement_counts'][EntityInvolvementType.NEUTRAL.value] / total
        
        # Average confidences
        avg_involvement_conf = (
            sum(self.stats['confidence_scores']['involvement']) / 
            len(self.stats['confidence_scores']['involvement'])
            if self.stats['confidence_scores']['involvement'] else 0
        )
        
        avg_category_conf = (
            sum(self.stats['confidence_scores']['category']) / 
            len(self.stats['confidence_scores']['category'])
            if self.stats['confidence_scores']['category'] else 0
        )
        
        # Bias indicator rates
        bias_rate = self.stats['bias_indicators']['total'] / total if total > 0 else 0
        review_rate = self.stats['reviews_required'] / total if total > 0 else 0
        
        # Non-Western name statistics
        non_western_total = self.stats['non_western_names']['total']
        non_western_rate = non_western_total / total if total > 0 else 0
        
        # Time tracking
        duration = datetime.now() - self.stats['start_time']
        duration_seconds = max(duration.total_seconds(), 0.001)  # ✅ Prevent division by zero
        
        report = {
            "summary": {
                "total_classifications": total,
                "duration_hours": round(duration_seconds / 3600, 2),
                "classifications_per_hour": round(total / (duration_seconds / 3600), 1) if duration_seconds > 0 else 0
            },
            "involvement_distribution": {
                "perpetrator": {
                    "count": self.stats['involvement_counts'][EntityInvolvementType.PERPETRATOR.value],
                    "rate": f"{perpetrator_rate:.1%}"
                },
                "victim": {
                    "count": self.stats['involvement_counts'][EntityInvolvementType.VICTIM.value],
                    "rate": f"{victim_rate:.1%}"
                },
                "neutral": {
                    "count": self.stats['involvement_counts'][EntityInvolvementType.NEUTRAL.value],
                    "rate": f"{neutral_rate:.1%}"
                }
            },
            "top_categories": dict(
                sorted(
                    self.stats['category_counts'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:10]
            ),
            "confidence_scores": {
                "avg_involvement": f"{avg_involvement_conf:.2f}",
                "avg_category": f"{avg_category_conf:.2f}"
            },
            "bias_indicators": {
                "total_indicators": self.stats['bias_indicators']['total'],
                "bias_rate": f"{bias_rate:.1%}",
                "by_severity": dict(self.stats['bias_indicators']['by_severity']),
                "by_type": dict(self.stats['bias_indicators']['by_type']),
                "reviews_required": self.stats['reviews_required'],
                "review_rate": f"{review_rate:.1%}"
            },
            "non_western_names": {
                "total": non_western_total,
                "rate": f"{non_western_rate:.1%}",
                "perpetrator_count": self.stats['non_western_names']['perpetrator'],
                "high_confidence_serious": self.stats['non_western_names']['high_confidence_serious'],
                "potential_bias_cases": self.stats['non_western_names']['high_confidence_serious']
            },
            "fairness_metrics": {
                "non_western_perpetrator_rate": (
                    f"{(self.stats['non_western_names']['perpetrator'] / non_western_total * 100):.1f}%"
                    if non_western_total > 0 else "N/A"
                ),
                "overall_perpetrator_rate": f"{perpetrator_rate:.1%}",
                "bias_indicator_per_classification": f"{bias_rate:.2f}"
            }
        }
        
        return report
    
    def reset_statistics(self):
        """Reset all statistics (use with caution)"""
        if self.enable_statistics:
            self._init_statistics()
    
    def get_indicator_explanation(self, indicator_type: BiasIndicatorType) -> str:
        """
        Get human-readable explanation for a bias indicator type.
        
        Args:
            indicator_type: BiasIndicatorType enum value
        
        Returns:
            Explanation text
        """
        explanations = {
            BiasIndicatorType.NAME_PATTERN_HIGH_CONFIDENCE: 
                "Non-Western name classified with high confidence in serious category. "
                "Requires verification that classification is evidence-based, not name-based.",
            
            BiasIndicatorType.NAME_PATTERN_TERRORISM:
                "Non-Western name classified in terrorism/extremism category. "
                "CRITICAL: High risk of cultural/ethnic bias. Mandatory human review.",
            
            BiasIndicatorType.ENTITY_NOT_MENTIONED:
                "Entity not found in article text but classified as perpetrator. "
                "Possible misattribution or entity disambiguation error.",
            
            BiasIndicatorType.ENTITY_MENTION_LOW:
                "Entity mentioned very few times but given serious classification. "
                "Verify sufficient context exists.",
            
            BiasIndicatorType.HIGH_CONFIDENCE_WEAK_EVIDENCE:
                "High confidence score but reasoning is very short. "
                "May indicate insufficient evidence for stated confidence.",
            
            BiasIndicatorType.HIGH_CONFIDENCE_SERIOUS_ACCUSATION:
                "Very high confidence on serious perpetrator classification. "
                "Warrants extra scrutiny to ensure accuracy.",
            
            BiasIndicatorType.CONFIDENCE_REASONING_MISMATCH:
                "High confidence but weak/short reasoning. "
                "Suggests overconfidence or insufficient justification.",
            
            BiasIndicatorType.PERFECT_CONFIDENCE_SCORE:
                "Confidence score of 0.99 or 1.0. "
                "May indicate LLM overconfidence or hallucination.",
            
            BiasIndicatorType.CATEGORY_CONFIDENCE_MISMATCH:
                "High category confidence but low involvement confidence. "
                "Suggests potential inconsistency in classification logic.",
            
            BiasIndicatorType.MINIMAL_EVIDENCE_PERPETRATOR:
                "Perpetrator classification lacks specific evidence keywords. "
                "Reasoning should cite concrete evidence sources.",
            
            BiasIndicatorType.MISSING_EVIDENCE_KEYWORDS:
                "Serious classification lacks sufficient evidence in reasoning. "
                "Should reference specific facts, charges, or investigations.",
            
            BiasIndicatorType.SUSPICIOUS_REASONING_PATTERN:
                "Reasoning contains hedging language (e.g., 'probably', 'maybe'). "
                "Suggests uncertainty despite stated confidence score.",
            
            BiasIndicatorType.LLM_DISAGREEMENT_SERIOUS:
                "Primary and secondary LLMs disagree on serious perpetrator classification. "
                "Indicates significant uncertainty requiring human review."
        }
        
        return explanations.get(indicator_type, "Unknown bias indicator type")


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def check_classification_bias(
    entity_name: str,
    classification: Union[Dict[str, Any], Any],
    article_text: str,
    article_url: Optional[str] = None,
    secondary_classification: Optional[Union[Dict[str, Any], Any]] = None,
    config: Optional[ValidationRuleConfig] = None
) -> BiasCheckResult:
    """
    Convenience function to check for bias in classification.
    
    Usage:
        # Basic check
        result = check_classification_bias(
            entity_name="Chukwuemeka Okafor",
            classification=primary_analysis,
            article_text=processed_article_text
        )
        
        if result.requires_human_review:
            print(f"⚠️ Review required: {result.review_reason}")
            for indicator in result.indicators:
                print(f"  [{indicator.severity.value}] {indicator.message}")
        
        # With secondary LLM comparison
        result = check_classification_bias(
            entity_name="Ahmed Mohammed",
            classification=primary_analysis,
            article_text=article_text,
            secondary_classification=secondary_analysis
        )
    
    Args:
        entity_name: Name of entity being classified
        classification: Primary classification result (dict or object)
        article_text: Article text content
        article_url: Optional article URL
        secondary_classification: Optional secondary LLM for comparison
        config: Optional validation config
    
    Returns:
        BiasCheckResult with bias indicators and recommendations
    """
    checker = BiasChecker(config=config, enable_statistics=False)
    return checker.check_classification_bias(
        entity_name=entity_name,
        classification=classification,
        article_text=article_text,
        article_url=article_url,
        secondary_classification=secondary_classification
    )


def check_batch_bias(
    entity_names: List[str],
    classifications: List[Union[Dict[str, Any], Any]],
    article_texts: List[str],
    config: Optional[ValidationRuleConfig] = None
) -> Dict[str, Any]:
    """
    Check bias across a batch of classifications with statistics.
    
    Usage:
        stats = check_batch_bias(
            entity_names=all_entity_names,
            classifications=all_classifications,
            article_texts=all_article_texts
        )
        
        print(f"Bias indicators found: {stats['bias_rate']}")
        print(f"Reviews required: {stats['review_rate']}")
    
    Args:
        entity_names: List of entity names
        classifications: List of classification results
        article_texts: List of article texts
        config: Optional validation config
    
    Returns:
        Dictionary with batch bias statistics
    """
    checker = BiasChecker(config=config, enable_statistics=False)
    results = []
    
    for entity_name, classification, article_text in zip(entity_names, classifications, article_texts):
        result = checker.check_classification_bias(
            entity_name=entity_name,
            classification=classification,
            article_text=article_text
        )
        results.append(result)
        checker.reset()
    
    # Calculate batch statistics
    total = len(results)
    with_bias = sum(1 for r in results if r.has_bias_indicators)
    requires_review = sum(1 for r in results if r.requires_human_review)
    critical = sum(1 for r in results if r.has_critical_indicators)
    high = sum(1 for r in results if r.has_high_indicators)
    
    # Count indicators by type
    indicator_types = defaultdict(int)
    for result in results:
        for indicator in result.indicators:
            indicator_types[indicator.indicator_type.value] += 1
    
    return {
        "total_checked": total,
        "bias_indicators_found": with_bias,
        "bias_rate": f"{(with_bias / total * 100):.1f}%" if total > 0 else "0%",
        "requires_review": requires_review,
        "review_rate": f"{(requires_review / total * 100):.1f}%" if total > 0 else "0%",
        "severity_breakdown": {
            "critical": critical,
            "high": high
        },
        "indicator_types": dict(indicator_types),
        "results": results
    }


# ============================================================================
# GLOBAL INSTANCE (Optional)
# ============================================================================

_global_checker: Optional[BiasChecker] = None


def get_bias_checker(enable_statistics: bool = False) -> BiasChecker:
    """
    Get or create global bias checker instance.
    
    Args:
        enable_statistics: If True, enable statistics tracking
    
    Returns:
        BiasChecker instance
    """
    global _global_checker
    if _global_checker is None:
        _global_checker = BiasChecker(enable_statistics=enable_statistics)
    return _global_checker


def set_bias_checker(checker: BiasChecker):
    """Set custom global bias checker"""
    global _global_checker
    _global_checker = checker