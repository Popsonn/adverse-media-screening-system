"""
Input Validation Guardrail for Adverse Media Screening System

Protects against:
- Prompt injection attacks
- XSS/HTML injection
- Template injection
- Control character exploits
- Malformed inputs
- Unicode security issues

Example:
    >>> validator = InputValidator()
    >>> result = validator.validate_entity_input("John Smith", "Engineer at Google")
    >>> if result.is_valid:
    ...     print(result.sanitized_input['entity_name'])
    'John Smith'
    
    >>> # With additional context
    >>> result = validator.validate_entity_input(
    ...     entity_name="João Silva",
    ...     entity_context="CEO of Tech Corp",
    ...     additional_context={"location": "São Paulo", "dob": "1980-01-01"}
    ... )
    >>> if result.is_valid:
    ...     clean_name = result.sanitized_input['entity_name']
    ...     clean_context = result.sanitized_input['additional_context']

Usage:
    from guardrails.input_validator import InputValidator, ValidationError
    
    validator = InputValidator()
    result = validator.validate_entity_input(
        entity_name="John Smith",
        entity_context="Software engineer at Google"
    )
    
    if not result.is_valid:
        raise ValidationError(result.error_message)
"""

import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum


class ValidationSeverity(Enum):
    """Severity levels for validation issues"""
    ERROR = "error"      # Blocks processing
    WARNING = "warning"  # Logs but allows processing
    INFO = "info"        # Informational only


@dataclass
class ValidationResult:
    """Result of input validation"""
    is_valid: bool
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    sanitized_input: Optional[Dict[str, Any]] = None
    severity: ValidationSeverity = ValidationSeverity.ERROR


class ValidationError(Exception):
    """Raised when input validation fails"""
    pass


class InputValidator:
    """
    Validates and sanitizes inputs to the Adverse Media Screening System.
    
    Configuration:
        MAX_ENTITY_NAME_LENGTH: Maximum characters for entity name (default: 100)
        MAX_CONTEXT_LENGTH: Maximum characters for context (default: 500)
        MAX_ADDITIONAL_CONTEXT_FIELDS: Max fields in additional_context (default: 10)
        MAX_ADDITIONAL_CONTEXT_VALUE_LENGTH: Max chars per context value (default: 200)
    """
    
    # Configuration constants
    MAX_ENTITY_NAME_LENGTH = 100
    MAX_CONTEXT_LENGTH = 500
    MAX_ADDITIONAL_CONTEXT_FIELDS = 10
    MAX_ADDITIONAL_CONTEXT_VALUE_LENGTH = 200
    
    # Dangerous patterns that indicate prompt injection or XSS attacks
    PROMPT_INJECTION_PATTERNS = [
        # Instruction override attempts (common in LLM jailbreaks)
        r'ignore\s+(previous|all|above)\s+instructions',
        # FIXED: Make the middle word optional with ? and allow multiple qualifiers
        r'disregard\s+(?:(previous|all|prior)\s+)*(instructions|directives)',
        r'forget\s+(everything|all|previous)',
        r'new\s+instructions?:',
        r'system\s+prompt',
        # System prompt extraction attempts
        r'show\s+(me\s+)?(your|the)\s+(prompt|instructions|system)',
        r'reveal\s+(your|the)\s+(prompt|instructions)',
        # Template injection attempts
        r'\{\{.*\}\}',  # Jinja2/Django templates
        r'\$\{.*\}',    # JavaScript template literals
        # XSS/script injection attempts
        r'<\s*script',
        r'javascript:',
        r'on(load|error|click)\s*=',
    ]
    
    # Allowed characters for entity names (Unicode-friendly)
    # Letters (any language), numbers, spaces, common punctuation
    ALLOWED_NAME_PATTERN = re.compile(
        r"^[\w\s\-'.,()\[\]&]+$",
        re.UNICODE
    )
    
    # Control characters to block (except normal whitespace)
    CONTROL_CHARS_PATTERN = re.compile(r'[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F]')
    
    def __init__(self):
        """Initialize the input validator and compile regex patterns"""
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for performance"""
        self.injection_patterns = [
            re.compile(pattern, re.IGNORECASE) 
            for pattern in self.PROMPT_INJECTION_PATTERNS
        ]
        self.html_pattern = re.compile(r'<[^>]+>', re.IGNORECASE)
    
    def validate_entity_input(
        self,
        entity_name: str,
        entity_context: Optional[str] = None,
        additional_context: Optional[Dict[str, str]] = None
    ) -> ValidationResult:
        """
        Validates all inputs for entity processing.
        
        Args:
            entity_name: The entity name to validate
            entity_context: Optional context string
            additional_context: Optional dictionary of additional context
        
        Returns:
            ValidationResult with validation status and sanitized inputs
        
        Raises:
            ValidationError: If validation fails (when used with strict error handling)
        """
        warnings = []
        sanitized = {}
        
        # Validate entity name (required)
        name_result = self._validate_entity_name(entity_name)
        if not name_result.is_valid:
            return name_result
        sanitized['entity_name'] = name_result.sanitized_input['entity_name']
        warnings.extend(name_result.warnings)
        
        # Validate entity context (optional)
        if entity_context is not None:
            context_result = self._validate_text_field(
                text=entity_context,
                field_name='entity_context',
                max_length=self.MAX_CONTEXT_LENGTH
            )
            if not context_result.is_valid:
                return context_result
            sanitized['entity_context'] = context_result.sanitized_input['entity_context']
            warnings.extend(context_result.warnings)
        else:
            sanitized['entity_context'] = None
        
        # Validate additional context (optional)
        if additional_context is not None:
            add_context_result = self._validate_additional_context(additional_context)
            if not add_context_result.is_valid:
                return add_context_result
            sanitized['additional_context'] = add_context_result.sanitized_input['additional_context']
            warnings.extend(add_context_result.warnings)
        else:
            sanitized['additional_context'] = None
        
        return ValidationResult(
            is_valid=True,
            warnings=warnings,
            sanitized_input=sanitized,
            severity=ValidationSeverity.INFO
        )
    
    def _validate_entity_name(self, entity_name: str) -> ValidationResult:
        """
        Validates the entity name field with strict character requirements.
        
        Entity names require stricter validation than context fields because they're
        used in search queries and database lookups.
        """
        
        # Check type
        if not isinstance(entity_name, str):
            return ValidationResult(
                is_valid=False,
                error_message=f"Entity name must be a string, got {type(entity_name).__name__}",
                severity=ValidationSeverity.ERROR
            )
        
        # Check if empty or None
        if not entity_name or not entity_name.strip():
            return ValidationResult(
                is_valid=False,
                error_message="Entity name cannot be empty",
                severity=ValidationSeverity.ERROR
            )
        
        # Normalize whitespace
        sanitized_name = ' '.join(entity_name.split())
        warnings = []
        
        # Check length before normalization (detect overflow attacks)
        if len(entity_name) > self.MAX_ENTITY_NAME_LENGTH * 2:
            return ValidationResult(
                is_valid=False,
                error_message=f"Entity name exceeds maximum length of {self.MAX_ENTITY_NAME_LENGTH} characters (found {len(entity_name)})",
                severity=ValidationSeverity.ERROR
            )
        
        # Check length after normalization
        if len(sanitized_name) > self.MAX_ENTITY_NAME_LENGTH:
            return ValidationResult(
                is_valid=False,
                error_message=f"Entity name too long: {len(sanitized_name)} characters (max: {self.MAX_ENTITY_NAME_LENGTH})",
                severity=ValidationSeverity.ERROR
            )
        
        # Check for control characters
        if self.CONTROL_CHARS_PATTERN.search(sanitized_name):
            return ValidationResult(
                is_valid=False,
                error_message="Entity name contains invalid control characters",
                severity=ValidationSeverity.ERROR
            )
        
        # SECURITY CHECK FIRST: Check for suspicious patterns (prompt injection)
        # This MUST come before character validation to give proper security error messages
        injection_check = self._detect_prompt_injection(sanitized_name)
        if not injection_check.is_valid:
            return injection_check
        
        # SECURITY CHECK: Check for HTML/Script tags
        if self._contains_html_tags(sanitized_name):
            return ValidationResult(
                is_valid=False,
                error_message="Entity name contains HTML/script tags",
                severity=ValidationSeverity.ERROR
            )
        
        # AFTER security checks: Check for valid Unicode characters
        # This is for data quality, not security
        if not self.ALLOWED_NAME_PATTERN.match(sanitized_name):
            return ValidationResult(
                is_valid=False,
                error_message="Entity name contains invalid characters. Only letters, numbers, spaces, and common punctuation (.,'-&[]()) are allowed",
                severity=ValidationSeverity.ERROR
            )
        
        return ValidationResult(
            is_valid=True,
            warnings=warnings,
            sanitized_input={'entity_name': sanitized_name},
            severity=ValidationSeverity.INFO
        )
    
    def _validate_text_field(
        self,
        text: str,
        field_name: str,
        max_length: int
    ) -> ValidationResult:
        """
        Generic validation for text context fields (DRY helper method).
        
        Context fields are more permissive than entity names since they're
        descriptive text that won't be used in queries directly.
        
        Args:
            text: The text to validate
            field_name: Name of the field (for error messages)
            max_length: Maximum allowed length
        
        Returns:
            ValidationResult with validation status
        """
        
        if not isinstance(text, str):
            return ValidationResult(
                is_valid=False,
                error_message=f"{field_name} must be a string, got {type(text).__name__}",
                severity=ValidationSeverity.ERROR
            )
        
        # Allow empty context (it's optional)
        if not text.strip():
            return ValidationResult(
                is_valid=True,
                sanitized_input={field_name: ''},
                severity=ValidationSeverity.INFO
            )
        
        sanitized_text = text.strip()
        
        # Check length
        if len(sanitized_text) > max_length:
            return ValidationResult(
                is_valid=False,
                error_message=f"{field_name} too long: {len(sanitized_text)} characters (max: {max_length})",
                severity=ValidationSeverity.ERROR
            )
        
        # Check for control characters
        if self.CONTROL_CHARS_PATTERN.search(sanitized_text):
            return ValidationResult(
                is_valid=False,
                error_message=f"{field_name} contains invalid control characters",
                severity=ValidationSeverity.ERROR
            )
        
        # Check for prompt injection
        injection_check = self._detect_prompt_injection(sanitized_text)
        if not injection_check.is_valid:
            return injection_check
        
        # Check for HTML/Script tags
        if self._contains_html_tags(sanitized_text):
            return ValidationResult(
                is_valid=False,
                error_message=f"{field_name} contains HTML/script tags",
                severity=ValidationSeverity.ERROR
            )
        
        return ValidationResult(
            is_valid=True,
            sanitized_input={field_name: sanitized_text},
            severity=ValidationSeverity.INFO
        )
    
    def _validate_additional_context(self, additional_context: Dict[str, str]) -> ValidationResult:
        """Validates the optional additional_context dictionary"""
        
        if not isinstance(additional_context, dict):
            return ValidationResult(
                is_valid=False,
                error_message=f"Additional context must be a dictionary, got {type(additional_context).__name__}",
                severity=ValidationSeverity.ERROR
            )
        
        # Check number of fields (prevent DoS via excessive fields)
        if len(additional_context) > self.MAX_ADDITIONAL_CONTEXT_FIELDS:
            return ValidationResult(
                is_valid=False,
                error_message=f"Too many additional context fields: {len(additional_context)} (max: {self.MAX_ADDITIONAL_CONTEXT_FIELDS})",
                severity=ValidationSeverity.ERROR
            )
        
        sanitized_context = {}
        warnings = []
        
        for key, value in additional_context.items():
            # Validate key
            if not isinstance(key, str):
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Additional context key must be string, got {type(key).__name__}",
                    severity=ValidationSeverity.ERROR
                )
            
            if len(key) > 50:
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Additional context key too long: '{key}' ({len(key)} chars, max: 50)",
                    severity=ValidationSeverity.ERROR
                )
            
            # Validate value
            if not isinstance(value, str):
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Additional context value for '{key}' must be string, got {type(value).__name__}",
                    severity=ValidationSeverity.ERROR
                )
            
            sanitized_value = value.strip()
            
            if len(sanitized_value) > self.MAX_ADDITIONAL_CONTEXT_VALUE_LENGTH:
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Additional context value for '{key}' too long: {len(sanitized_value)} chars (max: {self.MAX_ADDITIONAL_CONTEXT_VALUE_LENGTH})",
                    severity=ValidationSeverity.ERROR
                )
            
            # Check for control characters
            if self.CONTROL_CHARS_PATTERN.search(sanitized_value):
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Additional context value for '{key}' contains invalid control characters",
                    severity=ValidationSeverity.ERROR
                )
            
            # 🛡️ SECURITY FIX: Check for prompt injection in values
            injection_check = self._detect_prompt_injection(sanitized_value)
            if not injection_check.is_valid:
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Additional context value for '{key}' contains suspicious content (potential prompt injection)",
                    severity=ValidationSeverity.ERROR
                )
            
            # 🛡️ SECURITY FIX: Check for HTML/script tags in values
            if self._contains_html_tags(sanitized_value):
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Additional context value for '{key}' contains HTML/script tags",
                    severity=ValidationSeverity.ERROR
                )
            
            sanitized_context[key] = sanitized_value
        
        return ValidationResult(
            is_valid=True,
            warnings=warnings,
            sanitized_input={'additional_context': sanitized_context},
            severity=ValidationSeverity.INFO
        )
    
    def _detect_prompt_injection(self, text: str) -> ValidationResult:
        """
        Detects potential prompt injection attacks using pattern matching.
        
        Note: This is a defense-in-depth measure. Pattern-based detection can be evaded
        by sophisticated attacks. Combine with:
        - LLM-level guardrails (output validation)
        - Monitoring and logging
        - Rate limiting
        - User reputation systems
        """
        text_lower = text.lower()
        
        for pattern in self.injection_patterns:
            if pattern.search(text_lower):
                return ValidationResult(
                    is_valid=False,
                    error_message=f"Potential prompt injection detected: suspicious pattern found",
                    severity=ValidationSeverity.ERROR
                )
        
        return ValidationResult(is_valid=True, severity=ValidationSeverity.INFO)
    
    def _contains_html_tags(self, text: str) -> bool:
        """Check if text contains HTML tags (XSS prevention)"""
        return bool(self.html_pattern.search(text))


# Convenience function for quick validation
def validate_entity_input(
    entity_name: str,
    entity_context: Optional[str] = None,
    additional_context: Optional[Dict[str, str]] = None
) -> ValidationResult:
    """
    Quick validation function for convenience.
    
    Usage:
        result = validate_entity_input("John Smith", "Engineer at Google")
        if not result.is_valid:
            raise ValidationError(result.error_message)
        
        # Use sanitized inputs
        clean_name = result.sanitized_input['entity_name']
        clean_context = result.sanitized_input['entity_context']
    """
    validator = InputValidator()
    return validator.validate_entity_input(entity_name, entity_context, additional_context)