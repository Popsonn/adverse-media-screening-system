"""
Guardrails Package for Adverse Media Screening System

Security and reliability guardrails to protect the LLM-based workflow:
- Input validation: Prevents prompt injection, XSS, and malformed inputs
- Output validation: Ensures LLM outputs meet quality and safety standards (coming soon)
- Rate limiting: Protects against DoS and excessive API usage (coming soon)

Usage:
    from guardrails import validate_entity_input, ValidationError
    
    result = validate_entity_input("John Smith", "Software Engineer")
    if not result.is_valid:
        raise ValidationError(result.error_message)
"""

# Input Validator (Available)
from .input_validator import (
    InputValidator,
    ValidationError,
    ValidationResult,
    ValidationSeverity,
    validate_entity_input
)

# Public API
__all__ = [
    # Input validation
    'InputValidator',
    'ValidationError',
    'ValidationResult',
    'ValidationSeverity',
    'validate_entity_input',
]

__version__ = '0.1.0'