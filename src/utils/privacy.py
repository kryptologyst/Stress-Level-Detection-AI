"""Privacy and de-identification utilities for stress detection."""

import re
from typing import List, Dict, Any, Optional
import logging
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

logger = logging.getLogger(__name__)


class PrivacyProtector:
    """Privacy protection utilities for text de-identification."""
    
    def __init__(self, enable_presidio: bool = True):
        """Initialize privacy protector.
        
        Args:
            enable_presidio: Whether to use Presidio for advanced de-identification
        """
        self.enable_presidio = enable_presidio
        
        if enable_presidio:
            try:
                self.analyzer = AnalyzerEngine()
                self.anonymizer = AnonymizerEngine()
                logger.info("Presidio privacy protection enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize Presidio: {e}")
                self.enable_presidio = False
        
        # Common PHI patterns
        self.phi_patterns = {
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'phone': r'\b\d{3}-\d{3}-\d{4}\b',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'date': r'\b\d{1,2}/\d{1,2}/\d{4}\b',
            'zip': r'\b\d{5}(-\d{4})?\b',
            'credit_card': r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',
        }
        
        # Common names (basic list - in production, use comprehensive database)
        self.common_names = {
            'john', 'jane', 'smith', 'johnson', 'williams', 'brown', 'jones',
            'garcia', 'miller', 'davis', 'rodriguez', 'martinez', 'hernandez',
            'lopez', 'gonzalez', 'wilson', 'anderson', 'thomas', 'taylor'
        }
    
    def detect_phi(self, text: str) -> Dict[str, List[str]]:
        """Detect potential PHI in text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary mapping PHI types to detected instances
        """
        detected_phi = {}
        
        # Use Presidio if available
        if self.enable_presidio:
            try:
                results = self.analyzer.analyze(text=text, language='en')
                for result in results:
                    phi_type = result.entity_type.lower()
                    if phi_type not in detected_phi:
                        detected_phi[phi_type] = []
                    detected_phi[phi_type].append(text[result.start:result.end])
            except Exception as e:
                logger.warning(f"Presidio analysis failed: {e}")
        
        # Fallback to regex patterns
        for phi_type, pattern in self.phi_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                detected_phi[phi_type] = matches
        
        return detected_phi
    
    def anonymize_text(self, text: str, replacement_strategy: str = "mask") -> str:
        """Anonymize text by removing or masking PHI.
        
        Args:
            text: Input text to anonymize
            replacement_strategy: Strategy for replacement ('mask', 'remove', 'replace')
            
        Returns:
            Anonymized text
        """
        anonymized_text = text
        
        # Use Presidio if available
        if self.enable_presidio:
            try:
                results = self.analyzer.analyze(text=text, language='en')
                anonymized_text = self.anonymizer.anonymize(
                    text=text, 
                    analyzer_results=results
                ).text
            except Exception as e:
                logger.warning(f"Presidio anonymization failed: {e}")
        
        # Fallback to regex-based anonymization
        for phi_type, pattern in self.phi_patterns.items():
            if replacement_strategy == "mask":
                replacement = f"[{phi_type.upper()}]"
            elif replacement_strategy == "remove":
                replacement = ""
            else:  # replace
                replacement = f"[REDACTED_{phi_type.upper()}]"
            
            anonymized_text = re.sub(pattern, replacement, anonymized_text, flags=re.IGNORECASE)
        
        return anonymized_text
    
    def is_safe_for_logging(self, text: str) -> bool:
        """Check if text is safe for logging (no PHI detected).
        
        Args:
            text: Text to check
            
        Returns:
            True if text appears safe for logging
        """
        detected_phi = self.detect_phi(text)
        return len(detected_phi) == 0
    
    def create_safe_example(self, original_text: str) -> str:
        """Create a safe example by anonymizing PHI.
        
        Args:
            original_text: Original text with potential PHI
            
        Returns:
            Safe example text for demonstrations
        """
        return self.anonymize_text(original_text, replacement_strategy="mask")


def validate_input_safety(text: str, privacy_protector: Optional[PrivacyProtector] = None) -> Dict[str, Any]:
    """Validate input text for safety and privacy.
    
    Args:
        text: Input text to validate
        privacy_protector: Privacy protector instance
        
    Returns:
        Validation results dictionary
    """
    if privacy_protector is None:
        privacy_protector = PrivacyProtector()
    
    detected_phi = privacy_protector.detect_phi(text)
    is_safe = len(detected_phi) == 0
    
    return {
        'is_safe': is_safe,
        'detected_phi': detected_phi,
        'phi_count': sum(len(instances) for instances in detected_phi.values()),
        'safe_text': privacy_protector.anonymize_text(text) if not is_safe else text
    }


def create_synthetic_examples() -> List[Dict[str, str]]:
    """Create synthetic stress detection examples for testing.
    
    Returns:
        List of synthetic examples with stress levels
    """
    examples = [
        {
            'text': 'I feel overwhelmed with work deadlines and can\'t seem to catch up.',
            'stress_level': 'high',
            'emotion': 'anxiety',
            'intensity': 8
        },
        {
            'text': 'Having a great day! Everything is going smoothly.',
            'stress_level': 'low',
            'emotion': 'joy',
            'intensity': 2
        },
        {
            'text': 'Feeling frustrated with the traffic and running late for meetings.',
            'stress_level': 'medium',
            'emotion': 'anger',
            'intensity': 6
        },
        {
            'text': 'Worried about the upcoming presentation and feeling nervous.',
            'stress_level': 'high',
            'emotion': 'fear',
            'intensity': 7
        },
        {
            'text': 'Feeling sad about recent events but trying to stay positive.',
            'stress_level': 'medium',
            'emotion': 'sadness',
            'intensity': 5
        },
        {
            'text': 'Excited about the weekend plans and feeling optimistic.',
            'stress_level': 'low',
            'emotion': 'joy',
            'intensity': 1
        },
        {
            'text': 'Stressed about financial problems and uncertain about the future.',
            'stress_level': 'high',
            'emotion': 'anxiety',
            'intensity': 9
        },
        {
            'text': 'Feeling disgusted by the current situation at work.',
            'stress_level': 'medium',
            'emotion': 'disgust',
            'intensity': 6
        }
    ]
    
    return examples
