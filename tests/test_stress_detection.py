"""Tests for stress detection system."""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models.stress_detector import (
    BaseStressDetector, 
    EmotionBERTStressDetector, 
    ClinicalBERTStressDetector,
    StressDetectorFactory,
    EnsembleStressDetector
)
from src.data.dataset import StressDataset, StressDataProcessor
from src.utils.core import set_seed, get_device, EarlyStopping
from src.utils.privacy import PrivacyProtector, validate_input_safety, create_synthetic_examples
from src.train.trainer import MultiTaskLoss, StressMetrics


class TestStressDetector:
    """Test stress detection models."""
    
    def setup_method(self):
        """Set up test fixtures."""
        set_seed(42)
        self.device = torch.device('cpu')
    
    def test_base_stress_detector_initialization(self):
        """Test base stress detector initialization."""
        model = BaseStressDetector(
            model_name="distilbert-base-uncased",
            num_classes=3,
            dropout_rate=0.1
        )
        
        assert model.num_classes == 3
        assert model.dropout_rate == 0.1
        assert hasattr(model, 'tokenizer')
        assert hasattr(model, 'backbone')
        assert hasattr(model, 'classifier')
    
    def test_emotion_bert_stress_detector(self):
        """Test emotion BERT stress detector."""
        model = EmotionBERTStressDetector()
        
        assert model.model_name == "bhadresh-savani/distilbert-base-uncased-emotion"
        assert model.num_classes == 3
        assert len(model.stress_labels) == 3
        assert len(model.emotion_labels) == 6
    
    def test_clinical_bert_stress_detector(self):
        """Test clinical BERT stress detector."""
        model = ClinicalBERTStressDetector()
        
        assert model.model_name == "emilyalsentzer/Bio_ClinicalBERT"
        assert model.num_classes == 3
    
    def test_stress_detector_factory(self):
        """Test stress detector factory."""
        # Test emotion BERT creation
        model = StressDetectorFactory.create_model("emotion_bert")
        assert isinstance(model, EmotionBERTStressDetector)
        
        # Test clinical BERT creation
        model = StressDetectorFactory.create_model("clinical_bert")
        assert isinstance(model, ClinicalBERTStressDetector)
        
        # Test invalid model type
        with pytest.raises(ValueError):
            StressDetectorFactory.create_model("invalid_model")
    
    def test_ensemble_stress_detector(self):
        """Test ensemble stress detector."""
        models = [
            EmotionBERTStressDetector(),
            ClinicalBERTStressDetector()
        ]
        
        ensemble = EnsembleStressDetector(models)
        assert len(ensemble.models) == 2
        assert len(ensemble.weights) == 2
    
    @patch('src.models.stress_detector.AutoTokenizer')
    @patch('src.models.stress_detector.AutoModel')
    def test_model_prediction(self, mock_model, mock_tokenizer):
        """Test model prediction functionality."""
        # Mock tokenizer
        mock_tokenizer.from_pretrained.return_value = Mock()
        mock_tokenizer.return_value = {
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.tensor([[1, 1, 1]])
        }
        
        # Mock model
        mock_model.from_pretrained.return_value = Mock()
        mock_model.return_value = Mock()
        
        # Create model
        model = BaseStressDetector("test-model", num_classes=3)
        
        # Test prediction
        text = "I feel stressed"
        prediction = model.predict(text)
        
        assert hasattr(prediction, 'stress_level')
        assert hasattr(prediction, 'confidence')
        assert hasattr(prediction, 'emotion')
        assert hasattr(prediction, 'intensity_score')


class TestDataPipeline:
    """Test data pipeline functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        set_seed(42)
    
    def test_stress_dataset(self):
        """Test stress dataset creation."""
        # Mock tokenizer
        mock_tokenizer = Mock()
        mock_tokenizer.return_value = {
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.tensor([[1, 1, 1]])
        }
        
        # Create dataset
        texts = ["I feel stressed", "I feel happy"]
        stress_labels = ["high", "low"]
        emotion_labels = ["anxiety", "joy"]
        intensity_scores = [8.0, 2.0]
        
        dataset = StressDataset(
            texts=texts,
            stress_labels=stress_labels,
            emotion_labels=emotion_labels,
            intensity_scores=intensity_scores,
            tokenizer=mock_tokenizer,
            max_length=512
        )
        
        assert len(dataset) == 2
        assert len(dataset.stress_labels) == 2
        assert len(dataset.emotion_labels) == 2
    
    def test_stress_data_processor(self):
        """Test stress data processor."""
        # Mock tokenizer
        mock_tokenizer = Mock()
        
        processor = StressDataProcessor(mock_tokenizer, max_length=512)
        
        # Test synthetic dataset creation
        texts, stress_labels, emotion_labels, intensity_scores = processor.create_synthetic_dataset(10)
        
        assert len(texts) == 10
        assert len(stress_labels) == 10
        assert len(emotion_labels) == 10
        assert len(intensity_scores) == 10
        
        # Test data splits
        splits = processor.create_data_splits(
            texts, stress_labels, emotion_labels, intensity_scores,
            train_ratio=0.8, val_ratio=0.1, test_ratio=0.1
        )
        
        assert 'train' in splits
        assert 'val' in splits
        assert 'test' in splits


class TestPrivacyProtection:
    """Test privacy protection functionality."""
    
    def test_privacy_protector_initialization(self):
        """Test privacy protector initialization."""
        protector = PrivacyProtector(enable_presidio=False)
        
        assert protector.enable_presidio == False
        assert hasattr(protector, 'phi_patterns')
        assert hasattr(protector, 'common_names')
    
    def test_phi_detection(self):
        """Test PHI detection."""
        protector = PrivacyProtector(enable_presidio=False)
        
        # Test with PHI
        text_with_phi = "My name is John Smith and my SSN is 123-45-6789"
        detected_phi = protector.detect_phi(text_with_phi)
        
        assert 'ssn' in detected_phi
        assert len(detected_phi['ssn']) > 0
    
    def test_text_anonymization(self):
        """Test text anonymization."""
        protector = PrivacyProtector(enable_presidio=False)
        
        # Test anonymization
        text_with_phi = "My SSN is 123-45-6789 and email is john@example.com"
        anonymized = protector.anonymize_text(text_with_phi)
        
        assert "[SSN]" in anonymized or "[REDACTED_SSN]" in anonymized
        assert "[EMAIL]" in anonymized or "[REDACTED_EMAIL]" in anonymized
    
    def test_input_safety_validation(self):
        """Test input safety validation."""
        protector = PrivacyProtector(enable_presidio=False)
        
        # Test safe text
        safe_text = "I feel stressed about work"
        result = validate_input_safety(safe_text, protector)
        
        assert result['is_safe'] == True
        assert result['phi_count'] == 0
        
        # Test unsafe text
        unsafe_text = "My name is John and SSN is 123-45-6789"
        result = validate_input_safety(unsafe_text, protector)
        
        assert result['is_safe'] == False
        assert result['phi_count'] > 0
    
    def test_synthetic_examples(self):
        """Test synthetic examples creation."""
        examples = create_synthetic_examples()
        
        assert len(examples) > 0
        assert all('text' in ex for ex in examples)
        assert all('stress_level' in ex for ex in examples)
        assert all('emotion' in ex for ex in examples)
        assert all('intensity' in ex for ex in examples)


class TestUtilities:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        
        # Test numpy seed
        np.random.seed(42)
        val1 = np.random.random()
        
        set_seed(42)
        val2 = np.random.random()
        
        assert val1 == val2
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        
        assert isinstance(device, torch.device)
        assert device.type in ['cpu', 'cuda', 'mps']
    
    def test_early_stopping(self):
        """Test early stopping functionality."""
        early_stopping = EarlyStopping(patience=3, min_delta=0.01)
        
        # Mock model
        mock_model = Mock()
        
        # Test improvement
        assert not early_stopping(0.8, mock_model)  # First call
        assert not early_stopping(0.7, mock_model)  # Improvement
        assert not early_stopping(0.6, mock_model)  # Improvement
        
        # Test no improvement
        assert not early_stopping(0.61, mock_model)  # No improvement
        assert not early_stopping(0.62, mock_model)  # No improvement
        assert not early_stopping(0.63, mock_model)  # No improvement
        assert early_stopping(0.64, mock_model)  # Should stop


class TestMetrics:
    """Test evaluation metrics."""
    
    def test_stress_metrics_initialization(self):
        """Test stress metrics initialization."""
        metrics = StressMetrics()
        
        assert len(metrics.stress_labels) == 3
        assert len(metrics.emotion_labels) == 6
    
    def test_classification_metrics(self):
        """Test classification metrics calculation."""
        metrics = StressMetrics()
        
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 1, 1])
        y_prob = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1]])
        
        result = metrics.calculate_classification_metrics(y_true, y_pred, y_prob)
        
        assert 'accuracy' in result
        assert 'precision' in result
        assert 'recall' in result
        assert 'f1_score' in result
        assert 'confusion_matrix' in result
    
    def test_regression_metrics(self):
        """Test regression metrics calculation."""
        metrics = StressMetrics()
        
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 1.9, 3.1, 3.9, 5.1])
        
        result = metrics.calculate_regression_metrics(y_true, y_pred)
        
        assert 'mae' in result
        assert 'mse' in result
        assert 'rmse' in result
        assert 'r2' in result
        assert 'mape' in result


class TestLossFunctions:
    """Test loss functions."""
    
    def test_multi_task_loss(self):
        """Test multi-task loss function."""
        loss_fn = MultiTaskLoss(
            stress_weight=1.0,
            emotion_weight=0.5,
            intensity_weight=0.3
        )
        
        # Create dummy data
        batch_size = 4
        num_stress_classes = 3
        num_emotion_classes = 6
        
        stress_logits = torch.randn(batch_size, num_stress_classes)
        emotion_logits = torch.randn(batch_size, num_emotion_classes)
        intensity_pred = torch.randn(batch_size, 1)
        
        stress_targets = torch.randint(0, num_stress_classes, (batch_size,))
        emotion_targets = torch.randint(0, num_emotion_classes, (batch_size,))
        intensity_targets = torch.randn(batch_size)
        
        # Calculate loss
        losses = loss_fn(
            stress_logits, emotion_logits, intensity_pred,
            stress_targets, emotion_targets, intensity_targets
        )
        
        assert 'total_loss' in losses
        assert 'stress_loss' in losses
        assert 'emotion_loss' in losses
        assert 'intensity_loss' in losses
        
        # Check that total loss is positive
        assert losses['total_loss'].item() > 0


if __name__ == "__main__":
    pytest.main([__file__])
