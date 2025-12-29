"""Evaluation metrics and training utilities for stress detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

logger = logging.getLogger(__name__)


class StressMetrics:
    """Comprehensive metrics for stress detection evaluation."""
    
    def __init__(self, stress_labels: List[str] = None, emotion_labels: List[str] = None):
        """Initialize metrics calculator.
        
        Args:
            stress_labels: List of stress level labels
            emotion_labels: List of emotion labels
        """
        self.stress_labels = stress_labels or ['low', 'medium', 'high']
        self.emotion_labels = emotion_labels or ['joy', 'sadness', 'anger', 'fear', 'disgust', 'surprise']
    
    def calculate_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        labels: List[str] = None
    ) -> Dict[str, Any]:
        """Calculate comprehensive classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities
            labels: Label names
            
        Returns:
            Dictionary of calculated metrics
        """
        labels = labels or self.stress_labels
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Precision, recall, F1-score
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=range(len(labels))
        )
        
        metrics['precision'] = dict(zip(labels, precision))
        metrics['recall'] = dict(zip(labels, recall))
        metrics['f1_score'] = dict(zip(labels, f1))
        metrics['support'] = dict(zip(labels, support))
        
        # Macro averages
        metrics['macro_precision'] = np.mean(precision)
        metrics['macro_recall'] = np.mean(recall)
        metrics['macro_f1'] = np.mean(f1)
        
        # Weighted averages
        metrics['weighted_precision'] = np.average(precision, weights=support)
        metrics['weighted_recall'] = np.average(recall, weights=support)
        metrics['weighted_f1'] = np.average(f1, weights=support)
        
        # AUC metrics (if probabilities provided)
        if y_prob is not None:
            try:
                if len(labels) == 2:  # Binary classification
                    metrics['auc_roc'] = roc_auc_score(y_true, y_prob[:, 1])
                    metrics['auc_pr'] = average_precision_score(y_true, y_prob[:, 1])
                else:  # Multiclass
                    metrics['auc_roc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
                    metrics['auc_pr'] = average_precision_score(y_true, y_prob, average='macro')
            except Exception as e:
                logger.warning(f"Could not calculate AUC metrics: {e}")
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
        
        return metrics
    
    def calculate_regression_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate regression metrics for intensity prediction.
        
        Args:
            y_true: True intensity scores
            y_pred: Predicted intensity scores
            
        Returns:
            Dictionary of regression metrics
        """
        metrics = {}
        
        # Mean Absolute Error
        metrics['mae'] = np.mean(np.abs(y_true - y_pred))
        
        # Mean Squared Error
        metrics['mse'] = np.mean((y_true - y_pred) ** 2)
        
        # Root Mean Squared Error
        metrics['rmse'] = np.sqrt(metrics['mse'])
        
        # R-squared
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        metrics['r2'] = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Mean Absolute Percentage Error
        metrics['mape'] = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        return metrics
    
    def calculate_calibration_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10
    ) -> Dict[str, Any]:
        """Calculate calibration metrics.
        
        Args:
            y_true: True binary labels
            y_prob: Predicted probabilities
            n_bins: Number of bins for calibration
            
        Returns:
            Dictionary of calibration metrics
        """
        # Brier Score
        brier_score = np.mean((y_prob - y_true) ** 2)
        
        # Expected Calibration Error (ECE)
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return {
            'brier_score': brier_score,
            'ece': ece
        }
    
    def plot_confusion_matrix(
        self,
        confusion_matrix: np.ndarray,
        labels: List[str],
        save_path: Optional[str] = None
    ) -> None:
        """Plot confusion matrix.
        
        Args:
            confusion_matrix: Confusion matrix array
            labels: Label names
            save_path: Optional path to save plot
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_calibration_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
        save_path: Optional[str] = None
    ) -> None:
        """Plot calibration curve.
        
        Args:
            y_true: True binary labels
            y_prob: Predicted probabilities
            n_bins: Number of bins
            save_path: Optional path to save plot
        """
        from sklearn.calibration import calibration_curve
        
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_prob, n_bins=n_bins
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        plt.xlabel('Mean Predicted Probability')
        plt.ylabel('Fraction of Positives')
        plt.title('Calibration Curve')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


class MultiTaskLoss(nn.Module):
    """Multi-task loss function for stress detection."""
    
    def __init__(
        self,
        stress_weight: float = 1.0,
        emotion_weight: float = 0.5,
        intensity_weight: float = 0.3,
        class_weights: Optional[Dict[str, torch.Tensor]] = None
    ):
        """Initialize multi-task loss.
        
        Args:
            stress_weight: Weight for stress classification loss
            emotion_weight: Weight for emotion classification loss
            intensity_weight: Weight for intensity regression loss
            class_weights: Optional class weights for imbalanced data
        """
        super().__init__()
        self.stress_weight = stress_weight
        self.emotion_weight = emotion_weight
        self.intensity_weight = intensity_weight
        self.class_weights = class_weights or {}
        
        self.stress_criterion = nn.CrossEntropyLoss(
            weight=self.class_weights.get('stress')
        )
        self.emotion_criterion = nn.CrossEntropyLoss(
            weight=self.class_weights.get('emotion')
        )
        self.intensity_criterion = nn.MSELoss()
    
    def forward(
        self,
        stress_logits: torch.Tensor,
        emotion_logits: torch.Tensor,
        intensity_pred: torch.Tensor,
        stress_targets: torch.Tensor,
        emotion_targets: torch.Tensor,
        intensity_targets: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Calculate multi-task loss.
        
        Args:
            stress_logits: Stress classification logits
            emotion_logits: Emotion classification logits
            intensity_pred: Intensity predictions
            stress_targets: Stress targets
            emotion_targets: Emotion targets
            intensity_targets: Intensity targets
            
        Returns:
            Dictionary of individual and total losses
        """
        stress_loss = self.stress_criterion(stress_logits, stress_targets)
        emotion_loss = self.emotion_criterion(emotion_logits, emotion_targets)
        intensity_loss = self.intensity_criterion(intensity_pred.squeeze(), intensity_targets)
        
        total_loss = (
            self.stress_weight * stress_loss +
            self.emotion_weight * emotion_loss +
            self.intensity_weight * intensity_loss
        )
        
        return {
            'total_loss': total_loss,
            'stress_loss': stress_loss,
            'emotion_loss': emotion_loss,
            'intensity_loss': intensity_loss
        }


class Trainer:
    """Training utility for stress detection models."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device: torch.device,
        save_dir: str = "models"
    ):
        """Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            device: Device to use
            save_dir: Directory to save models
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.model.to(device)
        self.history = defaultdict(list)
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0
        stress_correct = 0
        emotion_correct = 0
        total_samples = 0
        
        for batch in self.train_loader:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            stress_targets = batch['stress_label'].to(self.device)
            emotion_targets = batch['emotion_label'].to(self.device)
            intensity_targets = batch['intensity_score'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(input_ids, attention_mask)
            
            # Calculate loss
            losses = self.criterion(
                outputs['stress_logits'],
                outputs['emotion_logits'],
                outputs['intensity'],
                stress_targets,
                emotion_targets,
                intensity_targets
            )
            
            # Backward pass
            losses['total_loss'].backward()
            self.optimizer.step()
            
            # Update metrics
            total_loss += losses['total_loss'].item()
            
            # Calculate accuracy
            stress_pred = torch.argmax(outputs['stress_logits'], dim=-1)
            emotion_pred = torch.argmax(outputs['emotion_logits'], dim=-1)
            
            stress_correct += (stress_pred == stress_targets).sum().item()
            emotion_correct += (emotion_pred == emotion_targets).sum().item()
            total_samples += stress_targets.size(0)
        
        return {
            'loss': total_loss / len(self.train_loader),
            'stress_accuracy': stress_correct / total_samples,
            'emotion_accuracy': emotion_correct / total_samples
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate the model.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        total_loss = 0
        stress_correct = 0
        emotion_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                stress_targets = batch['stress_label'].to(self.device)
                emotion_targets = batch['emotion_label'].to(self.device)
                intensity_targets = batch['intensity_score'].to(self.device)
                
                # Forward pass
                outputs = self.model(input_ids, attention_mask)
                
                # Calculate loss
                losses = self.criterion(
                    outputs['stress_logits'],
                    outputs['emotion_logits'],
                    outputs['intensity'],
                    stress_targets,
                    emotion_targets,
                    intensity_targets
                )
                
                # Update metrics
                total_loss += losses['total_loss'].item()
                
                # Calculate accuracy
                stress_pred = torch.argmax(outputs['stress_logits'], dim=-1)
                emotion_pred = torch.argmax(outputs['emotion_logits'], dim=-1)
                
                stress_correct += (stress_pred == stress_targets).sum().item()
                emotion_correct += (emotion_pred == emotion_targets).sum().item()
                total_samples += stress_targets.size(0)
        
        return {
            'val_loss': total_loss / len(self.val_loader),
            'val_stress_accuracy': stress_correct / total_samples,
            'val_emotion_accuracy': emotion_correct / total_samples
        }
    
    def train(self, num_epochs: int, save_best: bool = True) -> None:
        """Train the model.
        
        Args:
            num_epochs: Number of epochs to train
            save_best: Whether to save the best model
        """
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update history
            for key, value in train_metrics.items():
                self.history[key].append(value)
            for key, value in val_metrics.items():
                self.history[key].append(value)
            
            # Print progress
            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_metrics['loss']:.4f}, "
                f"Val Loss: {val_metrics['val_loss']:.4f}, "
                f"Val Stress Acc: {val_metrics['val_stress_accuracy']:.4f}"
            )
            
            # Save best model
            if save_best and val_metrics['val_loss'] < best_val_loss:
                best_val_loss = val_metrics['val_loss']
                torch.save(self.model.state_dict(), self.save_dir / 'best_model.pt')
                logger.info(f"Saved best model with val_loss: {best_val_loss:.4f}")
        
        # Save final model
        torch.save(self.model.state_dict(), self.save_dir / 'final_model.pt')
        logger.info("Training completed")
