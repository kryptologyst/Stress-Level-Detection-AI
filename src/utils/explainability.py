"""Explainability and uncertainty quantification for stress detection."""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
import logging
from transformers import AutoTokenizer
import shap
from captum.attr import IntegratedGradients, Saliency, Attention
from captum.attr import visualization as viz

logger = logging.getLogger(__name__)


class StressExplainer:
    """Explainability utilities for stress detection models."""
    
    def __init__(self, model, tokenizer, device: torch.device):
        """Initialize stress explainer.
        
        Args:
            model: Trained stress detection model
            tokenizer: Tokenizer for text processing
            device: Device to use for computations
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()
    
    def get_attention_weights(self, text: str) -> Dict[str, Any]:
        """Extract attention weights from the model.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary containing attention weights and tokens
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=512
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
        
        # Get attention weights (last layer)
        if outputs['attention_weights'] is not None:
            attention = outputs['attention_weights'][-1]  # Last layer
            attention = attention.mean(dim=1)  # Average across heads
            attention = attention.squeeze(0)  # Remove batch dimension
            
            # Get tokens
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
            
            return {
                'attention_weights': attention.cpu().numpy(),
                'tokens': tokens,
                'text': text
            }
        else:
            logger.warning("Model does not return attention weights")
            return None
    
    def plot_attention_heatmap(self, text: str, save_path: Optional[str] = None) -> None:
        """Plot attention heatmap for input text.
        
        Args:
            text: Input text
            save_path: Optional path to save plot
        """
        attention_data = self.get_attention_weights(text)
        if attention_data is None:
            logger.error("Could not extract attention weights")
            return
        
        attention = attention_data['attention_weights']
        tokens = attention_data['tokens']
        
        # Create heatmap
        plt.figure(figsize=(12, 6))
        sns.heatmap(
            attention.reshape(1, -1),
            xticklabels=tokens,
            yticklabels=['Attention'],
            cmap='Blues',
            cbar=True
        )
        plt.title('Attention Weights Heatmap')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_integrated_gradients(self, text: str, target_class: int = 0) -> Dict[str, Any]:
        """Calculate integrated gradients for input text.
        
        Args:
            text: Input text
            target_class: Target class for attribution
            
        Returns:
            Dictionary containing attribution scores and tokens
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=512
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # Define forward function for Captum
        def forward_func(input_ids):
            outputs = self.model(input_ids, attention_mask)
            return outputs['stress_logits']
        
        # Calculate integrated gradients
        ig = IntegratedGradients(forward_func)
        attributions = ig.attribute(input_ids, target=target_class)
        
        # Get tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        
        return {
            'attributions': attributions.cpu().numpy(),
            'tokens': tokens,
            'text': text,
            'target_class': target_class
        }
    
    def plot_integrated_gradients(self, text: str, target_class: int = 0, save_path: Optional[str] = None) -> None:
        """Plot integrated gradients visualization.
        
        Args:
            text: Input text
            target_class: Target class for attribution
            save_path: Optional path to save plot
        """
        ig_data = self.get_integrated_gradients(text, target_class)
        
        attributions = ig_data['attributions'][0]  # Remove batch dimension
        tokens = ig_data['tokens']
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot attribution scores
        x_pos = range(len(tokens))
        bars = ax.bar(x_pos, attributions, color='steelblue', alpha=0.7)
        
        # Color bars based on attribution value
        for i, bar in enumerate(bars):
            if attributions[i] > 0:
                bar.set_color('red')
            else:
                bar.set_color('blue')
        
        ax.set_xlabel('Tokens')
        ax.set_ylabel('Attribution Score')
        ax.set_title('Integrated Gradients Attribution')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_shap_explanations(self, texts: List[str], max_samples: int = 100) -> Dict[str, Any]:
        """Calculate SHAP explanations for multiple texts.
        
        Args:
            texts: List of input texts
            max_samples: Maximum number of samples for SHAP
            
        Returns:
            Dictionary containing SHAP values and explanations
        """
        # Limit samples for computational efficiency
        if len(texts) > max_samples:
            texts = texts[:max_samples]
        
        # Create SHAP explainer
        def model_predict(texts):
            predictions = []
            for text in texts:
                inputs = self.tokenizer(
                    text,
                    return_tensors='pt',
                    truncation=True,
                    padding=True,
                    max_length=512
                )
                
                input_ids = inputs['input_ids'].to(self.device)
                attention_mask = inputs['attention_mask'].to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(input_ids, attention_mask)
                    probs = F.softmax(outputs['stress_logits'], dim=-1)
                    predictions.append(probs.cpu().numpy())
            
            return np.vstack(predictions)
        
        # Use SHAP explainer
        explainer = shap.Explainer(model_predict, texts)
        shap_values = explainer(texts)
        
        return {
            'shap_values': shap_values,
            'texts': texts,
            'feature_names': [f"token_{i}" for i in range(len(texts[0].split()))]
        }
    
    def plot_shap_summary(self, texts: List[str], save_path: Optional[str] = None) -> None:
        """Plot SHAP summary plot.
        
        Args:
            texts: List of input texts
            save_path: Optional path to save plot
        """
        shap_data = self.get_shap_explanations(texts)
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_data['shap_values'],
            texts,
            show=False
        )
        plt.title('SHAP Summary Plot')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


class UncertaintyQuantifier:
    """Uncertainty quantification for stress detection predictions."""
    
    def __init__(self, model, tokenizer, device: torch.device, num_samples: int = 10):
        """Initialize uncertainty quantifier.
        
        Args:
            model: Trained stress detection model
            tokenizer: Tokenizer for text processing
            device: Device to use for computations
            num_samples: Number of Monte Carlo samples
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.num_samples = num_samples
        
        # Enable dropout for uncertainty estimation
        self.model.train()
    
    def monte_carlo_dropout(self, text: str) -> Dict[str, Any]:
        """Perform Monte Carlo dropout for uncertainty estimation.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary containing uncertainty estimates
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=512
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        predictions = []
        
        # Collect multiple predictions with dropout
        with torch.no_grad():
            for _ in range(self.num_samples):
                outputs = self.model(input_ids, attention_mask)
                probs = F.softmax(outputs['stress_logits'], dim=-1)
                predictions.append(probs.cpu().numpy())
        
        predictions = np.array(predictions)
        
        # Calculate uncertainty metrics
        mean_pred = np.mean(predictions, axis=0)
        var_pred = np.var(predictions, axis=0)
        
        # Epistemic uncertainty (model uncertainty)
        epistemic_uncertainty = np.mean(var_pred)
        
        # Aleatoric uncertainty (data uncertainty)
        aleatoric_uncertainty = np.mean(mean_pred * (1 - mean_pred))
        
        # Total uncertainty
        total_uncertainty = epistemic_uncertainty + aleatoric_uncertainty
        
        # Confidence interval
        confidence_interval = np.percentile(predictions, [2.5, 97.5], axis=0)
        
        return {
            'mean_prediction': mean_pred[0],
            'variance': var_pred[0],
            'epistemic_uncertainty': epistemic_uncertainty,
            'aleatoric_uncertainty': aleatoric_uncertainty,
            'total_uncertainty': total_uncertainty,
            'confidence_interval': confidence_interval,
            'all_predictions': predictions
        }
    
    def temperature_scaling(self, text: str, temperature: float = 1.0) -> Dict[str, Any]:
        """Apply temperature scaling for better calibration.
        
        Args:
            text: Input text
            temperature: Temperature parameter for scaling
            
        Returns:
            Dictionary containing calibrated predictions
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=512
        )
        
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            logits = outputs['stress_logits']
            
            # Apply temperature scaling
            scaled_logits = logits / temperature
            calibrated_probs = F.softmax(scaled_logits, dim=-1)
            
            # Calculate entropy (uncertainty measure)
            entropy = -torch.sum(calibrated_probs * torch.log(calibrated_probs + 1e-8), dim=-1)
        
        return {
            'calibrated_probabilities': calibrated_probs.cpu().numpy()[0],
            'entropy': entropy.cpu().numpy()[0],
            'temperature': temperature
        }
    
    def ensemble_uncertainty(self, texts: List[str], models: List[torch.nn.Module]) -> Dict[str, Any]:
        """Calculate ensemble uncertainty across multiple models.
        
        Args:
            texts: List of input texts
            models: List of trained models
            
        Returns:
            Dictionary containing ensemble uncertainty estimates
        """
        all_predictions = []
        
        for model in models:
            model.eval()
            model_predictions = []
            
            for text in texts:
                inputs = self.tokenizer(
                    text,
                    return_tensors='pt',
                    truncation=True,
                    padding=True,
                    max_length=512
                )
                
                input_ids = inputs['input_ids'].to(self.device)
                attention_mask = inputs['attention_mask'].to(self.device)
                
                with torch.no_grad():
                    outputs = model(input_ids, attention_mask)
                    probs = F.softmax(outputs['stress_logits'], dim=-1)
                    model_predictions.append(probs.cpu().numpy())
            
            all_predictions.append(np.array(model_predictions))
        
        all_predictions = np.array(all_predictions)
        
        # Calculate ensemble statistics
        mean_predictions = np.mean(all_predictions, axis=0)
        var_predictions = np.var(all_predictions, axis=0)
        
        # Ensemble uncertainty
        ensemble_uncertainty = np.mean(var_predictions, axis=1)
        
        return {
            'mean_predictions': mean_predictions,
            'variance_predictions': var_predictions,
            'ensemble_uncertainty': ensemble_uncertainty,
            'all_predictions': all_predictions
        }
    
    def plot_uncertainty_distribution(self, uncertainty_scores: List[float], save_path: Optional[str] = None) -> None:
        """Plot uncertainty score distribution.
        
        Args:
            uncertainty_scores: List of uncertainty scores
            save_path: Optional path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        plt.hist(uncertainty_scores, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
        plt.xlabel('Uncertainty Score')
        plt.ylabel('Frequency')
        plt.title('Distribution of Uncertainty Scores')
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        mean_uncertainty = np.mean(uncertainty_scores)
        std_uncertainty = np.std(uncertainty_scores)
        
        plt.axvline(mean_uncertainty, color='red', linestyle='--', label=f'Mean: {mean_uncertainty:.3f}')
        plt.axvline(mean_uncertainty + std_uncertainty, color='orange', linestyle='--', alpha=0.7, label=f'+1 Std: {mean_uncertainty + std_uncertainty:.3f}')
        plt.axvline(mean_uncertainty - std_uncertainty, color='orange', linestyle='--', alpha=0.7, label=f'-1 Std: {mean_uncertainty - std_uncertainty:.3f}')
        
        plt.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
