"""Data pipeline and dataset handling for stress detection."""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import random

logger = logging.getLogger(__name__)


class StressDataset(Dataset):
    """Dataset class for stress detection data."""
    
    def __init__(
        self,
        texts: List[str],
        stress_labels: List[str],
        emotion_labels: List[str],
        intensity_scores: List[float],
        tokenizer,
        max_length: int = 512,
        include_metadata: bool = False,
        metadata: Optional[List[Dict[str, Any]]] = None
    ):
        """Initialize stress dataset.
        
        Args:
            texts: List of input texts
            stress_labels: List of stress level labels
            emotion_labels: List of emotion labels
            intensity_scores: List of intensity scores (0-10)
            tokenizer: Tokenizer for text processing
            max_length: Maximum sequence length
            include_metadata: Whether to include metadata
            metadata: Optional metadata for each sample
        """
        self.texts = texts
        self.stress_labels = stress_labels
        self.emotion_labels = emotion_labels
        self.intensity_scores = intensity_scores
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_metadata = include_metadata
        self.metadata = metadata or []
        
        # Encode labels
        self.stress_encoder = LabelEncoder()
        self.emotion_encoder = LabelEncoder()
        
        self.stress_encoded = self.stress_encoder.fit_transform(stress_labels)
        self.emotion_encoded = self.emotion_encoder.fit_transform(emotion_labels)
        
        # Normalize intensity scores to 0-1
        self.intensity_normalized = np.array(intensity_scores) / 10.0
        
        logger.info(f"Created dataset with {len(texts)} samples")
        logger.info(f"Stress classes: {self.stress_encoder.classes_}")
        logger.info(f"Emotion classes: {self.emotion_encoder.classes_}")
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get dataset item by index.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing sample data
        """
        text = self.texts[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        sample = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'stress_label': torch.tensor(self.stress_encoded[idx], dtype=torch.long),
            'emotion_label': torch.tensor(self.emotion_encoded[idx], dtype=torch.long),
            'intensity_score': torch.tensor(self.intensity_normalized[idx], dtype=torch.float),
            'text': text
        }
        
        if self.include_metadata and idx < len(self.metadata):
            sample['metadata'] = self.metadata[idx]
        
        return sample


class StressDataProcessor:
    """Data processor for stress detection datasets."""
    
    def __init__(self, tokenizer, max_length: int = 512):
        """Initialize data processor.
        
        Args:
            tokenizer: Tokenizer for text processing
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def create_synthetic_dataset(self, num_samples: int = 1000) -> Tuple[List[str], List[str], List[str], List[float]]:
        """Create synthetic stress detection dataset.
        
        Args:
            num_samples: Number of samples to generate
            
        Returns:
            Tuple of (texts, stress_labels, emotion_labels, intensity_scores)
        """
        # Stress-indicating phrases and emotions
        stress_phrases = {
            'high': [
                "I'm completely overwhelmed and can't handle this anymore",
                "This is too much pressure and I'm breaking down",
                "I feel like I'm drowning in responsibilities",
                "I can't sleep because I'm so worried about everything",
                "I'm having panic attacks and feel like I'm losing control",
                "The stress is unbearable and I don't know what to do",
                "I feel trapped and there's no way out of this situation",
                "Everything is falling apart and I can't fix it"
            ],
            'medium': [
                "I'm feeling stressed about work deadlines",
                "This situation is making me anxious and worried",
                "I'm frustrated with how things are going",
                "I feel tense and on edge lately",
                "The pressure is getting to me",
                "I'm worried about the upcoming presentation",
                "This is more challenging than I expected",
                "I feel uneasy about the current situation"
            ],
            'low': [
                "I'm feeling pretty good today",
                "Everything seems manageable right now",
                "I'm in a good mood and feeling positive",
                "Things are going smoothly for me",
                "I feel calm and relaxed",
                "I'm optimistic about the future",
                "I'm handling things well",
                "I feel confident and in control"
            ]
        }
        
        emotion_mapping = {
            'high': ['anxiety', 'fear', 'anger', 'sadness'],
            'medium': ['anxiety', 'anger', 'sadness', 'disgust'],
            'low': ['joy', 'surprise']
        }
        
        intensity_mapping = {
            'high': (7, 10),
            'medium': (4, 6),
            'low': (1, 3)
        }
        
        texts = []
        stress_labels = []
        emotion_labels = []
        intensity_scores = []
        
        for _ in range(num_samples):
            # Choose stress level
            stress_level = random.choice(['high', 'medium', 'low'])
            
            # Choose text and emotion
            text = random.choice(stress_phrases[stress_level])
            emotion = random.choice(emotion_mapping[stress_level])
            
            # Generate intensity score
            intensity_range = intensity_mapping[stress_level]
            intensity = random.uniform(intensity_range[0], intensity_range[1])
            
            texts.append(text)
            stress_labels.append(stress_level)
            emotion_labels.append(emotion)
            intensity_scores.append(intensity)
        
        logger.info(f"Created synthetic dataset with {num_samples} samples")
        return texts, stress_labels, emotion_labels, intensity_scores
    
    def load_from_csv(self, csv_path: str) -> Tuple[List[str], List[str], List[str], List[float]]:
        """Load dataset from CSV file.
        
        Args:
            csv_path: Path to CSV file
            
        Returns:
            Tuple of (texts, stress_labels, emotion_labels, intensity_scores)
        """
        df = pd.read_csv(csv_path)
        
        required_columns = ['text', 'stress_level', 'emotion', 'intensity']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        texts = df['text'].tolist()
        stress_labels = df['stress_level'].tolist()
        emotion_labels = df['emotion'].tolist()
        intensity_scores = df['intensity'].tolist()
        
        logger.info(f"Loaded dataset from {csv_path} with {len(texts)} samples")
        return texts, stress_labels, emotion_labels, intensity_scores
    
    def create_data_splits(
        self,
        texts: List[str],
        stress_labels: List[str],
        emotion_labels: List[str],
        intensity_scores: List[float],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_state: int = 42
    ) -> Dict[str, Tuple[List[str], List[str], List[str], List[float]]]:
        """Create train/validation/test splits.
        
        Args:
            texts: List of texts
            stress_labels: List of stress labels
            emotion_labels: List of emotion labels
            intensity_scores: List of intensity scores
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            random_state: Random seed
            
        Returns:
            Dictionary with data splits
        """
        # First split: train vs (val + test)
        train_texts, temp_texts, train_stress, temp_stress, train_emotion, temp_emotion, train_intensity, temp_intensity = train_test_split(
            texts, stress_labels, emotion_labels, intensity_scores,
            test_size=(val_ratio + test_ratio),
            random_state=random_state,
            stratify=stress_labels
        )
        
        # Second split: val vs test
        val_texts, test_texts, val_stress, test_stress, val_emotion, test_emotion, val_intensity, test_intensity = train_test_split(
            temp_texts, temp_stress, temp_emotion, temp_intensity,
            test_size=(test_ratio / (val_ratio + test_ratio)),
            random_state=random_state,
            stratify=temp_stress
        )
        
        splits = {
            'train': (train_texts, train_stress, train_emotion, train_intensity),
            'val': (val_texts, val_stress, val_emotion, val_intensity),
            'test': (test_texts, test_stress, test_emotion, test_intensity)
        }
        
        logger.info(f"Created data splits - Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")
        return splits


def create_data_loaders(
    splits: Dict[str, Tuple[List[str], List[str], List[str], List[float]]],
    tokenizer,
    batch_size: int = 16,
    max_length: int = 512,
    num_workers: int = 4
) -> Dict[str, DataLoader]:
    """Create data loaders for all splits.
    
    Args:
        splits: Data splits dictionary
        tokenizer: Tokenizer for text processing
        batch_size: Batch size for data loaders
        max_length: Maximum sequence length
        num_workers: Number of worker processes
        
    Returns:
        Dictionary of data loaders
    """
    data_loaders = {}
    
    for split_name, (texts, stress_labels, emotion_labels, intensity_scores) in splits.items():
        dataset = StressDataset(
            texts=texts,
            stress_labels=stress_labels,
            emotion_labels=emotion_labels,
            intensity_scores=intensity_scores,
            tokenizer=tokenizer,
            max_length=max_length
        )
        
        data_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split_name == 'train'),
            num_workers=num_workers,
            pin_memory=True
        )
        
        data_loaders[split_name] = data_loader
    
    logger.info(f"Created data loaders with batch size {batch_size}")
    return data_loaders
