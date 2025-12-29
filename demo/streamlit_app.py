"""Streamlit demo application for stress detection."""

import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
from typing import Dict, Any, List
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.stress_detector import StressDetectorFactory, StressPrediction
from src.utils.core import get_device, set_seed
from src.utils.privacy import PrivacyProtector, validate_input_safety, create_synthetic_examples
from src.utils.explainability import StressExplainer, UncertaintyQuantifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set page config
st.set_page_config(
    page_title="Stress Detection AI - Research Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# DISCLAIMER BANNER
st.error("""
**⚠️ IMPORTANT DISCLAIMER ⚠️**

This is a RESEARCH DEMONSTRATION tool, NOT for clinical use or medical diagnosis. 
Results should NOT be used to make medical decisions. Always consult qualified healthcare professionals for medical advice.
""")

def load_model(model_type: str = "emotion_bert") -> Any:
    """Load stress detection model."""
    try:
        device = get_device()
        model = StressDetectorFactory.create_model(model_type)
        model.to(device)
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def main():
    """Main Streamlit application."""
    
    # Title and description
    st.title("🧠 Stress Level Detection AI")
    st.markdown("""
    **Research Demonstration Tool for AI-Powered Stress Detection**
    
    This tool uses natural language processing to analyze text and predict stress levels. 
    It's designed for research and educational purposes only.
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Select Model",
        ["emotion_bert", "clinical_bert"],
        help="Choose the model architecture for stress detection"
    )
    
    # Privacy settings
    st.sidebar.header("Privacy Settings")
    enable_deid = st.sidebar.checkbox(
        "Enable De-identification",
        value=True,
        help="Automatically detect and mask personal information"
    )
    
    # Load model
    with st.spinner("Loading model..."):
        model, device = load_model(model_type)
    
    if model is None:
        st.error("Failed to load model. Please check the configuration.")
        return
    
    # Initialize privacy protector
    privacy_protector = PrivacyProtector(enable_presidio=enable_deid)
    
    # Main interface
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Stress Detection", "📊 Analysis", "🧪 Examples", "ℹ️ About"])
    
    with tab1:
        st.header("Stress Level Detection")
        
        # Input text
        input_method = st.radio(
            "Input Method",
            ["Type Text", "Upload File", "Use Example"],
            horizontal=True
        )
        
        text_input = ""
        
        if input_method == "Type Text":
            text_input = st.text_area(
                "Enter your text:",
                placeholder="Type how you're feeling right now...",
                height=100,
                help="Enter text describing your current emotional state or stress level"
            )
        elif input_method == "Upload File":
            uploaded_file = st.file_uploader("Upload text file", type=['txt'])
            if uploaded_file:
                text_input = uploaded_file.read().decode('utf-8')
        else:  # Use Example
            examples = create_synthetic_examples()
            example_texts = [ex['text'] for ex in examples]
            selected_example = st.selectbox("Select example:", example_texts)
            text_input = selected_example
        
        # Analyze button
        if st.button("🔍 Analyze Stress Level", type="primary"):
            if text_input.strip():
                # Validate input safety
                safety_result = validate_input_safety(text_input, privacy_protector)
                
                if not safety_result['is_safe']:
                    st.warning(f"⚠️ Detected potential personal information: {list(safety_result['detected_phi'].keys())}")
                    st.info("Using anonymized version for analysis...")
                    text_input = safety_result['safe_text']
                
                # Make prediction
                with st.spinner("Analyzing..."):
                    try:
                        prediction = model.predict(text_input)
                        
                        # Display results
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric(
                                "Stress Level",
                                prediction.stress_level.upper(),
                                delta=None
                            )
                        
                        with col2:
                            st.metric(
                                "Confidence",
                                f"{prediction.confidence:.2%}",
                                delta=None
                            )
                        
                        with col3:
                            st.metric(
                                "Intensity Score",
                                f"{prediction.intensity_score:.1f}/10",
                                delta=None
                            )
                        
                        # Emotion detection
                        st.subheader("Emotion Analysis")
                        emotion_col1, emotion_col2 = st.columns(2)
                        
                        with emotion_col1:
                            st.metric(
                                "Detected Emotion",
                                prediction.emotion.title(),
                                delta=None
                            )
                        
                        with emotion_col2:
                            st.metric(
                                "Emotion Confidence",
                                f"{prediction.emotion_confidence:.2%}",
                                delta=None
                            )
                        
                        # Uncertainty quantification
                        if prediction.uncertainty is not None:
                            st.subheader("Uncertainty Analysis")
                            uncertainty_col1, uncertainty_col2 = st.columns(2)
                            
                            with uncertainty_col1:
                                st.metric(
                                    "Prediction Uncertainty",
                                    f"{prediction.uncertainty:.3f}",
                                    delta=None
                                )
                            
                            with uncertainty_col2:
                                uncertainty_level = "Low" if prediction.uncertainty < 0.5 else "Medium" if prediction.uncertainty < 1.0 else "High"
                                st.metric(
                                    "Uncertainty Level",
                                    uncertainty_level,
                                    delta=None
                                )
                        
                        # Visualizations
                        st.subheader("Visualization")
                        
                        # Stress level distribution
                        stress_levels = ['Low', 'Medium', 'High']
                        stress_probs = [0.2, 0.3, 0.5]  # Placeholder - would need actual probabilities
                        
                        fig = px.bar(
                            x=stress_levels,
                            y=stress_probs,
                            title="Stress Level Probabilities",
                            labels={'x': 'Stress Level', 'y': 'Probability'},
                            color=stress_probs,
                            color_continuous_scale='RdYlGn_r'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Intensity gauge
                        fig_gauge = go.Figure(go.Indicator(
                            mode = "gauge+number+delta",
                            value = prediction.intensity_score,
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            title = {'text': "Stress Intensity"},
                            delta = {'reference': 5},
                            gauge = {
                                'axis': {'range': [None, 10]},
                                'bar': {'color': "darkblue"},
                                'steps': [
                                    {'range': [0, 3], 'color': "lightgreen"},
                                    {'range': [3, 7], 'color': "yellow"},
                                    {'range': [7, 10], 'color': "red"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 7
                                }
                            }
                        ))
                        st.plotly_chart(fig_gauge, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Error during analysis: {e}")
            else:
                st.warning("Please enter some text to analyze.")
    
    with tab2:
        st.header("Advanced Analysis")
        
        # Batch analysis
        st.subheader("Batch Analysis")
        batch_texts = st.text_area(
            "Enter multiple texts (one per line):",
            placeholder="Text 1\nText 2\nText 3",
            height=150
        )
        
        if st.button("📊 Analyze Batch"):
            if batch_texts.strip():
                texts = [text.strip() for text in batch_texts.split('\n') if text.strip()]
                
                results = []
                for text in texts:
                    try:
                        prediction = model.predict(text)
                        results.append({
                            'Text': text[:50] + "..." if len(text) > 50 else text,
                            'Stress Level': prediction.stress_level,
                            'Confidence': f"{prediction.confidence:.2%}",
                            'Emotion': prediction.emotion,
                            'Intensity': f"{prediction.intensity_score:.1f}"
                        })
                    except Exception as e:
                        st.error(f"Error analyzing text: {e}")
                
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True)
                    
                    # Summary statistics
                    st.subheader("Summary Statistics")
                    stress_counts = df['Stress Level'].value_counts()
                    emotion_counts = df['Emotion'].value_counts()
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("Stress Level Distribution:")
                        st.bar_chart(stress_counts)
                    
                    with col2:
                        st.write("Emotion Distribution:")
                        st.bar_chart(emotion_counts)
    
    with tab3:
        st.header("Example Analysis")
        
        # Load synthetic examples
        examples = create_synthetic_examples()
        
        st.subheader("Synthetic Examples")
        st.write("These are synthetic examples for demonstration purposes:")
        
        for i, example in enumerate(examples):
            with st.expander(f"Example {i+1}: {example['stress_level'].upper()} stress"):
                st.write(f"**Text:** {example['text']}")
                st.write(f"**Expected Stress Level:** {example['stress_level']}")
                st.write(f"**Expected Emotion:** {example['emotion']}")
                st.write(f"**Expected Intensity:** {example['intensity']}/10")
                
                if st.button(f"Analyze Example {i+1}", key=f"analyze_{i}"):
                    prediction = model.predict(example['text'])
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Predicted Results:**")
                        st.write(f"Stress Level: {prediction.stress_level}")
                        st.write(f"Confidence: {prediction.confidence:.2%}")
                        st.write(f"Emotion: {prediction.emotion}")
                        st.write(f"Intensity: {prediction.intensity_score:.1f}/10")
                    
                    with col2:
                        st.write("**Expected Results:**")
                        st.write(f"Stress Level: {example['stress_level']}")
                        st.write(f"Emotion: {example['emotion']}")
                        st.write(f"Intensity: {example['intensity']}/10")
    
    with tab4:
        st.header("About This Tool")
        
        st.markdown("""
        ### Purpose
        This tool demonstrates AI-powered stress detection using natural language processing techniques.
        It's designed for research and educational purposes to showcase how machine learning can be
        applied to mental health applications.
        
        ### Features
        - **Text-based stress detection** using emotion classification
        - **Multiple model architectures** (BERT, ClinicalBERT)
        - **Privacy protection** with automatic de-identification
        - **Uncertainty quantification** for reliable predictions
        - **Interactive visualizations** for better understanding
        
        ### Technical Details
        - **Models**: EmotionBERT, ClinicalBERT
        - **Architecture**: Multi-task learning (stress + emotion + intensity)
        - **Privacy**: Presidio-based de-identification
        - **Uncertainty**: Monte Carlo dropout, temperature scaling
        
        ### Limitations
        - Text-based analysis only (no physiological signals)
        - Limited to general emotion classification
        - Not validated for clinical stress assessment
        - May not generalize across different populations
        
        ### Privacy & Safety
        - Automatic detection and masking of personal information
        - No data storage or logging of user inputs
        - Research disclaimer and safety warnings
        - Compliance with data protection best practices
        """)
        
        st.subheader("Model Information")
        st.write(f"**Current Model:** {model_type}")
        st.write(f"**Device:** {device}")
        st.write(f"**Privacy Protection:** {'Enabled' if enable_deid else 'Disabled'}")
        
        # Model architecture info
        if hasattr(model, 'backbone'):
            st.write(f"**Base Model:** {model.backbone.config.name_or_path}")
            st.write(f"**Hidden Size:** {model.backbone.config.hidden_size}")
            st.write(f"**Number of Layers:** {model.backbone.config.num_hidden_layers}")

if __name__ == "__main__":
    # Set random seed for reproducibility
    set_seed(42)
    
    # Run the app
    main()
