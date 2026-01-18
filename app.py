"""
Emotion Classification Demo - Streamlit Web App
Interactive demo for ISEAR emotion classifier with GloVe embeddings
"""

import streamlit as st
import pickle
import re
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import plotly.graph_objects as go
import plotly.express as px

# ==============================================================================
# PAGE CONFIG
# ==============================================================================

st.set_page_config(
    page_title="Emotion Classifier",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CONSTANTS
# ==============================================================================

MAX_LEN = 50

EMOTION_EMOJI = {
    'joy': '😊',
    'sadness': '😢',
    'anger': '😠',
    'fear': '😨',
    'disgust': '🤢',
    'shame': '😳',
    'guilt': '😔'
}

EMOTION_COLORS = {
    'joy': '#FFD700',
    'sadness': '#4682B4',
    'anger': '#DC143C',
    'fear': '#800080',
    'disgust': '#228B22',
    'shame': '#FF69B4',
    'guilt': '#696969'
}

EMOTION_DESCRIPTIONS = {
    'joy': 'Feeling of happiness, delight, or pleasure',
    'sadness': 'Feeling of sorrow, unhappiness, or grief',
    'anger': 'Strong feeling of annoyance or hostility',
    'fear': 'Feeling of anxiety or apprehension',
    'disgust': 'Feeling of revulsion or strong disapproval',
    'shame': 'Feeling of humiliation or distress',
    'guilt': 'Feeling of responsibility for wrongdoing'
}

# ==============================================================================
# LOAD MODELS
# ==============================================================================

@st.cache_resource
def load_artifacts():
    """Load model and artifacts"""
    try:
        # Try GloVe model first
        model = load_model('models/emotion_classifier_glove.h5')
        
        with open('models/tokenizer_glove.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        
        with open('models/label_encoder_glove.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        return model, tokenizer, label_encoder, "GloVe"
    except FileNotFoundError:
        try:
            # Fallback to final model
            model = load_model('models/emotion_classifier_final.h5')
            
            with open('models/tokenizer_final.pkl', 'rb') as f:
                tokenizer = pickle.load(f)
            
            with open('models/label_encoder_final.pkl', 'rb') as f:
                label_encoder = pickle.load(f)
            
            return model, tokenizer, label_encoder, "Final"
        except FileNotFoundError:
            st.error("⚠️ Model files not found! Please run training script first.")
            st.stop()

model, tokenizer, le, model_type = load_artifacts()

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def preprocess_text(text):
    """Clean text"""
    text = text.lower()
    text = re.sub(r"[^a-z\s']", '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_emotion(text):
    """Predict emotion from text"""
    # Preprocess
    text_clean = preprocess_text(text)
    
    if not text_clean or len(text_clean.split()) < 2:
        return None, None, None
    
    # Tokenize
    sequence = tokenizer.texts_to_sequences([text_clean])
    padded = pad_sequences(sequence, maxlen=MAX_LEN, padding='post')
    
    # Predict
    pred = model.predict(padded, verbose=0)
    emotion_idx = pred.argmax()
    emotion = le.classes_[emotion_idx]
    confidence = pred[0][emotion_idx]
    
    # All probabilities
    emotion_probs = {
        le.classes_[i]: float(pred[0][i]) 
        for i in range(len(le.classes_))
    }
    
    return emotion, confidence, emotion_probs

# ==============================================================================
# CUSTOM CSS
# ==============================================================================

st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .emotion-card {
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid;
        margin: 1rem 0;
        text-align: center;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #667eea;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-size: 1.1rem;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #764ba2;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# MAIN APP
# ==============================================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>😊 Emotion Classification Demo</h1>
    <p>Analyze emotions in text using Deep Learning with GloVe Embeddings
    \nGroup: BDA-2304
    \nSelivankin Kirill | Bekturganov Bakhnur
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("ℹ️ About the Model")
    
    st.markdown(f"""
    **Model Type:** {model_type}  
    **Architecture:** Bidirectional GRU  
    **Embeddings:** GloVe (100d)  
    **Training Data:** ISEAR Dataset  
    **Accuracy:** 73.8%  
    **F1-Score:** 0.738
    
    ---
    
    ### 📊 Dataset Info
    - **Samples:** 7,516 emotional experiences
    - **Languages:** 37 countries
    - **Emotions:** 7 categories
    - **Quality:** Research-grade data
    
    ---
    
    ### 🎯 Best Performing Emotions
    - 😊 Joy: 85.0%
    - 😨 Fear: 80.3%
    - 😢 Sadness: 78.5%
    
    ---
    
    ### 🧠 Technology Stack
    - **Framework:** TensorFlow/Keras
    - **Embeddings:** GloVe (Stanford NLP)
    - **Interface:** Streamlit
    - **Visualization:** Plotly
    """)
    
    st.markdown("---")
    st.markdown("**Developed for Applied ML Course**")

# Main content area
tab1, tab2, tab3 = st.tabs(["🔮 Single Prediction", "📊 Batch Analysis", "💡 Examples"])

# ==============================================================================
# TAB 1: SINGLE PREDICTION
# ==============================================================================

with tab1:
    st.subheader("📝 Enter Your Text")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Text input
        user_input = st.text_area(
            "Type or paste your text here:",
            height=150,
            placeholder="Example: I felt so happy when I received the good news!",
            help="Enter a sentence describing an emotional experience"
        )
        
        # Example dropdown
        example_texts = {
            "Select an example...": "",
            "Joy 😊": "I was so excited when I got accepted to my dream university! Best day of my life!",
            "Sadness 😢": "I felt really sad and lonely after my best friend moved to another country.",
            "Anger 😠": "I was furious when someone took credit for my hard work without asking!",
            "Fear 😨": "I was terrified walking alone in the dark alley late at night.",
            "Disgust 🤢": "The food was absolutely disgusting and I couldn't finish it.",
            "Shame 😳": "I felt so embarrassed when I tripped and fell in front of everyone.",
            "Guilt 😔": "I feel guilty for not visiting my grandparents more often."
        }
        
        selected_example = st.selectbox("Or choose an example:", list(example_texts.keys()))
        
        if selected_example != "Select an example...":
            user_input = example_texts[selected_example]
        
        # Predict button
        predict_button = st.button("🔮 Analyze Emotion", type="primary")
    
    with col2:
        st.markdown("### Quick Stats")
        st.metric("Model Type", model_type)
        st.metric("Accuracy", "73.8%")
        st.metric("Classes", "7 emotions")
    
    # Prediction results
    if predict_button and user_input:
        with st.spinner("Analyzing..."):
            emotion, confidence, all_probs = predict_emotion(user_input)
        
        if emotion is None:
            st.warning("⚠️ Please enter a longer text (at least 2 words)")
        else:
            st.markdown("---")
            
            # Main result
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col2:
                color = EMOTION_COLORS[emotion]
                st.markdown(f"""
                <div class="emotion-card" style="border-color: {color}; background-color: {color}22;">
                    <h1 style="font-size: 4rem; margin: 0;">{EMOTION_EMOJI[emotion]}</h1>
                    <h2 style="color: {color}; margin: 0.5rem 0;">{emotion.upper()}</h2>
                    <p style="font-size: 1.2rem; margin: 0.5rem 0;">Confidence: <b>{confidence:.1%}</b></p>
                    <p style="color: #666; margin: 0;">{EMOTION_DESCRIPTIONS[emotion]}</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Probability bars
            st.subheader("📊 Detailed Probabilities")
            
            sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
            
            for emo, prob in sorted_probs:
                col1, col2, col3 = st.columns([1, 4, 1])
                with col1:
                    st.markdown(f"### {EMOTION_EMOJI[emo]}")
                with col2:
                    st.markdown(f"**{emo.capitalize()}**")
                    st.progress(prob)
                with col3:
                    st.markdown(f"**{prob:.1%}**")
            
            # Visualization
            st.markdown("---")
            st.subheader("📈 Probability Distribution")
            
            fig = go.Figure(data=[
                go.Bar(
                    x=list(all_probs.keys()),
                    y=list(all_probs.values()),
                    marker_color=[EMOTION_COLORS[e] for e in all_probs.keys()],
                    text=[f'{p:.1%}' for p in all_probs.values()],
                    textposition='outside',
                    hovertemplate='<b>%{x}</b><br>Probability: %{y:.2%}<extra></extra>'
                )
            ])
            
            fig.update_layout(
                title="Emotion Probabilities",
                xaxis_title="Emotion",
                yaxis_title="Probability",
                yaxis_range=[0, 1],
                height=400,
                showlegend=False,
                hovermode='x'
            )
            
            st.plotly_chart(fig, use_container_width=True)

    elif predict_button and not user_input:
        st.warning("⚠️ Please enter some text first!")

# ==============================================================================
# TAB 2: BATCH ANALYSIS
# ==============================================================================

with tab2:
    st.subheader("📊 Batch Text Analysis")
    st.markdown("Analyze multiple texts at once (one per line)")
    
    batch_input = st.text_area(
        "Enter multiple texts (one per line):",
        height=200,
        placeholder="I am so happy today!\nI felt sad yesterday.\nThis makes me angry."
    )
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        batch_button = st.button("🔄 Analyze All", type="primary")
    
    if batch_button and batch_input:
        texts = [t.strip() for t in batch_input.split('\n') if t.strip()]
        
        if texts:
            results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, text in enumerate(texts):
                status_text.text(f"Processing {i+1}/{len(texts)}...")
                emotion, confidence, _ = predict_emotion(text)
                
                if emotion:
                    results.append({
                        'Text': text[:60] + '...' if len(text) > 60 else text,
                        'Emotion': emotion.capitalize(),
                        'Emoji': EMOTION_EMOJI[emotion],
                        'Confidence': f'{confidence:.1%}'
                    })
                
                progress_bar.progress((i + 1) / len(texts))
            
            status_text.empty()
            progress_bar.empty()
            
            if results:
                st.success(f"✅ Analyzed {len(results)} texts successfully!")
                
                df_results = pd.DataFrame(results)
                
                # Display table
                st.dataframe(
                    df_results,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Emoji": st.column_config.TextColumn("", width="small"),
                        "Text": st.column_config.TextColumn("Text", width="large"),
                        "Emotion": st.column_config.TextColumn("Emotion", width="medium"),
                        "Confidence": st.column_config.TextColumn("Confidence", width="small")
                    }
                )
                
                # Emotion distribution
                st.markdown("---")
                st.subheader("📊 Emotion Distribution in Batch")
                
                emotion_counts = df_results['Emotion'].value_counts()
                
                fig = px.pie(
                    values=emotion_counts.values,
                    names=emotion_counts.index,
                    title="Distribution of Emotions",
                    color=emotion_counts.index,
                    color_discrete_map={e.capitalize(): EMOTION_COLORS[e.lower()] for e in emotion_counts.index}
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("⚠️ No valid texts to analyze")
        else:
            st.warning("⚠️ Please enter at least one text")

# ==============================================================================
# TAB 3: EXAMPLES
# ==============================================================================

with tab3:
    st.subheader("💡 Example Predictions")
    st.markdown("See how the model performs on various texts")
    
    examples = {
        "Joy": [
            "I was so excited when I got promoted at work!",
            "The surprise party made me incredibly happy!",
            "I felt pure joy holding my newborn baby."
        ],
        "Sadness": [
            "I felt empty and sad after my pet passed away.",
            "The goodbye at the airport left me heartbroken.",
            "I couldn't stop crying when I heard the bad news."
        ],
        "Anger": [
            "I was furious when they lied to me!",
            "The unfair treatment made me really angry.",
            "I felt rage when I saw the injustice."
        ],
        "Fear": [
            "I was terrified during the thunderstorm.",
            "The horror movie scared me so much!",
            "I felt panic when I realized I was lost."
        ],
        "Disgust": [
            "The rotten food was absolutely disgusting.",
            "I was revolted by their behavior.",
            "That smell made me feel sick."
        ],
        "Shame": [
            "I was so embarrassed when I forgot their name.",
            "I felt ashamed of my past mistakes.",
            "The humiliation was unbearable."
        ],
        "Guilt": [
            "I feel guilty for not being there for them.",
            "I regret not helping when I could.",
            "The guilt keeps me awake at night."
        ]
    }
    
    for emotion_name, texts in examples.items():
        with st.expander(f"{EMOTION_EMOJI[emotion_name.lower()]} {emotion_name} Examples"):
            for i, text in enumerate(texts, 1):
                pred_emotion, pred_conf, _ = predict_emotion(text)
                
                is_correct = pred_emotion == emotion_name.lower()
                status = "✅" if is_correct else "❌"
                
                st.markdown(f"""
                **{i}.** {text}  
                {status} Predicted: **{pred_emotion.upper()}** ({pred_conf:.1%})
                """)

# ==============================================================================
# FOOTER
# ==============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p><b>Emotion Classification using ISEAR Dataset</b></p>
    <p>Model: Bidirectional GRU with GloVe Embeddings | Accuracy: 73.8% | F1-Score: 0.738</p>
    <p>Developed for Applied Machine Learning Course | 2024</p>
</div>
""", unsafe_allow_html=True)
