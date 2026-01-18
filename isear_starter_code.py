"""
ISEAR Emotion Classification - Training Script
Dataset: ISEAR (7 emotions, 7516 samples)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, GRU, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ==============================================================================
# 1. LOAD AND EXPLORE DATA
# ==============================================================================

print("=" * 80)
print("LOADING ISEAR DATASET")
print("=" * 80)

# Load dataset
df = pd.read_csv('isear_final.csv')

print(f"\nDataset shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nEmotion distribution:")
print(df['emotion'].value_counts().sort_index())

print(f"\nSample texts:")
for emotion in df['emotion'].unique()[:3]:
    print(f"\n{emotion.upper()}:")
    print(f"  {df[df['emotion'] == emotion]['text'].iloc[0][:100]}...")

# ==============================================================================
# 2. PREPROCESSING
# ==============================================================================

print("\n" + "=" * 80)
print("PREPROCESSING")
print("=" * 80)

def preprocess_text(text):
    """Clean and normalize text"""
    # Lowercase
    text = text.lower()
    
    # Remove special characters (keep only letters and spaces)
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Apply preprocessing
df['text_clean'] = df['text'].apply(preprocess_text)

print(f"\nPreprocessing example:")
print(f"Original: {df['text'].iloc[0][:80]}")
print(f"Cleaned:  {df['text_clean'].iloc[0][:80]}")

# ==============================================================================
# 3. TRAIN/VAL/TEST SPLIT
# ==============================================================================

print("\n" + "=" * 80)
print("TRAIN/VAL/TEST SPLIT")
print("=" * 80)

# Split 70/15/15
train_val, test = train_test_split(
    df, 
    test_size=0.15, 
    random_state=42, 
    stratify=df['emotion']
)

train, val = train_test_split(
    train_val, 
    test_size=0.176,  # 0.176 of 85% = 15% of total
    random_state=42, 
    stratify=train_val['emotion']
)

print(f"\nDataset sizes:")
print(f"  Train: {len(train)} ({len(train)/len(df)*100:.1f}%)")
print(f"  Val:   {len(val)} ({len(val)/len(df)*100:.1f}%)")
print(f"  Test:  {len(test)} ({len(test)/len(df)*100:.1f}%)")

print(f"\nTrain distribution:")
print(train['emotion'].value_counts().sort_index())

# ==============================================================================
# 4. TOKENIZATION & SEQUENCES
# ==============================================================================

print("\n" + "=" * 80)
print("TOKENIZATION")
print("=" * 80)

# Parameters
MAX_WORDS = 10000  # Vocabulary size
MAX_LEN = 50       # Max sequence length

# Create tokenizer
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(train['text_clean'])

print(f"\nVocabulary size: {len(tokenizer.word_index)}")
print(f"Using top-{MAX_WORDS} words")

# Convert texts to sequences
X_train = tokenizer.texts_to_sequences(train['text_clean'])
X_val = tokenizer.texts_to_sequences(val['text_clean'])
X_test = tokenizer.texts_to_sequences(test['text_clean'])

# Padding
X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding='post', truncating='post')
X_val = pad_sequences(X_val, maxlen=MAX_LEN, padding='post', truncating='post')
X_test = pad_sequences(X_test, maxlen=MAX_LEN, padding='post', truncating='post')

print(f"\nX_train shape: {X_train.shape}")
print(f"Sample sequence (first 10 tokens):")
print(X_train[0][:10])

# Label Encoding
le = LabelEncoder()
y_train = le.fit_transform(train['emotion'])
y_val = le.transform(val['emotion'])
y_test = le.transform(test['emotion'])

print(f"\nClasses: {list(le.classes_)}")
print(f"y_train shape: {y_train.shape}")

# ==============================================================================
# 5. MODEL ARCHITECTURE
# ==============================================================================

print("\n" + "=" * 80)
print("BUILDING MODEL")
print("=" * 80)

# Model parameters
EMBEDDING_DIM = 128
GRU_UNITS = 256
DROPOUT_RATE = 0.4
NUM_CLASSES = len(le.classes_)

# Build model: Bidirectional GRU
model = Sequential([
    Embedding(MAX_WORDS, EMBEDDING_DIM, input_length=MAX_LEN),

    # Два GRU слоя вместо одного
    Bidirectional(GRU(128, return_sequences=True)),  # Первый
    Dropout(0.5),
    Bidirectional(GRU(64, return_sequences=False)),  # Второй
    Dropout(0.5),

    Dense(64, activation='relu'),  # Больше нейронов
    Dropout(0.5),
    Dense(7, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# ==============================================================================
# 6. TRAINING
# ==============================================================================

print("\n" + "=" * 80)
print("TRAINING MODEL")
print("=" * 80)

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        verbose=1
    )
]

# Train
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ==============================================================================
# 7. EVALUATION
# ==============================================================================

print("\n" + "=" * 80)
print("MODEL EVALUATION")
print("=" * 80)

# Predictions on test set
y_pred = model.predict(X_test).argmax(axis=1)

# Classification Report
print("\n### CLASSIFICATION REPORT ###")
print(classification_report(
    y_test, 
    y_pred, 
    target_names=le.classes_,
    digits=3
))

# F1-scores
f1_macro = f1_score(y_test, y_pred, average='macro')
f1_weighted = f1_score(y_test, y_pred, average='weighted')

print(f"\nF1-Score (Macro):    {f1_macro:.4f}")
print(f"F1-Score (Weighted): {f1_weighted:.4f}")

# ==============================================================================
# 8. VISUALIZATIONS
# ==============================================================================

print("\n" + "=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Training & Validation Loss
axes[0, 0].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[0, 0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
axes[0, 0].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# 2. Training & Validation Accuracy
axes[0, 1].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0, 1].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[0, 1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(alpha=0.3)

# 3. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_,
    ax=axes[1, 0],
    cbar_kws={'label': 'Count'}
)
axes[1, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('True Label')
axes[1, 0].set_xlabel('Predicted Label')

# 4. Per-class F1-scores
f1_per_class = f1_score(y_test, y_pred, average=None)
axes[1, 1].barh(le.classes_, f1_per_class, color='skyblue', edgecolor='navy')
axes[1, 1].set_title('F1-Score by Emotion', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('F1-Score')
axes[1, 1].set_ylabel('Emotion')
axes[1, 1].set_xlim([0, 1])
axes[1, 1].grid(axis='x', alpha=0.3)

# Add values on bars
for i, score in enumerate(f1_per_class):
    axes[1, 1].text(score + 0.02, i, f'{score:.3f}', va='center')

plt.tight_layout()
plt.savefig('visualizations/model_evaluation.png', dpi=300, bbox_inches='tight')
print("\nVisualizations saved: visualizations/model_evaluation.png")

# ==============================================================================
# 9. SAVE MODEL
# ==============================================================================

print("\n" + "=" * 80)
print("SAVING MODEL AND ARTIFACTS")
print("=" * 80)

# Save model
model.save('models/emotion_classifier_model.h5')
print("Model saved: models/emotion_classifier_model.h5")

# Save tokenizer
import pickle
with open('models/tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
print("Tokenizer saved: models/tokenizer.pkl")

# Save label encoder
with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
print("Label encoder saved: models/label_encoder.pkl")

# ==============================================================================
# 10. TEST PREDICTIONS
# ==============================================================================

print("\n" + "=" * 80)
print("SAMPLE PREDICTIONS")
print("=" * 80)

def predict_emotion(text):
    """Predict emotion for new text"""
    # Preprocess
    text_clean = preprocess_text(text)
    
    # Tokenize
    sequence = tokenizer.texts_to_sequences([text_clean])
    padded = pad_sequences(sequence, maxlen=MAX_LEN, padding='post')
    
    # Predict
    pred = model.predict(padded, verbose=0)
    emotion_idx = pred.argmax()
    emotion = le.classes_[emotion_idx]
    confidence = pred[0][emotion_idx]
    
    return emotion, confidence, pred[0]

# Test examples
test_examples = [
    "I felt so happy when I passed my exam!",
    "I was terrified when I heard the loud noise at night.",
    "I got really angry when someone cut in line.",
    "I felt sad when my pet died.",
    "That food was absolutely disgusting."
]

print("\n### TEST PREDICTIONS ###\n")
for text in test_examples:
    emotion, confidence, probs = predict_emotion(text)
    print(f"Text: {text}")
    print(f"Predicted: {emotion.upper()} (confidence: {confidence:.3f})")
    print(f"All probabilities: {dict(zip(le.classes_, probs.round(3)))}")
    print("-" * 80)

print("\n" + "=" * 80)
print("TRAINING COMPLETED!")
print("=" * 80)
print("\nFiles for Streamlit demo:")
print("  • models/emotion_classifier_model.h5")
print("  • models/tokenizer.pkl")
print("  • models/label_encoder.pkl")
print("\nNext step: Run Streamlit app!")
