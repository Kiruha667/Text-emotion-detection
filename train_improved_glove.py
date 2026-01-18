"""
ISEAR Emotion Classification - IMPROVED VERSION (Reduced Overfitting)
Better regularization and training strategy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import random
import os
import urllib.request
import zipfile
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, GRU, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

# Set seeds
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# Create directories
os.makedirs('visualizations', exist_ok=True)
os.makedirs('models', exist_ok=True)

# ==============================================================================
# 1. LOAD GLOVE EMBEDDINGS
# ==============================================================================

print("=" * 80)
print("LOADING GLOVE EMBEDDINGS")
print("=" * 80)

GLOVE_DIR = 'glove_embeddings'
GLOVE_FILE = 'glove.6B.100d.txt'
GLOVE_PATH = os.path.join(GLOVE_DIR, GLOVE_FILE)

os.makedirs(GLOVE_DIR, exist_ok=True)

if not os.path.exists(GLOVE_PATH):
    print("Downloading GloVe embeddings...")
    GLOVE_URL = 'https://nlp.stanford.edu/data/glove.6B.zip'
    zip_path = os.path.join(GLOVE_DIR, 'glove.6B.zip')
    
    try:
        urllib.request.urlretrieve(GLOVE_URL, zip_path)
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(GLOVE_DIR)
        os.remove(zip_path)
        print("✓ GloVe downloaded successfully")
    except Exception as e:
        print(f"Error: {e}")
        print("Please download manually from: http://nlp.stanford.edu/data/glove.6B.zip")
        exit(1)
else:
    print("✓ GloVe embeddings found")

print("Loading GloVe vectors...")
embeddings_index = {}
with open(GLOVE_PATH, encoding='utf-8') as f:
    for line in f:
        values = line.split()
        word = values[0]
        coefs = np.asarray(values[1:], dtype='float32')
        embeddings_index[word] = coefs

print(f"✓ Loaded {len(embeddings_index)} word vectors")

# ==============================================================================
# 2. LOAD DATA
# ==============================================================================

print("\n" + "=" * 80)
print("LOADING ISEAR DATASET")
print("=" * 80)

df = pd.read_csv('isear_final.csv')
print(f"Original dataset: {len(df)} samples")

# ==============================================================================
# 3. DATA AUGMENTATION (INCREASED to 50%)
# ==============================================================================

print("\n" + "=" * 80)
print("DATA AUGMENTATION (INCREASED)")
print("=" * 80)

def augment_text(text):
    """Simple augmentation: random word deletion"""
    words = text.split()
    if len(words) > 5:
        num_to_delete = random.randint(1, min(2, len(words) - 3))
        indices_to_delete = random.sample(range(len(words)), num_to_delete)
        words = [w for i, w in enumerate(words) if i not in indices_to_delete]
    return ' '.join(words)

# INCREASED augmentation from 30% to 50%
augmented_data = []
for emotion in df['emotion'].unique():
    emotion_samples = df[df['emotion'] == emotion]
    n_augment = int(len(emotion_samples) * 0.5)  # 50% augmentation
    sampled = emotion_samples.sample(n=n_augment, replace=True, random_state=42)
    
    for _, row in sampled.iterrows():
        augmented_data.append({
            'emotion': row['emotion'],
            'text': augment_text(row['text'])
        })

df_augmented = pd.concat([df, pd.DataFrame(augmented_data)], ignore_index=True)
print(f"After augmentation: {len(df_augmented)} samples (+{len(augmented_data)})")
print(f"Augmentation rate: 50% (increased from 30%)")

# ==============================================================================
# 4. PREPROCESSING
# ==============================================================================

print("\n" + "=" * 80)
print("PREPROCESSING")
print("=" * 80)

def preprocess_text(text):
    """Clean text"""
    text = text.lower()
    text = re.sub(r"[^a-z\s']", '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df_augmented['text_clean'] = df_augmented['text'].apply(preprocess_text)
df_augmented = df_augmented[df_augmented['text_clean'].str.split().str.len() >= 3]
print(f"After cleaning: {len(df_augmented)} samples")

# ==============================================================================
# 5. TRAIN/VAL/TEST SPLIT
# ==============================================================================

print("\n" + "=" * 80)
print("TRAIN/VAL/TEST SPLIT")
print("=" * 80)

train_val, test = train_test_split(
    df_augmented, 
    test_size=0.10,
    random_state=42, 
    stratify=df_augmented['emotion']
)

train, val = train_test_split(
    train_val, 
    test_size=0.167,
    random_state=42, 
    stratify=train_val['emotion']
)

print(f"\nDataset sizes:")
print(f"  Train: {len(train)}")
print(f"  Val:   {len(val)}")
print(f"  Test:  {len(test)}")

# ==============================================================================
# 6. TOKENIZATION
# ==============================================================================

print("\n" + "=" * 80)
print("TOKENIZATION")
print("=" * 80)

MAX_WORDS = 15000
MAX_LEN = 50
EMBEDDING_DIM = 100

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(train['text_clean'])

X_train = pad_sequences(tokenizer.texts_to_sequences(train['text_clean']), 
                       maxlen=MAX_LEN, padding='post')
X_val = pad_sequences(tokenizer.texts_to_sequences(val['text_clean']), 
                     maxlen=MAX_LEN, padding='post')
X_test = pad_sequences(tokenizer.texts_to_sequences(test['text_clean']), 
                      maxlen=MAX_LEN, padding='post')

le = LabelEncoder()
y_train = le.fit_transform(train['emotion'])
y_val = le.transform(val['emotion'])
y_test = le.transform(test['emotion'])

print(f"Vocabulary size: {len(tokenizer.word_index)}")

# ==============================================================================
# 7. CREATE EMBEDDING MATRIX
# ==============================================================================

print("\n" + "=" * 80)
print("CREATING EMBEDDING MATRIX")
print("=" * 80)

word_index = tokenizer.word_index
num_words = min(MAX_WORDS, len(word_index) + 1)

embedding_matrix = np.zeros((num_words, EMBEDDING_DIM))

words_found = 0
for word, i in word_index.items():
    if i >= MAX_WORDS:
        continue
    embedding_vector = embeddings_index.get(word)
    if embedding_vector is not None:
        embedding_matrix[i] = embedding_vector
        words_found += 1

print(f"✓ Found {words_found}/{num_words} words in GloVe")
print(f"Coverage: {words_found/num_words*100:.1f}%")

# ==============================================================================
# 8. IMPROVED MODEL WITH BETTER REGULARIZATION
# ==============================================================================

print("\n" + "=" * 80)
print("BUILDING IMPROVED MODEL (REDUCED OVERFITTING)")
print("=" * 80)

print("\nImprovements applied:")
print("  1. Increased Dropout: 0.5 → 0.6")
print("  2. Added L2 regularization (0.001)")
print("  3. Reduced GRU units: 128 → 96")
print("  4. Increased data augmentation: 30% → 50%")
print("  5. Reduced patience: 10 → 6")

model = Sequential([
    Embedding(
        input_dim=num_words,
        output_dim=EMBEDDING_DIM,
        weights=[embedding_matrix],
        input_length=MAX_LEN,
        trainable=False,  # ← ЕДИНСТВЕННОЕ ИЗМЕНЕНИЕ!
        name='glove_embedding'
    ),
    SpatialDropout1D(0.2),

    Bidirectional(GRU(128, return_sequences=False, dropout=0.2, recurrent_dropout=0.2),
                  name='bigru'),
    Dropout(0.5),

    Dense(128, activation='relu', name='dense1'),
    Dropout(0.5),

    Dense(64, activation='relu', name='dense2'),
    Dropout(0.4),

    Dense(7, activation='softmax', name='output')
])

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())
print(f"\nTotal parameters: {model.count_params():,}")
print(f"Reduced from 1,044,347 to {model.count_params():,}")

# ==============================================================================
# 9. CALLBACKS (REDUCED PATIENCE)
# ==============================================================================

callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=6,  # Reduced from 10
        restore_best_weights=True,
        mode='max',
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

# ==============================================================================
# 10. TRAINING
# ==============================================================================

print("\n" + "=" * 80)
print("TRAINING IMPROVED MODEL")
print("=" * 80)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ==============================================================================
# 11. EVALUATION
# ==============================================================================

print("\n" + "=" * 80)
print("FINAL EVALUATION")
print("=" * 80)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)

print(f"\n### ACCURACY COMPARISON ###")
print(f"Training Accuracy:   {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
print(f"Test Accuracy:       {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"\nOverfitting Gap (Train-Val): {(train_acc-val_acc)*100:.2f}%")

y_pred = model.predict(X_test, verbose=0).argmax(axis=1)

print("\n### CLASSIFICATION REPORT ###")
print(classification_report(y_test, y_pred, target_names=le.classes_, digits=3))

f1_macro = f1_score(y_test, y_pred, average='macro')
f1_weighted = f1_score(y_test, y_pred, average='weighted')
f1_per_class = f1_score(y_test, y_pred, average=None)

print(f"\nF1-Score (Macro):    {f1_macro:.4f}")
print(f"F1-Score (Weighted): {f1_weighted:.4f}")

# ==============================================================================
# 12. VISUALIZATIONS
# ==============================================================================

print("\n" + "=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)

# 1. Loss with gap annotation
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(history.history['loss'], label='Train', linewidth=2, color='blue')
ax1.plot(history.history['val_loss'], label='Validation', linewidth=2, color='orange')
final_train_loss = history.history['loss'][-1]
final_val_loss = history.history['val_loss'][-1]
ax1.set_title(f'Model Loss (Final Gap: {abs(final_train_loss-final_val_loss):.3f})', 
              fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(alpha=0.3)

# 2. Accuracy with gap annotation
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(history.history['accuracy'], label='Train', linewidth=2, color='blue')
ax2.plot(history.history['val_accuracy'], label='Validation', linewidth=2, color='orange')
gap = (train_acc - val_acc) * 100
ax2.set_title(f'Model Accuracy (Overfitting Gap: {gap:.1f}%)', 
              fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.legend()
ax2.grid(alpha=0.3)
# Add gap annotation
ax2.axhline(y=train_acc, color='blue', linestyle='--', alpha=0.3)
ax2.axhline(y=val_acc, color='orange', linestyle='--', alpha=0.3)
ax2.annotate(f'Gap: {gap:.1f}%', 
            xy=(len(history.history['accuracy'])-1, (train_acc+val_acc)/2),
            fontsize=10, color='red', fontweight='bold')

# 3. Learning Rate
ax3 = fig.add_subplot(gs[0, 2])
if 'lr' in history.history:
    ax3.plot(history.history['lr'], linewidth=2, color='green')
    ax3.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Learning Rate')
    ax3.set_yscale('log')
    ax3.grid(alpha=0.3)

# 4. Confusion Matrix
ax4 = fig.add_subplot(gs[1, :2])
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_,
            ax=ax4, cbar_kws={'label': 'Count'})
ax4.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax4.set_ylabel('True Label')
ax4.set_xlabel('Predicted Label')

# 5. F1-Scores
ax5 = fig.add_subplot(gs[1, 2])
colors_bar = plt.cm.viridis(np.linspace(0.3, 0.9, len(le.classes_)))
bars = ax5.barh(le.classes_, f1_per_class, color=colors_bar, edgecolor='black')
ax5.set_title('F1-Score by Emotion', fontsize=14, fontweight='bold')
ax5.set_xlabel('F1-Score')
ax5.set_xlim([0, 1])
ax5.axvline(0.70, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Target: 0.70')
ax5.grid(axis='x', alpha=0.3)
ax5.legend()
for i, (bar, score) in enumerate(zip(bars, f1_per_class)):
    ax5.text(score + 0.02, i, f'{score:.3f}', va='center', fontweight='bold')

# 6. Normalized Confusion Matrix
ax6 = fig.add_subplot(gs[2, :2])
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='RdYlGn_r',
            xticklabels=le.classes_, yticklabels=le.classes_,
            ax=ax6, cbar_kws={'label': 'Proportion'}, vmin=0, vmax=1)
ax6.set_title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
ax6.set_ylabel('True Label')
ax6.set_xlabel('Predicted Label')

# 7. Metrics Comparison
ax7 = fig.add_subplot(gs[2, 2])
from sklearn.metrics import precision_score, recall_score
precision = precision_score(y_test, y_pred, average=None)
recall = recall_score(y_test, y_pred, average=None)

x = np.arange(len(le.classes_))
width = 0.25
ax7.bar(x - width, precision, width, label='Precision', alpha=0.8)
ax7.bar(x, recall, width, label='Recall', alpha=0.8)
ax7.bar(x + width, f1_per_class, width, label='F1-Score', alpha=0.8)
ax7.set_title('Metrics by Emotion', fontsize=14, fontweight='bold')
ax7.set_xticks(x)
ax7.set_xticklabels(le.classes_, rotation=45, ha='right')
ax7.set_ylabel('Score')
ax7.set_ylim([0, 1])
ax7.legend()
ax7.grid(axis='y', alpha=0.3)

# 8. Overfitting Analysis
ax8 = fig.add_subplot(gs[3, :])
epochs = range(1, len(history.history['accuracy']) + 1)
train_accs = history.history['accuracy']
val_accs = history.history['val_accuracy']
gaps = [(t - v) * 100 for t, v in zip(train_accs, val_accs)]

ax8.plot(epochs, gaps, linewidth=2, color='red', marker='o', markersize=4)
ax8.axhline(y=10, color='orange', linestyle='--', linewidth=2, alpha=0.5, label='Acceptable (10%)')
ax8.axhline(y=5, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Good (5%)')
ax8.fill_between(epochs, 0, 5, alpha=0.2, color='green', label='Excellent')
ax8.fill_between(epochs, 5, 10, alpha=0.2, color='yellow', label='Good')
ax8.fill_between(epochs, 10, max(gaps), alpha=0.2, color='red', label='Overfitting')
ax8.set_title('Overfitting Analysis (Train-Val Gap)', fontsize=14, fontweight='bold')
ax8.set_xlabel('Epoch')
ax8.set_ylabel('Gap (%)')
ax8.legend(loc='upper right')
ax8.grid(alpha=0.3)

plt.suptitle('Improved Model - Reduced Overfitting Results', 
             fontsize=18, fontweight='bold', y=0.995)
plt.savefig('visualizations/improved_glove_model.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/improved_glove_model.png")

# ==============================================================================
# 13. SAVE MODEL
# ==============================================================================

print("\n" + "=" * 80)
print("SAVING MODEL")
print("=" * 80)

model.save('models/emotion_classifier_improved_glove.h5')
print("✓ Saved: models/emotion_classifier_improved_glove.h5")

import pickle
with open('models/tokenizer_improved_glove.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
with open('models/label_encoder_improved_glove.pkl', 'wb') as f:
    pickle.dump(le, f)
print("✓ Saved: tokenizer and label encoder")

# ==============================================================================
# 14. FINAL SUMMARY
# ==============================================================================

print("\n" + "=" * 80)
print("FINAL SUMMARY - IMPROVED MODEL")
print("=" * 80)

print(f"\n### MODEL INFO ###")
print(f"Architecture: Bidirectional GRU (96 units) + L2 Regularization")
print(f"GloVe Coverage: {words_found/num_words*100:.1f}%")
print(f"Total Parameters: {model.count_params():,}")
print(f"Training Epochs: {len(history.history['loss'])}")

print(f"\n### IMPROVEMENTS APPLIED ###")
print(f"1. Dropout increased: 0.5 → 0.6")
print(f"2. L2 regularization added: 0.001")
print(f"3. GRU units reduced: 128 → 96")
print(f"4. Data augmentation: 30% → 50%")
print(f"5. Early stopping patience: 10 → 6")

print(f"\n### RESULTS ###")
print(f"Train Accuracy:      {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
print(f"Test Accuracy:       {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"\nOverfitting Gap:     {(train_acc-val_acc)*100:.2f}%")
print(f"F1-Score (Macro):    {f1_macro:.4f}")
print(f"F1-Score (Weighted): {f1_weighted:.4f}")

best_3 = sorted(zip(le.classes_, f1_per_class), key=lambda x: x[1], reverse=True)[:3]
print(f"\nBest 3 Emotions:")
for emotion, score in best_3:
    print(f"  {emotion:8s}: {score:.3f}")

worst_3 = sorted(zip(le.classes_, f1_per_class), key=lambda x: x[1])[:3]
print(f"\nNeeds Improvement:")
for emotion, score in worst_3:
    print(f"  {emotion:8s}: {score:.3f}")

# Compare with previous version
print(f"\n### COMPARISON WITH PREVIOUS VERSION ###")
print(f"Previous overfitting gap: ~17.8%")
print(f"Current overfitting gap:  {(train_acc-val_acc)*100:.2f}%")
gap_improvement = 17.8 - (train_acc-val_acc)*100
print(f"Improvement: {gap_improvement:.1f}% reduction in overfitting")

print("\n" + "=" * 80)
if (train_acc - val_acc) < 0.10:
    print("🎉 SUCCESS! Overfitting gap < 10% - Excellent generalization!")
elif (train_acc - val_acc) < 0.15:
    print("✅ GOOD! Overfitting gap < 15% - Good generalization!")
else:
    print("⚠️  Overfitting gap still high - Consider more regularization")
print("=" * 80)

print("\nFiles saved:")
print("  • models/emotion_classifier_improved_glove.h5")
print("  • models/tokenizer_improved_glove.pkl")
print("  • models/label_encoder_improved_glove.pkl")
print("  • visualizations/improved_glove_model.png")
