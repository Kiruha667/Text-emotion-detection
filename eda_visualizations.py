"""
ISEAR Dataset - Exploratory Data Analysis (EDA)
Comprehensive visualizations for understanding the dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
from collections import Counter

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ==============================================================================
# LOAD DATA
# ==============================================================================

print("Loading ISEAR dataset...")
df = pd.read_csv('isear_final.csv')

print(f"Dataset loaded: {len(df)} samples")
print(f"Emotions: {df['emotion'].unique()}")

# ==============================================================================
# PREPROCESSING FOR ANALYSIS
# ==============================================================================

def preprocess_text(text):
    """Clean text for analysis"""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Add analysis columns
df['text_clean'] = df['text'].apply(preprocess_text)
df['text_length'] = df['text'].str.len()
df['word_count'] = df['text'].str.split().str.len()
df['avg_word_length'] = df['text_clean'].apply(lambda x: np.mean([len(word) for word in x.split()]) if x else 0)

# ==============================================================================
# COMPREHENSIVE VISUALIZATIONS
# ==============================================================================

# Create large figure with multiple subplots
fig = plt.figure(figsize=(20, 24))
gs = fig.add_gridspec(6, 3, hspace=0.4, wspace=0.3)

# Color palette for emotions
emotion_colors = {
    'joy': '#FFD700',
    'sadness': '#4682B4',
    'anger': '#DC143C',
    'fear': '#800080',
    'disgust': '#228B22',
    'shame': '#FF69B4',
    'guilt': '#696969'
}

emotions = sorted(df['emotion'].unique())
colors = [emotion_colors[e] for e in emotions]

# ==============================================================================
# 1. EMOTION DISTRIBUTION (Bar Chart)
# ==============================================================================
ax1 = fig.add_subplot(gs[0, :2])
emotion_counts = df['emotion'].value_counts().sort_index()
bars = ax1.bar(emotion_counts.index, emotion_counts.values, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_title('Distribution of Emotions', fontsize=16, fontweight='bold', pad=15)
ax1.set_xlabel('Emotion', fontsize=13)
ax1.set_ylabel('Count', fontsize=13)
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 15,
             f'{int(height)}',
             ha='center', va='bottom', fontsize=11, fontweight='bold')

# ==============================================================================
# 2. EMOTION PIE CHART
# ==============================================================================
ax2 = fig.add_subplot(gs[0, 2])
ax2.pie(emotion_counts.values, labels=emotion_counts.index, autopct='%1.1f%%',
        colors=colors, startangle=90, textprops={'fontsize': 10, 'weight': 'bold'})
ax2.set_title('Emotion Proportions', fontsize=14, fontweight='bold', pad=15)

# ==============================================================================
# 3. TEXT LENGTH DISTRIBUTION
# ==============================================================================
ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(df['text_length'], bins=50, color='skyblue', edgecolor='navy', alpha=0.7)
ax3.axvline(df['text_length'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["text_length"].mean():.0f}')
ax3.axvline(df['text_length'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["text_length"].median():.0f}')
ax3.set_title('Text Length Distribution (Characters)', fontsize=14, fontweight='bold')
ax3.set_xlabel('Text Length (characters)', fontsize=12)
ax3.set_ylabel('Frequency', fontsize=12)
ax3.legend()
ax3.grid(alpha=0.3)

# ==============================================================================
# 4. WORD COUNT DISTRIBUTION
# ==============================================================================
ax4 = fig.add_subplot(gs[1, 1])
ax4.hist(df['word_count'], bins=40, color='lightcoral', edgecolor='darkred', alpha=0.7)
ax4.axvline(df['word_count'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["word_count"].mean():.1f}')
ax4.axvline(df['word_count'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["word_count"].median():.0f}')
ax4.set_title('Word Count Distribution', fontsize=14, fontweight='bold')
ax4.set_xlabel('Word Count', fontsize=12)
ax4.set_ylabel('Frequency', fontsize=12)
ax4.legend()
ax4.grid(alpha=0.3)

# ==============================================================================
# 5. AVERAGE WORD LENGTH DISTRIBUTION
# ==============================================================================
ax5 = fig.add_subplot(gs[1, 2])
ax5.hist(df['avg_word_length'], bins=30, color='plum', edgecolor='purple', alpha=0.7)
ax5.axvline(df['avg_word_length'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["avg_word_length"].mean():.2f}')
ax5.set_title('Average Word Length Distribution', fontsize=14, fontweight='bold')
ax5.set_xlabel('Average Word Length', fontsize=12)
ax5.set_ylabel('Frequency', fontsize=12)
ax5.legend()
ax5.grid(alpha=0.3)

# ==============================================================================
# 6. TEXT LENGTH BY EMOTION (Box Plot)
# ==============================================================================
ax6 = fig.add_subplot(gs[2, :])
df_sorted = df.sort_values('emotion')
emotion_order = sorted(df['emotion'].unique())
bp = ax6.boxplot([df_sorted[df_sorted['emotion'] == e]['text_length'].values for e in emotion_order],
                  labels=emotion_order,
                  patch_artist=True,
                  showmeans=True,
                  meanprops=dict(marker='D', markerfacecolor='red', markersize=8))

# Color boxes
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

ax6.set_title('Text Length Distribution by Emotion', fontsize=16, fontweight='bold', pad=15)
ax6.set_xlabel('Emotion', fontsize=13)
ax6.set_ylabel('Text Length (characters)', fontsize=13)
ax6.grid(axis='y', alpha=0.3)

# ==============================================================================
# 7. WORD COUNT BY EMOTION (Violin Plot)
# ==============================================================================
ax7 = fig.add_subplot(gs[3, :])
parts = ax7.violinplot([df[df['emotion'] == e]['word_count'].values for e in emotion_order],
                       positions=range(len(emotion_order)),
                       showmeans=True,
                       showmedians=True)

# Color violins
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(colors[i])
    pc.set_alpha(0.6)

ax7.set_xticks(range(len(emotion_order)))
ax7.set_xticklabels(emotion_order)
ax7.set_title('Word Count Distribution by Emotion (Violin Plot)', fontsize=16, fontweight='bold', pad=15)
ax7.set_xlabel('Emotion', fontsize=13)
ax7.set_ylabel('Word Count', fontsize=13)
ax7.grid(axis='y', alpha=0.3)

# ==============================================================================
# 8. AVERAGE METRICS BY EMOTION (Grouped Bar Chart)
# ==============================================================================
ax8 = fig.add_subplot(gs[4, :2])
metrics_by_emotion = df.groupby('emotion').agg({
    'text_length': 'mean',
    'word_count': 'mean',
    'avg_word_length': 'mean'
}).sort_index()

x = np.arange(len(emotions))
width = 0.25

bars1 = ax8.bar(x - width, metrics_by_emotion['text_length'], width, label='Text Length', color='skyblue', edgecolor='black')
bars2 = ax8.bar(x, metrics_by_emotion['word_count'] * 5, width, label='Word Count (×5)', color='lightcoral', edgecolor='black')
bars3 = ax8.bar(x + width, metrics_by_emotion['avg_word_length'] * 20, width, label='Avg Word Len (×20)', color='plum', edgecolor='black')

ax8.set_title('Average Metrics by Emotion', fontsize=14, fontweight='bold')
ax8.set_xlabel('Emotion', fontsize=12)
ax8.set_ylabel('Value (scaled)', fontsize=12)
ax8.set_xticks(x)
ax8.set_xticklabels(emotions, rotation=45, ha='right')
ax8.legend()
ax8.grid(axis='y', alpha=0.3)

# ==============================================================================
# 9. CORRELATION HEATMAP
# ==============================================================================
ax9 = fig.add_subplot(gs[4, 2])
# Create numeric encoding for emotions
emotion_numeric = df['emotion'].map({e: i for i, e in enumerate(emotions)})
corr_data = pd.DataFrame({
    'Emotion': emotion_numeric,
    'Text Length': df['text_length'],
    'Word Count': df['word_count'],
    'Avg Word Len': df['avg_word_length']
})
correlation = corr_data.corr()

sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, ax=ax9, cbar_kws={'shrink': 0.8})
ax9.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')

# ==============================================================================
# 10. TOP 20 MOST COMMON WORDS (Overall)
# ==============================================================================
ax10 = fig.add_subplot(gs[5, :])

# Get all words
all_words = ' '.join(df['text_clean']).split()
word_freq = Counter(all_words)

# Remove common stop words
stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                  'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
                  'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                  'could', 'should', 'may', 'might', 'can', 'that', 'this', 'it', 'i',
                  'my', 'me', 'he', 'she', 'him', 'her', 'his', 'we', 'they', 'them'])

filtered_words = {word: count for word, count in word_freq.items() 
                 if word not in stop_words and len(word) > 2}

top_words = dict(sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)[:20])

ax10.barh(list(top_words.keys()), list(top_words.values()), color='teal', edgecolor='black')
ax10.set_title('Top 20 Most Common Words (Excluding Stop Words)', fontsize=14, fontweight='bold')
ax10.set_xlabel('Frequency', fontsize=12)
ax10.set_ylabel('Word', fontsize=12)
ax10.invert_yaxis()
ax10.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/isear_comprehensive_eda.png', dpi=300, bbox_inches='tight', facecolor='white')
print("\n✓ Comprehensive EDA saved: visualizations/isear_comprehensive_eda.png")

# ==============================================================================
# WORD CLOUDS FOR EACH EMOTION
# ==============================================================================

print("\nGenerating word clouds for each emotion...")

fig2, axes = plt.subplots(3, 3, figsize=(18, 18))
axes = axes.flatten()

for idx, emotion in enumerate(emotions):
    # Get text for this emotion
    emotion_text = ' '.join(df[df['emotion'] == emotion]['text_clean'])
    
    # Generate word cloud
    wordcloud = WordCloud(
        width=800, 
        height=400,
        background_color='white',
        colormap='tab10',
        max_words=100,
        relative_scaling=0.5,
        min_font_size=10
    ).generate(emotion_text)
    
    # Plot
    axes[idx].imshow(wordcloud, interpolation='bilinear')
    axes[idx].set_title(f'{emotion.upper()}', fontsize=16, fontweight='bold', 
                       color=emotion_colors[emotion], pad=10)
    axes[idx].axis('off')

# Remove extra subplot
axes[-2].remove()
axes[-1].remove()

plt.tight_layout()
plt.savefig('visualizations/emotion_wordclouds.png', dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Word clouds saved: visualizations/emotion_wordclouds.png")

# ==============================================================================
# STATISTICS TABLE
# ==============================================================================

print("\n" + "=" * 80)
print("DATASET STATISTICS")
print("=" * 80)

stats = df.groupby('emotion').agg({
    'text_length': ['mean', 'std', 'min', 'max'],
    'word_count': ['mean', 'std', 'min', 'max'],
    'avg_word_length': ['mean', 'std']
}).round(2)

print("\n### TEXT LENGTH STATISTICS ###")
print(stats['text_length'])

print("\n### WORD COUNT STATISTICS ###")
print(stats['word_count'])

print("\n### AVERAGE WORD LENGTH STATISTICS ###")
print(stats['avg_word_length'])

# Overall statistics
print("\n### OVERALL STATISTICS ###")
print(f"Total samples: {len(df)}")
print(f"Total unique words: {len(set(' '.join(df['text_clean']).split()))}")
print(f"Average text length: {df['text_length'].mean():.2f} characters")
print(f"Average word count: {df['word_count'].mean():.2f} words")
print(f"Average word length: {df['avg_word_length'].mean():.2f} characters")

# Save statistics to CSV
stats.to_csv('visualizations/dataset_statistics.csv')
print("\n✓ Statistics saved: visualizations/dataset_statistics.csv")

# ==============================================================================
# TOP WORDS PER EMOTION
# ==============================================================================

print("\n" + "=" * 80)
print("TOP 10 WORDS PER EMOTION")
print("=" * 80)

top_words_per_emotion = {}

for emotion in emotions:
    emotion_text = ' '.join(df[df['emotion'] == emotion]['text_clean']).split()
    emotion_word_freq = Counter(emotion_text)
    
    # Filter stop words
    filtered = {word: count for word, count in emotion_word_freq.items() 
               if word not in stop_words and len(word) > 2}
    
    top_10 = dict(sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:10])
    top_words_per_emotion[emotion] = top_10
    
    print(f"\n{emotion.upper()}:")
    for i, (word, count) in enumerate(top_10.items(), 1):
        print(f"  {i}. {word}: {count}")

# Save to file
with open('visualizations/top_words_per_emotion.txt', 'w') as f:
    for emotion, words in top_words_per_emotion.items():
        f.write(f"\n{emotion.upper()}:\n")
        for i, (word, count) in enumerate(words.items(), 1):
            f.write(f"  {i}. {word}: {count}\n")

print("\n✓ Top words saved: visualizations/top_words_per_emotion.txt")

# ==============================================================================
# SAMPLE TEXTS
# ==============================================================================

print("\n" + "=" * 80)
print("SAMPLE TEXTS FROM EACH EMOTION")
print("=" * 80)

for emotion in emotions:
    print(f"\n### {emotion.upper()} ###")
    samples = df[df['emotion'] == emotion].sample(n=3, random_state=42)
    for i, text in enumerate(samples['text'], 1):
        print(f"{i}. {text[:150]}...")

print("\n" + "=" * 80)
print("EDA COMPLETED!")
print("=" * 80)
print("\nGenerated files:")
print("  ✓ visualizations/isear_comprehensive_eda.png")
print("  ✓ visualizations/emotion_wordclouds.png")
print("  ✓ visualizations/dataset_statistics.csv")
print("  ✓ visualizations/top_words_per_emotion.txt")
