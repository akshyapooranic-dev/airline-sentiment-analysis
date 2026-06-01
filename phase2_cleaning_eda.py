# ============================================================
#  Sentiment Analysis Project — Phase 2: Cleaning & EDA
#  Dataset: Twitter US Airline Sentiment
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import re
import warnings
from collections import Counter
warnings.filterwarnings('ignore')

# ── optional: WordCloud ──────────────────────────────────────
try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False
    print("WordCloud not installed. Run: pip install wordcloud")

# ── optional: NLTK ───────────────────────────────────────────
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt',     quiet=True)
    STOP_WORDS = set(stopwords.words('english'))
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False
    STOP_WORDS = {'i','me','my','we','our','you','your','he','she','it',
                  'is','are','was','were','be','been','being','have','has',
                  'had','do','does','did','will','would','could','should',
                  'may','might','a','an','the','and','but','or','nor','for',
                  'so','yet','at','by','in','of','on','to','up','as','if',
                  'rt','amp','via'}
    print("NLTK not installed. Run: pip install nltk")

# ============================================================
# 1. LOAD DATA
# ============================================================
print("\n" + "="*55)
print(" PHASE 2 — Data Cleaning & EDA")
print("="*55)

df = pd.read_csv('Tweets.csv')
print(f"\n✓ Loaded dataset  →  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

# ============================================================
# 2. SELECT USEFUL COLUMNS
# ============================================================
cols = ['tweet_id', 'airline_sentiment', 'airline_sentiment_confidence',
        'negativereason', 'airline', 'text', 'tweet_created']
df = df[cols].copy()
print(f"✓ Kept {len(cols)} relevant columns")

# ============================================================
# 3. DATA CLEANING — TEXT
# ============================================================
def clean_text(text):
    """Full text cleaning pipeline."""
    text = str(text).lower()                          # lowercase
    text = re.sub(r'@\w+', '', text)                  # remove @mentions
    text = re.sub(r'http\S+|www\S+', '', text)        # remove URLs
    text = re.sub(r'#(\w+)', r'\1', text)             # strip # keep word
    text = re.sub(r'[^a-z\s]', '', text)              # remove non-alpha
    text = re.sub(r'\s+', ' ', text).strip()          # collapse spaces
    return text

def remove_stopwords(text):
    tokens = text.split()
    return ' '.join([w for w in tokens if w not in STOP_WORDS and len(w) > 2])

df['clean_text'] = df['text'].apply(clean_text)
df['clean_text'] = df['clean_text'].apply(remove_stopwords)

# Optional stemming
if HAS_NLTK:
    stemmer = PorterStemmer()
    df['stemmed_text'] = df['clean_text'].apply(
        lambda x: ' '.join([stemmer.stem(w) for w in x.split()])
    )

# Remove empty rows after cleaning
df = df[df['clean_text'].str.strip() != ''].reset_index(drop=True)
print(f"✓ Text cleaned  →  {len(df):,} rows remaining")

# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================
df['tweet_length']    = df['text'].apply(len)
df['word_count']      = df['clean_text'].apply(lambda x: len(x.split()))
df['tweet_created']   = pd.to_datetime(df['tweet_created'], utc=True)
df['hour']            = df['tweet_created'].dt.hour
df['date']            = df['tweet_created'].dt.date

print("✓ Feature engineering done  (length, word count, hour, date)")

# ============================================================
# 5. SUMMARY STATS
# ============================================================
print("\n── Sentiment distribution ─────────────────────────────")
print(df['airline_sentiment'].value_counts())
print("\n── Avg tweet length per sentiment ─────────────────────")
print(df.groupby('airline_sentiment')['word_count'].mean().round(2))

# ============================================================
# 6. VISUALIZATIONS
# ============================================================
# Color palette aligned with sentiment
PALETTE = {'negative': '#E24B4A', 'neutral': '#888780', 'positive': '#1D9E75'}
AIRLINE_COLOR = '#185FA5'

fig = plt.figure(figsize=(18, 20))
fig.patch.set_facecolor('#F8F7F4')
gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Plot 1: Sentiment distribution (bar) ────────────────────
ax1 = fig.add_subplot(gs[0, 0])
counts = df['airline_sentiment'].value_counts()
bars   = ax1.bar(counts.index, counts.values,
                 color=[PALETTE[s] for s in counts.index],
                 edgecolor='white', linewidth=1.5, width=0.6)
for bar, val in zip(bars, counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
             f'{val:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax1.set_title('Sentiment distribution', fontsize=13, fontweight='bold', pad=10)
ax1.set_ylabel('Tweet count')
ax1.set_facecolor('#F8F7F4')
ax1.spines[['top','right']].set_visible(False)

# ── Plot 2: Sentiment distribution (pie) ────────────────────
ax2 = fig.add_subplot(gs[0, 1])
wedges, texts, autotexts = ax2.pie(
    counts.values, labels=counts.index,
    colors=[PALETTE[s] for s in counts.index],
    autopct='%1.1f%%', startangle=140,
    wedgeprops={'edgecolor': 'white', 'linewidth': 2})
for at in autotexts:
    at.set_fontsize(10)
ax2.set_title('Sentiment share (%)', fontsize=13, fontweight='bold', pad=10)

# ── Plot 3: Tweets per airline ───────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
airline_counts = df['airline'].value_counts()
ax3.barh(airline_counts.index, airline_counts.values,
         color=AIRLINE_COLOR, edgecolor='white', linewidth=1.2)
ax3.set_title('Tweets per airline', fontsize=13, fontweight='bold', pad=10)
ax3.set_xlabel('Tweet count')
ax3.set_facecolor('#F8F7F4')
ax3.spines[['top','right']].set_visible(False)

# ── Plot 4: Sentiment per airline (stacked bar) ──────────────
ax4 = fig.add_subplot(gs[1, :2])
airline_sent = (df.groupby(['airline', 'airline_sentiment'])
                  .size().unstack(fill_value=0))
airline_sent_pct = airline_sent.div(airline_sent.sum(axis=1), axis=0) * 100
sentiment_order = ['negative', 'neutral', 'positive']
airline_sent_pct = airline_sent_pct[[s for s in sentiment_order if s in airline_sent_pct.columns]]
airline_sent_pct.plot(kind='bar', stacked=True, ax=ax4,
                      color=[PALETTE[s] for s in airline_sent_pct.columns],
                      edgecolor='white', linewidth=0.8, width=0.65)
ax4.set_title('Sentiment breakdown by airline (%)', fontsize=13, fontweight='bold', pad=10)
ax4.set_ylabel('Percentage')
ax4.set_xlabel('')
ax4.tick_params(axis='x', rotation=30)
ax4.set_facecolor('#F8F7F4')
ax4.spines[['top','right']].set_visible(False)
ax4.legend(loc='upper right', fontsize=9)

# ── Plot 5: Tweet length distribution ───────────────────────
ax5 = fig.add_subplot(gs[1, 2])
for sent, color in PALETTE.items():
    subset = df[df['airline_sentiment'] == sent]['word_count']
    ax5.hist(subset, bins=30, alpha=0.65, color=color, label=sent, edgecolor='white')
ax5.set_title('Word count distribution', fontsize=13, fontweight='bold', pad=10)
ax5.set_xlabel('Words per tweet')
ax5.set_ylabel('Frequency')
ax5.legend(fontsize=9)
ax5.set_facecolor('#F8F7F4')
ax5.spines[['top','right']].set_visible(False)

# ── Plot 6: Hourly tweet volume ──────────────────────────────
ax6 = fig.add_subplot(gs[2, :2])
hourly = df.groupby(['hour', 'airline_sentiment']).size().unstack(fill_value=0)
for sent, color in PALETTE.items():
    if sent in hourly.columns:
        ax6.plot(hourly.index, hourly[sent], color=color,
                 label=sent, linewidth=2.2, marker='o', markersize=4)
ax6.set_title('Tweet volume by hour of day', fontsize=13, fontweight='bold', pad=10)
ax6.set_xlabel('Hour (UTC)')
ax6.set_ylabel('Tweet count')
ax6.set_xticks(range(0, 24, 2))
ax6.legend(fontsize=9)
ax6.set_facecolor('#F8F7F4')
ax6.spines[['top','right']].set_visible(False)

# ── Plot 7: Top negative reasons ────────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
neg_reasons = df[df['airline_sentiment'] == 'negative']['negativereason'].value_counts().head(8)
ax7.barh(neg_reasons.index[::-1], neg_reasons.values[::-1],
         color='#E24B4A', alpha=0.8, edgecolor='white', linewidth=1)
ax7.set_title('Top negative reasons', fontsize=13, fontweight='bold', pad=10)
ax7.set_xlabel('Count')
ax7.set_facecolor('#F8F7F4')
ax7.spines[['top','right']].set_visible(False)
ax7.tick_params(axis='y', labelsize=8)

# ── Plot 8 & 9: Word clouds ──────────────────────────────────
if HAS_WORDCLOUD:
    for idx, (sent, color_hex) in enumerate(
            [('positive', '#1D9E75'), ('negative', '#E24B4A')]):
        ax = fig.add_subplot(gs[3, idx])
        text_blob = ' '.join(df[df['airline_sentiment'] == sent]['clean_text'])
        wc = WordCloud(width=500, height=300, background_color='#F8F7F4',
                       colormap='Greens' if sent == 'positive' else 'Reds',
                       max_words=80, collocations=False).generate(text_blob)
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(f'Common words — {sent}', fontsize=13, fontweight='bold', pad=10)
else:
    # Fallback: top words bar chart
    for idx, sent in enumerate(['positive', 'negative']):
        ax = fig.add_subplot(gs[3, idx])
        text_blob = ' '.join(df[df['airline_sentiment'] == sent]['clean_text'])
        top_words = Counter(text_blob.split()).most_common(12)
        words, freqs = zip(*top_words)
        color = '#1D9E75' if sent == 'positive' else '#E24B4A'
        ax.barh(words[::-1], freqs[::-1], color=color, alpha=0.8)
        ax.set_title(f'Top words — {sent}', fontsize=13, fontweight='bold', pad=10)
        ax.set_facecolor('#F8F7F4')
        ax.spines[['top','right']].set_visible(False)

# ── Plot 10: Confidence score distribution ───────────────────
ax10 = fig.add_subplot(gs[3, 2])
for sent, color in PALETTE.items():
    subset = df[df['airline_sentiment'] == sent]['airline_sentiment_confidence']
    ax10.hist(subset, bins=20, alpha=0.65, color=color, label=sent, edgecolor='white')
ax10.set_title('Labeling confidence scores', fontsize=13, fontweight='bold', pad=10)
ax10.set_xlabel('Confidence (0–1)')
ax10.set_ylabel('Frequency')
ax10.legend(fontsize=9)
ax10.set_facecolor('#F8F7F4')
ax10.spines[['top','right']].set_visible(False)

plt.suptitle('Twitter US Airline Sentiment — EDA Dashboard',
             fontsize=16, fontweight='bold', y=1.01)

plt.savefig('eda_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#F8F7F4')
print("\n✓ EDA dashboard saved  →  eda_dashboard.png")

# ============================================================
# 7. SAVE CLEANED DATA
# ============================================================
df.to_csv('tweets_cleaned.csv', index=False)
print(f"✓ Cleaned dataset saved  →  tweets_cleaned.csv  ({len(df):,} rows)")

# ============================================================
# 8. QUICK SUMMARY
# ============================================================
print("\n── Final cleaned dataset info ──────────────────────────")
print(df[['clean_text', 'airline_sentiment', 'airline',
          'word_count', 'hour']].describe(include='all').T)

print("\n✅ Phase 2 complete! You are ready for Phase 3 — Feature Engineering & ML Modelling.")
print("   Next file to run: phase3_modelling.py")
