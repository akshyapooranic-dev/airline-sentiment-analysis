import streamlit as st
import pandas as pd
import numpy as np
import re
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Airline Sentiment Analyzer",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(90deg, #185FA5, #1D9E75);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle { color: #888780; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: #f8f7f4; border-radius: 12px;
        padding: 1rem 1.2rem; border-left: 4px solid #185FA5;
        margin-bottom: 0.5rem;
    }
    .sentiment-positive {
        background: #e1f5ee; border-left: 4px solid #1D9E75;
        border-radius: 12px; padding: 1.2rem; font-size: 1.1rem;
    }
    .sentiment-negative {
        background: #fcebeb; border-left: 4px solid #E24B4A;
        border-radius: 12px; padding: 1.2rem; font-size: 1.1rem;
    }
    .sentiment-neutral {
        background: #f1efe8; border-left: 4px solid #888780;
        border-radius: 12px; padding: 1.2rem; font-size: 1.1rem;
    }
    .stButton > button {
        background: #185FA5; color: white;
        border-radius: 8px; border: none;
        padding: 0.5rem 2rem; font-weight: 600;
        font-size: 1rem;
    }
    .stButton > button:hover { background: #0c447c; }
</style>
""", unsafe_allow_html=True)

# ── Load & cache data ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('tweets_cleaned.csv')
    df = df.dropna(subset=['clean_text', 'airline_sentiment'])
    df = df[df['clean_text'].str.strip() != '']
    df['tweet_created'] = pd.to_datetime(df['tweet_created'], utc=True)
    return df

# ── Train & cache all models ──────────────────────────────────
@st.cache_resource
def train_models(df):
    le = LabelEncoder()
    df['label'] = le.fit_transform(df['airline_sentiment'])
    X, y = df['clean_text'], df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model_defs = {
        'Linear SVM': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)),
            ('clf',   LinearSVC(class_weight='balanced', max_iter=2000, random_state=42))
        ]),
        'Logistic Regression': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)),
            ('clf',   LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
        ]),
        'Naive Bayes': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)),
            ('clf',   MultinomialNB(alpha=0.1))
        ]),
        'Random Forest': Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2), sublinear_tf=True)),
            ('clf',   RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                              random_state=42, n_jobs=-1))
        ]),
    }

    results = {}
    for name, pipeline in model_defs.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        results[name] = {
            'pipeline':    pipeline,
            'accuracy':    round(accuracy_score(y_test, y_pred) * 100, 2),
            'f1_weighted': round(f1_score(y_test, y_pred, average='weighted') * 100, 2),
            'f1_macro':    round(f1_score(y_test, y_pred, average='macro') * 100, 2),
            'y_pred':      y_pred,
            'y_test':      y_test,
            'report':      classification_report(y_test, y_pred,
                               target_names=le.classes_, output_dict=True),
            'cm':          confusion_matrix(y_test, y_pred),
        }
    return results, le, X_test, y_test

# ── Text cleaning ─────────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    stop = {'i','me','my','we','our','you','your','he','she','it','is','are',
            'was','were','be','been','have','has','had','do','does','did',
            'will','would','could','should','a','an','the','and','but','or',
            'at','by','in','of','on','to','as','rt','amp'}
    return ' '.join([w for w in text.split() if w not in stop and len(w) > 2])

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
st.sidebar.markdown("## ✈️ Airline Sentiment")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "🔮 Live Predictor",
    "📊 EDA Dashboard",
    "🤖 Model Results",
    "📋 About Project"
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** Twitter US Airline Sentiment")
st.sidebar.markdown("**Rows:** 14,627 tweets")
st.sidebar.markdown("**Classes:** Positive · Neutral · Negative")
st.sidebar.markdown("---")
st.sidebar.caption("Built with Python · scikit-learn · Streamlit")

# ─────────────────────────────────────────────────────────────
# LOAD DATA + TRAIN
# ─────────────────────────────────────────────────────────────
with st.spinner("Loading data and training models... (first run only)"):
    df = load_data()
    results, le, X_test, y_test = train_models(df)

best_model_name = max(results, key=lambda k: results[k]['f1_weighted'])

PALETTE = {'negative': '#E24B4A', 'neutral': '#888780', 'positive': '#1D9E75'}

# ═════════════════════════════════════════════════════════════
# PAGE 1 — LIVE PREDICTOR
# ═════════════════════════════════════════════════════════════
if page == "🔮 Live Predictor":
    st.markdown('<p class="main-title">✈️ Live Sentiment Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Type any airline-related tweet or review and get instant sentiment prediction</p>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        user_input = st.text_area(
            "Enter a tweet or review:",
            placeholder="e.g. The crew was amazing and flight was on time!",
            height=120
        )

        model_choice = st.selectbox("Choose model:", list(results.keys()),
                                     index=list(results.keys()).index(best_model_name))

        predict_btn = st.button("🔍 Analyze Sentiment")

    with col2:
        st.markdown("#### Try these examples:")
        examples = [
            "Flight was delayed 3 hours with no explanation!",
            "Crew was so friendly and helpful, loved it!",
            "The flight was okay, nothing special.",
            "Lost my luggage and customer service is terrible.",
            "Smooth boarding process, comfortable seats!",
        ]
        for ex in examples:
            if st.button(ex[:45] + "...", key=ex):
                user_input = ex
                predict_btn = True

    if predict_btn and user_input.strip():
        cleaned = clean_text(user_input)
        pipeline = results[model_choice]['pipeline']
        pred_label = pipeline.predict([cleaned])[0]
        pred_class = le.inverse_transform([pred_label])[0]

        emoji_map = {'positive': '😊', 'negative': '😠', 'neutral': '😐'}
        color_map  = {'positive': 'sentiment-positive',
                      'negative': 'sentiment-negative',
                      'neutral':  'sentiment-neutral'}
        label_map  = {'positive': '✅ Positive', 'negative': '❌ Negative', 'neutral': '➖ Neutral'}

        st.markdown("---")
        st.markdown("#### Result")
        st.markdown(
            f'<div class="{color_map[pred_class]}">'
            f'<strong>{emoji_map[pred_class]} Sentiment: {label_map[pred_class]}</strong><br>'
            f'<small>Model used: {model_choice}</small>'
            f'</div>',
            unsafe_allow_html=True
        )

        # Word contribution (top words)
        st.markdown("#### Words detected")
        words = cleaned.split()
        if words:
            st.markdown("Key words from your input: " +
                        " · ".join([f"`{w}`" for w in words[:10]]))

    elif predict_btn:
        st.warning("Please enter some text first!")

    # ── Batch prediction ──────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📂 Batch Prediction (upload CSV)")
    uploaded = st.file_uploader("Upload a CSV with a 'text' column", type=['csv'])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        if 'text' in batch_df.columns:
            with st.spinner("Predicting..."):
                batch_df['cleaned']   = batch_df['text'].apply(clean_text)
                batch_df['sentiment'] = le.inverse_transform(
                    results[best_model_name]['pipeline'].predict(batch_df['cleaned']))
            st.success(f"Done! Predicted {len(batch_df)} rows.")
            st.dataframe(batch_df[['text', 'sentiment']].head(20))
            csv = batch_df[['text', 'sentiment']].to_csv(index=False)
            st.download_button("⬇️ Download results", csv,
                               "predictions.csv", "text/csv")
        else:
            st.error("CSV must have a 'text' column.")

# ═════════════════════════════════════════════════════════════
# PAGE 2 — EDA DASHBOARD
# ═════════════════════════════════════════════════════════════
elif page == "📊 EDA Dashboard":
    st.markdown('<p class="main-title">📊 Exploratory Data Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Visual insights from 14,627 airline tweets</p>', unsafe_allow_html=True)

    # ── Top metrics ───────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total tweets",   f"{len(df):,}")
    c2.metric("Negative",       f"{(df['airline_sentiment']=='negative').sum():,}", "63%")
    c3.metric("Neutral",        f"{(df['airline_sentiment']=='neutral').sum():,}",  "21%")
    c4.metric("Positive",       f"{(df['airline_sentiment']=='positive').sum():,}", "16%")

    st.markdown("---")

    # ── Row 1 ─────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        counts = df['airline_sentiment'].value_counts().reset_index()
        counts.columns = ['sentiment', 'count']
        fig = px.bar(counts, x='sentiment', y='count',
                     color='sentiment',
                     color_discrete_map=PALETTE,
                     title='Sentiment distribution',
                     text='count')
        fig.update_traces(textposition='outside')
        fig.update_layout(showlegend=False, plot_bgcolor='#f8f7f4',
                          paper_bgcolor='#f8f7f4')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.pie(counts, names='sentiment', values='count',
                      color='sentiment',
                      color_discrete_map=PALETTE,
                      title='Sentiment share (%)',
                      hole=0.4)
        fig2.update_layout(paper_bgcolor='#f8f7f4')
        st.plotly_chart(fig2, use_container_width=True)

    # ── Row 2 ─────────────────────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        airline_sent = (df.groupby(['airline', 'airline_sentiment'])
                          .size().reset_index(name='count'))
        fig3 = px.bar(airline_sent, x='airline', y='count',
                      color='airline_sentiment',
                      color_discrete_map=PALETTE,
                      title='Sentiment by airline',
                      barmode='stack')
        fig3.update_layout(plot_bgcolor='#f8f7f4', paper_bgcolor='#f8f7f4')
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        fig4 = px.box(df, x='airline_sentiment', y='word_count',
                      color='airline_sentiment',
                      color_discrete_map=PALETTE,
                      title='Tweet word count by sentiment')
        fig4.update_layout(showlegend=False,
                           plot_bgcolor='#f8f7f4', paper_bgcolor='#f8f7f4')
        st.plotly_chart(fig4, use_container_width=True)

    # ── Row 3 ─────────────────────────────────────────────────
    col5, col6 = st.columns(2)

    with col5:
        hourly = (df.groupby(['hour', 'airline_sentiment'])
                    .size().reset_index(name='count'))
        fig5 = px.line(hourly, x='hour', y='count',
                       color='airline_sentiment',
                       color_discrete_map=PALETTE,
                       title='Tweet volume by hour of day',
                       markers=True)
        fig5.update_layout(plot_bgcolor='#f8f7f4', paper_bgcolor='#f8f7f4')
        st.plotly_chart(fig5, use_container_width=True)

    with col6:
        neg_reasons = (df[df['airline_sentiment'] == 'negative']['negativereason']
                         .value_counts().head(8).reset_index())
        neg_reasons.columns = ['reason', 'count']
        fig6 = px.bar(neg_reasons, x='count', y='reason',
                      orientation='h', title='Top negative reasons',
                      color_discrete_sequence=['#E24B4A'])
        fig6.update_layout(plot_bgcolor='#f8f7f4', paper_bgcolor='#f8f7f4',
                           yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig6, use_container_width=True)

    # ── Top words ─────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Top words per sentiment")
    wcol1, wcol2, wcol3 = st.columns(3)
    for col, sent, color in zip(
            [wcol1, wcol2, wcol3],
            ['positive', 'neutral', 'negative'],
            ['#1D9E75', '#888780', '#E24B4A']):
        text_blob = ' '.join(df[df['airline_sentiment'] == sent]['clean_text'])
        top_words = pd.DataFrame(Counter(text_blob.split()).most_common(12),
                                 columns=['word', 'count'])
        fig_w = px.bar(top_words, x='count', y='word', orientation='h',
                       title=f'Top words — {sent}',
                       color_discrete_sequence=[color])
        fig_w.update_layout(plot_bgcolor='#f8f7f4', paper_bgcolor='#f8f7f4',
                            yaxis={'categoryorder': 'total ascending'},
                            height=350)
        col.plotly_chart(fig_w, use_container_width=True)

# ═════════════════════════════════════════════════════════════
# PAGE 3 — MODEL RESULTS
# ═════════════════════════════════════════════════════════════
elif page == "🤖 Model Results":
    st.markdown('<p class="main-title">🤖 Model Comparison</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">4 ML models trained and evaluated on 2,926 test tweets</p>', unsafe_allow_html=True)

    # ── Summary table ─────────────────────────────────────────
    results_df = pd.DataFrame([
        {'Model': n,
         'Accuracy (%)':    results[n]['accuracy'],
         'F1 Weighted (%)': results[n]['f1_weighted'],
         'F1 Macro (%)':    results[n]['f1_macro']}
        for n in results
    ]).sort_values('F1 Weighted (%)', ascending=False).reset_index(drop=True)

    st.markdown(f"#### 🏆 Best model: **{best_model_name}** (F1 = {results[best_model_name]['f1_weighted']}%)")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Metric comparison chart ────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        fig_acc = px.bar(results_df, x='Model', y='Accuracy (%)',
                         color='Model', title='Accuracy comparison',
                         text='Accuracy (%)')
        fig_acc.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_acc.update_layout(showlegend=False, plot_bgcolor='#f8f7f4',
                              paper_bgcolor='#f8f7f4', yaxis_range=[70, 82])
        col1.plotly_chart(fig_acc, use_container_width=True)

    with col2:
        melted = results_df.melt(id_vars='Model',
                                  value_vars=['Accuracy (%)', 'F1 Weighted (%)', 'F1 Macro (%)'],
                                  var_name='Metric', value_name='Score')
        fig_multi = px.bar(melted, x='Model', y='Score', color='Metric',
                           barmode='group', title='All metrics comparison')
        fig_multi.update_layout(plot_bgcolor='#f8f7f4', paper_bgcolor='#f8f7f4',
                                yaxis_range=[60, 85])
        col2.plotly_chart(fig_multi, use_container_width=True)

    # ── Per-model confusion matrix ────────────────────────────
    st.markdown("---")
    st.markdown("#### Confusion matrices")
    model_tabs = st.tabs(list(results.keys()))
    for tab, name in zip(model_tabs, results.keys()):
        with tab:
            cm = results[name]['cm']
            fig_cm = px.imshow(cm,
                               labels=dict(x='Predicted', y='Actual', color='Count'),
                               x=list(le.classes_), y=list(le.classes_),
                               text_auto=True, color_continuous_scale='Blues',
                               title=f'Confusion matrix — {name}')
            fig_cm.update_layout(paper_bgcolor='#f8f7f4', height=350)
            st.plotly_chart(fig_cm, use_container_width=True)

            # per-class report
            report = results[name]['report']
            report_df = pd.DataFrame({
                'Class':     list(le.classes_),
                'Precision': [round(report[c]['precision']*100, 1) for c in le.classes_],
                'Recall':    [round(report[c]['recall']*100, 1)    for c in le.classes_],
                'F1 Score':  [round(report[c]['f1-score']*100, 1)  for c in le.classes_],
                'Support':   [report[c]['support']                  for c in le.classes_],
            })
            st.dataframe(report_df, use_container_width=True, hide_index=True)

    # ── Top TF-IDF features ───────────────────────────────────
    st.markdown("---")
    st.markdown("#### Top predictive words (Logistic Regression)")
    try:
        lr_pipeline  = results['Logistic Regression']['pipeline']
        vectorizer   = lr_pipeline.named_steps['tfidf']
        clf          = lr_pipeline.named_steps['clf']
        feat_names   = np.array(vectorizer.get_feature_names_out())
        coef         = clf.coef_

        feat_col1, feat_col2, feat_col3 = st.columns(3)
        for col, class_idx, label, color in zip(
                [feat_col1, feat_col2, feat_col3],
                [2, 1, 0],
                ['positive', 'neutral', 'negative'],
                ['#1D9E75', '#888780', '#E24B4A']):
            top_idx   = np.argsort(coef[class_idx])[-12:]
            feat_df   = pd.DataFrame({'word': feat_names[top_idx],
                                       'weight': coef[class_idx][top_idx]})
            fig_feat  = px.bar(feat_df, x='weight', y='word', orientation='h',
                               title=f'Top words — {label}',
                               color_discrete_sequence=[color])
            fig_feat.update_layout(plot_bgcolor='#f8f7f4', paper_bgcolor='#f8f7f4',
                                   yaxis={'categoryorder': 'total ascending'}, height=380)
            col.plotly_chart(fig_feat, use_container_width=True)
    except Exception:
        st.info("Feature importance chart available for Logistic Regression only.")

# ═════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT PROJECT
# ═════════════════════════════════════════════════════════════
elif page == "📋 About Project":
    st.markdown('<p class="main-title">📋 About This Project</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
### 🎯 Project Goal
Build a machine learning model that automatically classifies the sentiment of airline-related tweets as **Positive**, **Neutral**, or **Negative**.

### 📦 Dataset
- **Source:** Twitter US Airline Sentiment (Kaggle)
- **Size:** 14,627 tweets
- **Airlines:** United, US Airways, American, Southwest, Delta, Virgin America
- **Labels:** Positive · Neutral · Negative

### 🛠️ Tech Stack
| Tool | Purpose |
|---|---|
| Python | Core language |
| pandas | Data manipulation |
| NLTK / regex | Text cleaning |
| scikit-learn | ML models + TF-IDF |
| Streamlit | Web app |
| Plotly | Interactive charts |

### 📁 Project Structure
```
sentiment_project/
├── app.py
├── phase2_cleaning_eda.py
├── phase3_modelling.py
├── tweets_cleaned.csv
└── requirements.txt
```
        """)

    with col2:
        st.markdown("""
### 🔄 Methodology

**Phase 1 — Data Collection**
Downloaded Twitter US Airline Sentiment dataset from Kaggle (14,640 tweets).

**Phase 2 — Cleaning & EDA**
- Removed @mentions, URLs, special characters
- Removed stopwords
- Explored sentiment distribution, airline breakdown, hourly patterns

**Phase 3 — Feature Engineering & Modelling**
- TF-IDF vectorization (unigrams + bigrams, 10,000 features)
- Trained 4 models: Logistic Regression, Naive Bayes, Linear SVM, Random Forest
- Handled class imbalance using balanced class weights

**Phase 4 — Dashboard**
Built this interactive Streamlit app with live prediction and visualizations.

### 📊 Best Model Results
        """)

        best = results[best_model_name]
        m1, m2, m3 = st.columns(3)
        m1.metric("Model",       best_model_name)
        m2.metric("Accuracy",    f"{best['accuracy']}%")
        m3.metric("F1 Score",    f"{best['f1_weighted']}%")

        st.markdown("""
### 🚀 Key Learnings
- Negative tweets are longer and easier to classify
- Neutral tweets are the hardest (ambiguous language)
- TF-IDF bigrams improve model performance significantly
- Class imbalance must be addressed for fair evaluation
        """)

    st.markdown("---")
    st.markdown("""
<div style='text-align:center; color:#888780; padding: 1rem'>
    Built as part of M.Sc Integrated Data Science · Phase 4 of Sentiment Analysis Project
</div>
""", unsafe_allow_html=True)
