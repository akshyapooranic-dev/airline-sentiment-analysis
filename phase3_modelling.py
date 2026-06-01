# ============================================================
#  Sentiment Analysis Project — Phase 3: Modelling
#  Dataset: Twitter US Airline Sentiment (cleaned)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection    import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model       import LogisticRegression
from sklearn.naive_bayes        import MultinomialNB
from sklearn.svm                import LinearSVC
from sklearn.ensemble           import RandomForestClassifier
from sklearn.preprocessing      import LabelEncoder
from sklearn.metrics            import (classification_report,
                                        confusion_matrix,
                                        accuracy_score,
                                        f1_score,
                                        ConfusionMatrixDisplay)
from sklearn.pipeline           import Pipeline
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# 1. LOAD CLEANED DATA
# ============================================================
print("\n" + "="*55)
print(" PHASE 3 — Feature Engineering & Model Building")
print("="*55)

df = pd.read_csv('tweets_cleaned.csv')
df = df.dropna(subset=['clean_text', 'airline_sentiment'])
df = df[df['clean_text'].str.strip() != '']

print(f"\n✓ Loaded cleaned data  →  {len(df):,} rows")

# ============================================================
# 2. ENCODE LABELS
# ============================================================
le = LabelEncoder()
df['label'] = le.fit_transform(df['airline_sentiment'])
# Classes: negative=0, neutral=1, positive=2
print(f"✓ Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

X = df['clean_text']
y = df['label']

# ============================================================
# 3. TRAIN / TEST SPLIT
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"✓ Train: {len(X_train):,}  |  Test: {len(X_test):,}  (80/20 split, stratified)")

# ============================================================
# 4. CLASS WEIGHTS (handle imbalance)
# ============================================================
class_weights = compute_class_weight(
    class_weight='balanced', classes=np.unique(y_train), y=y_train)
cw_dict = {i: w for i, w in enumerate(class_weights)}
print(f"✓ Class weights (balanced): {cw_dict}")

# ============================================================
# 5. TF-IDF VECTORIZER
# ============================================================
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),      # unigrams + bigrams
    min_df=2,
    sublinear_tf=True        # log scaling
)

# ============================================================
# 6. BUILD PIPELINES FOR 4 MODELS
# ============================================================
models = {
    'Logistic Regression': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2),
                                  min_df=2, sublinear_tf=True)),
        ('clf',   LogisticRegression(class_weight='balanced',
                                     max_iter=1000, random_state=42))
    ]),
    'Naive Bayes': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2),
                                  min_df=2, sublinear_tf=True)),
        ('clf',   MultinomialNB(alpha=0.1))
    ]),
    'Linear SVM': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1,2),
                                  min_df=2, sublinear_tf=True)),
        ('clf',   LinearSVC(class_weight='balanced',
                            max_iter=2000, random_state=42))
    ]),
    'Random Forest': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                                  min_df=2, sublinear_tf=True)),
        ('clf',   RandomForestClassifier(n_estimators=200,
                                         class_weight='balanced',
                                         random_state=42, n_jobs=-1))
    ]),
}

# ============================================================
# 7. TRAIN & EVALUATE ALL MODELS
# ============================================================
print("\n── Training & evaluating models ───────────────────────")

results = {}
for name, pipeline in models.items():
    print(f"\n  [{name}]")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='weighted')
    f1m = f1_score(y_test, y_pred, average='macro')

    results[name] = {
        'accuracy':    round(acc * 100, 2),
        'f1_weighted': round(f1  * 100, 2),
        'f1_macro':    round(f1m * 100, 2),
        'y_pred':      y_pred,
        'pipeline':    pipeline
    }
    print(f"  Accuracy   : {acc*100:.2f}%")
    print(f"  F1 (weighted): {f1*100:.2f}%")
    print(f"  F1 (macro)   : {f1m*100:.2f}%")
    print(f"  Report:\n{classification_report(y_test, y_pred, target_names=le.classes_)}")

# ============================================================
# 8. PICK BEST MODEL
# ============================================================
best_name = max(results, key=lambda k: results[k]['f1_weighted'])
best      = results[best_name]
print(f"\n🏆 Best model: {best_name}  (F1 weighted = {best['f1_weighted']}%)")

# ============================================================
# 9. VISUALIZATIONS
# ============================================================
fig = plt.figure(figsize=(18, 16))
fig.patch.set_facecolor('#F8F7F4')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.35)

COLORS = ['#E24B4A', '#888780', '#1D9E75', '#185FA5']

# ── Plot 1: Accuracy comparison ─────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
names = list(results.keys())
accs  = [results[n]['accuracy'] for n in names]
bars  = ax1.bar(names, accs, color=COLORS, edgecolor='white', linewidth=1.5, width=0.6)
for bar, val in zip(bars, accs):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax1.set_ylim([min(accs) - 5, 100])
ax1.set_title('Accuracy by model', fontsize=12, fontweight='bold')
ax1.set_ylabel('Accuracy (%)')
ax1.tick_params(axis='x', rotation=20, labelsize=8)
ax1.set_facecolor('#F8F7F4')
ax1.spines[['top','right']].set_visible(False)

# ── Plot 2: F1 weighted comparison ──────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
f1s = [results[n]['f1_weighted'] for n in names]
bars2 = ax2.bar(names, f1s, color=COLORS, edgecolor='white', linewidth=1.5, width=0.6)
for bar, val in zip(bars2, f1s):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax2.set_ylim([min(f1s) - 5, 100])
ax2.set_title('F1 score (weighted) by model', fontsize=12, fontweight='bold')
ax2.set_ylabel('F1 Score (%)')
ax2.tick_params(axis='x', rotation=20, labelsize=8)
ax2.set_facecolor('#F8F7F4')
ax2.spines[['top','right']].set_visible(False)

# ── Plot 3: Grouped metric bar chart ─────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
x    = np.arange(len(names))
w    = 0.25
acc_vals  = [results[n]['accuracy']    for n in names]
f1w_vals  = [results[n]['f1_weighted'] for n in names]
f1m_vals  = [results[n]['f1_macro']    for n in names]
ax3.bar(x - w, acc_vals,  width=w, label='Accuracy',    color='#185FA5', alpha=0.85)
ax3.bar(x,     f1w_vals,  width=w, label='F1 weighted', color='#1D9E75', alpha=0.85)
ax3.bar(x + w, f1m_vals,  width=w, label='F1 macro',    color='#EF9F27', alpha=0.85)
ax3.set_xticks(x)
ax3.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
ax3.set_title('All metrics comparison', fontsize=12, fontweight='bold')
ax3.set_ylabel('Score (%)')
ax3.legend(fontsize=8)
ax3.set_facecolor('#F8F7F4')
ax3.spines[['top','right']].set_visible(False)

# ── Plots 4–7: Confusion matrices ───────────────────────────
cm_positions = [(1,0), (1,1), (1,2), (2,0)]
for (row, col), name in zip(cm_positions, names):
    ax = fig.add_subplot(gs[row, col])
    cm = confusion_matrix(y_test, results[name]['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'Confusion matrix\n{name}', fontsize=10, fontweight='bold')
    ax.tick_params(labelsize=8)

# ── Plot 8: Per-class F1 (best model) ────────────────────────
ax8 = fig.add_subplot(gs[2, 1])
report = classification_report(
    y_test, best['y_pred'], target_names=le.classes_, output_dict=True)
classes   = list(le.classes_)
f1_scores = [report[c]['f1-score'] * 100 for c in classes]
bar_colors = ['#E24B4A', '#888780', '#1D9E75']
bars8 = ax8.bar(classes, f1_scores, color=bar_colors, edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars8, f1_scores):
    ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax8.set_ylim([0, 105])
ax8.set_title(f'Per-class F1 — {best_name}', fontsize=12, fontweight='bold')
ax8.set_ylabel('F1 Score (%)')
ax8.set_facecolor('#F8F7F4')
ax8.spines[['top','right']].set_visible(False)

# ── Plot 9: Top TF-IDF features (best model) ─────────────────
ax9 = fig.add_subplot(gs[2, 2])
try:
    vectorizer = best['pipeline'].named_steps['tfidf']
    clf        = best['pipeline'].named_steps['clf']
    feature_names = np.array(vectorizer.get_feature_names_out())

    if hasattr(clf, 'coef_'):
        coef = clf.coef_
        # For negative class (index 0)
        neg_idx = np.argsort(coef[0])[-12:]
        top_features = feature_names[neg_idx]
        top_scores   = coef[0][neg_idx]
        ax9.barh(top_features, top_scores, color='#E24B4A', alpha=0.8)
        ax9.set_title('Top features — negative class', fontsize=12, fontweight='bold')
        ax9.set_xlabel('Coefficient weight')
        ax9.tick_params(labelsize=8)
    else:
        importances  = clf.feature_importances_
        top_idx      = np.argsort(importances)[-12:]
        ax9.barh(feature_names[top_idx], importances[top_idx], color='#185FA5', alpha=0.8)
        ax9.set_title('Top features — Random Forest', fontsize=12, fontweight='bold')
        ax9.set_xlabel('Importance')
        ax9.tick_params(labelsize=8)
    ax9.set_facecolor('#F8F7F4')
    ax9.spines[['top','right']].set_visible(False)
except Exception as e:
    ax9.text(0.5, 0.5, 'Feature importance\nnot available',
             ha='center', va='center', transform=ax9.transAxes)

plt.suptitle('Phase 3 — Model Building & Evaluation Dashboard',
             fontsize=15, fontweight='bold', y=1.01)
plt.savefig('model_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#F8F7F4')
print("\n✓ Model dashboard saved  →  model_dashboard.png")

# ============================================================
# 10. SAVE RESULTS TABLE
# ============================================================
results_df = pd.DataFrame([
    {'Model': n,
     'Accuracy (%)': results[n]['accuracy'],
     'F1 Weighted (%)': results[n]['f1_weighted'],
     'F1 Macro (%)': results[n]['f1_macro']}
    for n in names
]).sort_values('F1 Weighted (%)', ascending=False)

results_df.to_csv('model_results.csv', index=False)
print("✓ Results table saved  →  model_results.csv")
print("\n── Model comparison ────────────────────────────────────")
print(results_df.to_string(index=False))

# ============================================================
# 11. PREDICTION DEMO
# ============================================================
print("\n── Live prediction demo (best model) ──────────────────")
sample_texts = [
    "The flight was absolutely amazing, crew was so helpful!",
    "My baggage got lost and no one is helping me at all.",
    "Flight delayed again. Terrible service as always.",
    "Decent flight, nothing special but ok.",
    "Love this airline, always on time and friendly staff!"
]
for text in sample_texts:
    # quick clean
    import re
    clean = re.sub(r'[^a-z\s]', '', text.lower())
    pred_label = best['pipeline'].predict([clean])[0]
    pred_class = le.inverse_transform([pred_label])[0]
    emoji = {'positive': '😊', 'negative': '😠', 'neutral': '😐'}[pred_class]
    print(f"  {emoji} [{pred_class:8s}]  \"{text}\"")

print(f"\n✅ Phase 3 complete!")
print(f"   Best model  : {best_name}")
print(f"   Accuracy    : {best['accuracy']}%")
print(f"   F1 weighted : {best['f1_weighted']}%")
print("\n   Next step   : Phase 4 — Streamlit Dashboard 🚀")
