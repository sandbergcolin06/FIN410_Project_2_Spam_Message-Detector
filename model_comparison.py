## working gemini code that needs to be edited further

import html
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# 1. Load Data (Adjust column names to match your CSV)
df = pd.read_csv('spam_clean.csv') # Assuming columns: ['label', 'text']
df = df.dropna(subset=['Spam?', 'Text'])

# 2. Clean HTML artifacts & encode labels
df['text_clean'] = df['Text'].apply(lambda x: html.unescape(str(x)))
df['target'] = df['Spam?'].map({'ham': 0, 'spam': 1})

X = df['text_clean']
y = df['target']

# 3. Stratified Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 4. Define Models inside Pipelines (Prevents Data Leakage)
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000),
    "Linear SVM": LinearSVC(class_weight='balanced', random_state=42)
}

for name, model in models.items():
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)),
        ('clf', model)
    ])
    
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    
    print(f"=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=['Ham (0)', 'Spam (1)'], digits=4))

# 5. Plot Confusion Matrix for the best model (e.g., Linear SVM)
best_pipe = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)),
    ('clf', LinearSVC(class_weight='balanced', random_state=42))
])
best_pipe.fit(X_train, y_train)

ConfusionMatrixDisplay.from_estimator(
    best_pipe, X_test, y_test, display_labels=['Ham', 'Spam'], cmap='Blues'
)
plt.title("Linear SVM Confusion Matrix")
plt.show()