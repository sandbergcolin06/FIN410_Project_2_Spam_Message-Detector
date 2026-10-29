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
import sys

# force terminal to print special characters
sys.stdout.reconfigure(encoding='utf-8')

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

# Define linear svm model name and object
name = "Linear SVM"
model = LinearSVC(class_weight='balanced', random_state=42)


pipe = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)),
        ('clf', model)
    ])
    
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
    
print(f"=== {name} ===")
print(classification_report(y_test, y_pred, target_names=['Ham (0)', 'Spam (1)'], digits=4))
results_df = pd.DataFrame({
'text': X_test,
'true_label': y_test,
'pred_label': y_pred  # Make sure 'preds' holds your Linear SVM predictions
})

with pd.ExcelWriter('Linear_SVM_errors.xlsx', engine='openpyxl') as writer: 


# 1. View the 8 False Positives (Actual Ham=0, Predicted Spam=1)
    false_positives = results_df[(results_df['true_label'] == 0) & (results_df['pred_label'] == 1)]
    false_positives.to_excel(writer, sheet_name=f'{name}-False Positives', index=False)
    print("=== FALSE POSITIVES (Ham flagged as Spam) ===")
#print(false_positives)
    for msg in false_positives['text']:
        print(f"- {msg}\n")

# 2. View the 13 False Negatives (Actual Spam=1, Predicted Ham=0)
    false_negatives = results_df[(results_df['true_label'] == 1) & (results_df['pred_label'] == 0)]
    false_negatives.to_excel(writer, sheet_name=f'{name}-False Negatives', index=False)
    print("=== FALSE NEGATIVES (Spam that slipped through) ===")
#print(false_negatives)
    for msg in false_negatives['text']: # Print first 5
        print(f"- {msg}\n")
    


# 5. Plot Confusion Matrix for the best model (e.g., Linear SVM)
svm_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)),
    ('clf', LinearSVC(class_weight='balanced', random_state=42))
])
svm_pipeline.fit(X_train, y_train)

#ConfusionMatrixDisplay.from_estimator(
#    svm_pipeline, X_test, y_test, display_labels=['Ham', 'Spam'], cmap='Blues'
#)
#plt.title("Linear SVM Confusion Matrix")
#plt.show()

# export model to .pkl file

import joblib

joblib.dump(svm_pipeline, 'spam_detector_model.pkl')
print("Model successfully saved to 'spam_detector_model.pkl'!")




