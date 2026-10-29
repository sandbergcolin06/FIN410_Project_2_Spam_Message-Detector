import html
import re
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

# Define the exact preprocessor function used when training/saving the model
def smart_spam_preprocessor(text):
    text = html.unescape(str(text))
    text = re.sub(r'\b0[789]\d{8,9}\b|\b0[789]\d{2,3}[\s-]?\d{3}[\s-]?\d{3,4}', ' uk_phone_token ', text)
    text = re.sub(r'\b[678]\d{4}\b', ' shortcode_token ', text)
    text = re.sub(r'[£$]\s?\d+(?:\.\d{1,2})?|\b\d{1,3}\s?p(?:pm|pw|/min|/msg)?\b', ' money_token ', text, flags=re.IGNORECASE)
    text = re.sub(r'(?:https?://|www\.|wap\.)\s?\S+|\b\S+\.(?:com|co\.uk|net|org|tv|biz)\b', ' url_token ', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

app = FastAPI(title="SMS Spam Detector API")

# Load the trained pipeline
model = joblib.load("spam_detector_model.pkl")

class MessagePayload(BaseModel):
    text: str

@app.get("/")
def health_check():
    return {"status": "online", "message": "Send POST requests to /predict"}

@app.post("/predict")
def predict_sms(payload: MessagePayload):
    # The pipeline already runs smart_spam_preprocessor internally if saved with it,
    # or runs it here if your pipeline only saved a standard TfidfVectorizer:
    prediction = int(model.predict([payload.text])[0])
    return {
        "is_spam": prediction,
        "label": "SPAM" if prediction == 1 else "HAM"
    }