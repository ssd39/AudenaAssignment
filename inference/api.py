import os
import json
import joblib
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()

selection_path = os.getenv("MODEL_SELECTION_PATH", "training/model_selection.json")

# loaded at startup
vectorizer = None
models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


app = FastAPI(title="Intent & Outcome Classifier", lifespan=lifespan)


class PredictRequest(BaseModel):
    transcript: str
    call_duration_sec: int = 0
    language: str = "en"


class PredictResponse(BaseModel):
    intent: str
    urgency: str
    conversation_outcome: str
    human_followup_needed: bool


def load_models():
    global vectorizer, models

    if not os.path.exists(selection_path):
        raise FileNotFoundError(f"Model selection file not found: {selection_path}")

    with open(selection_path) as f:
        selection = json.load(f)

    vec_path = selection.get("_vectorizer_path", "models/tfidf_vectorizer.joblib")
    vectorizer = joblib.load(vec_path)

    label_keys = [k for k in selection if not k.startswith("_")]
    for label_name in label_keys:
        model_path = selection[label_name]["model_path"]
        models[label_name] = joblib.load(model_path)

    print(f"Loaded vectorizer from {vec_path}")
    print(f"Loaded models for: {list(models.keys())}")


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if vectorizer is None or not models:
        raise HTTPException(status_code=503, detail="Models not loaded yet")

    text_vector = vectorizer.transform([req.transcript])

    intent = models["intent"].predict(text_vector)[0]
    urgency = models["urgency"].predict(text_vector)[0]
    outcome = models["conversation_outcome"].predict(text_vector)[0]
    human_raw = models["human_followup_needed"].predict(text_vector)[0]

    # convert string "True"/"False" back to bool
    human_needed = str(human_raw).lower() in ("true", "1", "yes")

    return PredictResponse(
        intent=intent,
        urgency=urgency,
        conversation_outcome=outcome,
        human_followup_needed=human_needed,
    )


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(models)}