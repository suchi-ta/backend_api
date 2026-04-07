from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import joblib
import pandas as pd
import numpy as np

app = FastAPI(
    title="Student Performance Prediction API",
    description="Predicts student exam score and performance category from daily habits.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://career-guidance-genk.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

reg_model = joblib.load("regression_pipeline.pkl")      # Linear Regression  — 1000 records
clf_model = joblib.load("classification_pipeline.pkl")  # Random Forest      — 5000 records

LABELS = {0: "Poor", 1: "Average", 2: "Good"}

class StudentInput(BaseModel):
    age:                           int   = Field(..., ge=10, le=100, example=20)
    gender:                        str   = Field(..., example="Male")        # "Male" | "Female"
    study_hours_per_day:           float = Field(..., ge=0,  le=24,  example=4.0)
    social_media_hours:            float = Field(..., ge=0,  le=24,  example=2.5)
    netflix_hours:                 float = Field(..., ge=0,  le=24,  example=1.5)
    part_time_job:                 str   = Field(..., example="No")          # "Yes" | "No"
    attendance_percentage:         float = Field(..., ge=0,  le=100, example=80.0)
    sleep_hours:                   float = Field(..., ge=0,  le=24,  example=7.0)
    diet_quality:                  str   = Field(..., example="Good")        # "Poor" | "Fair" | "Good"
    exercise_frequency:            int   = Field(..., ge=0,  le=7,   example=3)
    parental_education_level:      str   = Field(..., example="Bachelor")    # "High School" | "Bachelor" | "Master"
    internet_quality:              str   = Field(..., example="Good")        # "Poor" | "Average" | "Good"
    mental_health_rating:          int   = Field(..., ge=1,  le=10,  example=7)
    extracurricular_participation: str   = Field(..., example="Yes")         # "Yes" | "No"


def generate_tips(d: dict, category: int) -> List[str]:
    tips = []
    if d["study_hours_per_day"] < 3:
        tips.append("Increase daily study hours to at least 3-4 hours — it is the strongest predictor of performance.")
    if d["attendance_percentage"] < 75:
        tips.append("Attendance is below 75%. Regular attendance significantly improves understanding and marks.")
    if d["sleep_hours"] < 6:
        tips.append("Sleeping less than 6 hours impairs memory consolidation and concentration.")
    if d["social_media_hours"] + d["netflix_hours"] > 4:
        tips.append("Over 4 hours daily on screens. Reducing entertainment time improves focus and study quality.")
    if d["mental_health_rating"] <= 4:
        tips.append("Mental health rating is low. Speaking to a counsellor can significantly help academic performance.")
    if d["exercise_frequency"] < 2:
        tips.append("Exercise at least 2-3 times per week to improve focus and reduce stress.")
    if d["diet_quality"] == "Poor":
        tips.append("Better diet quality improves energy levels and cognitive function during study sessions.")
    if not tips:
        tips.append("Great habits! Keep it up." if category == 2 else "Consistent improvement in study hours and attendance can push your score higher.")
    return tips


@app.get("/")
def root():
    return {"status": "ok", "message": "Student Performance Prediction API is running."}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: StudentInput):
    df = pd.DataFrame([data.model_dump()])

    score    = float(np.clip(reg_model.predict(df)[0], 0, 100))
    category = int(clf_model.predict(df)[0])
    probs    = clf_model.predict_proba(df)[0]
    confidence = {LABELS[i]: round(float(p), 4) for i, p in enumerate(probs)}

    return {
        "predicted_score":      round(score, 2),
        "performance_category": category,
        "category_label":       LABELS[category],
        "confidence_scores":    confidence,
        "tips":                 generate_tips(data.model_dump(), category),
    }
