"""
Run once to generate the two .pkl files.
Usage:  python retrain.py
Needs:  student_habits_performance.csv  and  student_performance_augmented_5000.xlsx
        in the same folder as this script.
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score
import joblib

NUM     = ['age','study_hours_per_day','social_media_hours','netflix_hours',
           'attendance_percentage','sleep_hours','exercise_frequency','mental_health_rating']
ORDINAL = ['diet_quality','parental_education_level','internet_quality']
NOMINAL = ['gender','part_time_job','extracurricular_participation']
ORDCATS = [['Poor','Fair','Good'],['High School','Bachelor','Master'],['Poor','Average','Good']]

def make_preprocessor():
    return ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')),
                          ('sc',  StandardScaler())]), NUM),
        ('ord', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('enc', OrdinalEncoder(categories=ORDCATS))]), ORDINAL),
        ('nom', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('enc', OneHotEncoder(handle_unknown='ignore'))]), NOMINAL),
    ])

def label(s):
    if s < 50:   return 0  # Poor
    elif s < 75: return 1  # Average
    else:        return 2  # Good

# ── Regression on 1000-record dataset ─────────────────────────────────────────
print("Training regression pipeline...")
df = pd.read_csv("student_habits_performance.csv").drop(columns=["student_id"])
df["parental_education_level"].fillna(df["parental_education_level"].mode()[0], inplace=True)
df["perf"] = df["exam_score"].apply(label)

X  = df.drop(columns=["exam_score", "perf"])
yr = df["exam_score"]
yc = df["perf"]
Xtr, Xte, yrtr, yrte, _, _ = train_test_split(X, yr, yc, test_size=0.2, random_state=42, stratify=yc)

reg = Pipeline([("pre", make_preprocessor()), ("model", LinearRegression())])
reg.fit(Xtr, yrtr)
yp = reg.predict(Xte)
print(f"  R2={r2_score(yrte,yp):.4f}  MAE={mean_absolute_error(yrte,yp):.4f}  RMSE={mean_squared_error(yrte,yp)**0.5:.4f}")
joblib.dump(reg, "regression_pipeline.pkl")
print("  Saved regression_pipeline.pkl")

# ── Classification on 5000-record dataset ─────────────────────────────────────
print("\nTraining classification pipeline...")
df5 = pd.read_excel("student_performance_augmented_5000.xlsx").drop(columns=["student_id"])
df5["parental_education_level"].fillna(df5["parental_education_level"].mode()[0], inplace=True)
df5["perf"] = df5["exam_score"].apply(label)

X5 = df5.drop(columns=["exam_score", "perf"])
y5 = df5["perf"]
X5tr, X5te, y5tr, y5te = train_test_split(X5, y5, test_size=0.2, random_state=42, stratify=y5)

clf = Pipeline([
    ("pre",   make_preprocessor()),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
])
clf.fit(X5tr, y5tr)
print(f"  Accuracy={accuracy_score(y5te, clf.predict(X5te)):.4f}")
joblib.dump(clf, "classification_pipeline.pkl")
print("  Saved classification_pipeline.pkl")

print("\nDone. Run:  uvicorn main:app --reload --port 8000")
