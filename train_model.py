import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# Step 1: Load Dataset
# ==========================================
# We use standard Diabetes Dataset (Pima Indians Diabetes)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]
df = pd.read_csv(url, names=columns)

print("--- Dataset Head ---")
print(df.head())

# ==========================================
# Step 2: Data Cleaning & Preprocessing
# ==========================================
# Zero values in Glucose, BloodPressure, BMI are missing values practically
invalid_zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in invalid_zero_cols:
    df[col] = df[col].replace(0, df[col].median())

# Separate features (X) and target (y)
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

# Save column names for Streamlit app
joblib.dump(list(X.columns), "columns.pkl")

# ==========================================
# Step 3: Feature Selection & Scaling
# ==========================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save Scaler object
joblib.dump(scaler, "scaler.pkl")

# ==========================================
# Step 4: Train-Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42
)

# ==========================================
# Step 5: Model Training
# ==========================================
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save Model
joblib.dump(model, "diabetes_model.pkl")
print("\nModel & Preprocessing objects saved successfully!")

# ==========================================
# Step 6: Model Evaluation
# ==========================================
y_pred = model.predict(X_test)

print("\n--- Evaluation Metrics ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))