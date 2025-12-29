from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import joblib
import os
import gc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, recall_score, precision_score, f1_score, accuracy_score
from ml.preprocessing import clean_text
from ml.feature_engineering import tfidf_vectorizer
from ml.models import get_model

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
MODEL_FOLDER = "models"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# =========================
# HOME PAGE (Step 1: Upload)
# =========================
@app.route("/", methods=["GET"])
def home():
    return render_template("home.html")


# =========================
# UPLOAD (Step 1 -> Step 2)
# =========================
@app.route("/upload", methods=["POST"])
def upload():
    try:
        file = request.files["file"]
        if not file:
            return render_template("home.html", error="No file selected")
            
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        df = pd.read_csv(filepath)
        columns = df.columns.tolist()

        return render_template(
            "preview.html",
            tables=df.head().to_html(classes="min-w-full text-sm text-left text-gray-500"),
            filename=file.filename,
            columns=columns
        )
    except Exception as e:
        return render_template("home.html", error=f"Error processing file: {str(e)}")


# =========================
# PREPARE & EDA (Step 2 -> Step 3)
# =========================
@app.route("/prepare_training", methods=["POST"])
def prepare_training():
    try:
        filename = request.form["filename"]
        text_col = request.form["text_col"]
        label_col = request.form["label_col"]

        filepath = os.path.join(UPLOAD_FOLDER, filename)
        df = pd.read_csv(filepath)
        
        # Validation
        if text_col not in df.columns or label_col not in df.columns:
             return render_template("home.html", error=f"Selected columns not found in CSV")

        # Preliminary cleaning for EDA stats
        # We don't overwrite the file yet, just calculate stats
        clean_series = df[text_col].astype(str).apply(clean_text)
        
        # EDA: Class Distribution
        class_counts = df[label_col].value_counts().to_dict()

        return render_template(
            "training.html",
            filename=filename,
            text_col=text_col,
            label_col=label_col,
            class_counts=class_counts
        )
    except Exception as e:
         return render_template("home.html", error=f"Error in data preparation: {str(e)}")


# =========================
# TRAIN MODEL (Step 4: Result)
# =========================
@app.route("/train", methods=["POST"])
def train():
    try:
        filename = request.form["filename"]
        text_col = request.form["text_col"]
        label_col = request.form["label_col"]
        model_name = request.form["model"]
        max_features = int(request.form["max_features"])

        filepath = os.path.join(UPLOAD_FOLDER, filename)
        if not os.path.exists(filepath):
            return redirect(url_for('home'))

        df = pd.read_csv(filepath)
        df[text_col] = df[text_col].astype(str).apply(clean_text)

        texts = df[text_col]
        labels = df[label_col]

        # Use LabelEncoder for robust handling of string labels (required for XGBoost)
        le = LabelEncoder()
        y = le.fit_transform(labels)
        labels_map = {index: label for index, label in enumerate(le.classes_)}

        vectorizer = tfidf_vectorizer(max_features)
        model = get_model(model_name)

        X = vectorizer.fit_transform(texts)
        
        # Memory cleanup
        del df
        gc.collect()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        # Map back to original strings for the report using target_names
        report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
        report_text = classification_report(y_test, y_pred, target_names=le.classes_)
        
        # Weighted Recall
        recall = recall_score(y_test, y_pred, average='weighted')
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        # Save model, vectorizer AND label encoder with unique name
        model_filename = f"model_{model_name}.pkl"
        joblib.dump((model, vectorizer, le), f"{MODEL_FOLDER}/{model_filename}")

        return render_template(
            "result.html", 
            report=report, 
            report_text=report_text,
            recall=round(recall, 4),
            accuracy=round(accuracy, 4),
            precision=round(precision, 4),
            f1=round(f1, 4),
            model_name=model_filename
        )
    except Exception as e:
        return render_template("home.html", error=f"Training Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
