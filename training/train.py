import os
import json
import pandas as pd
import numpy as np
import joblib
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

load_dotenv()

labeled_data_path = os.getenv("LABELED_DATA_PATH", "data_pipeline/labeled_data.csv")
models_dir = os.getenv("MODELS_DIR", "models")
selection_path = os.getenv("MODEL_SELECTION_PATH", "training/model_selection.json")

# the four label columns we train separate models for
label_columns = ["intent", "urgency", "conversation_outcome", "human_followup_needed"]


def load_data():
    df = pd.read_csv(labeled_data_path)
    # ensure boolean column is string for classification
    df["human_followup_needed"] = df["human_followup_needed"].astype(str)
    return df


def build_tfidf(train_texts, test_texts):
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
    )
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    return vectorizer, x_train, x_test


def train_and_evaluate(x_train, y_train, x_test, y_test, label_name):
    """Train SVM and LogReg, evaluate both, return results dict."""
    models = {
        "svm": LinearSVC(max_iter=5000, class_weight="balanced"),
        "logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs"),
    }

    results = {}
    for model_name, clf in models.items():
        clf.fit(x_train, y_train)
        preds = clf.predict(x_test)

        unique_labels = sorted(y_test.unique())
        is_binary = len(unique_labels) <= 2
        avg_method = "binary" if is_binary else "weighted"
        pos_label = unique_labels[1] if is_binary else None

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average=avg_method, pos_label=pos_label, zero_division=0)
        rec = recall_score(y_test, preds, average=avg_method, pos_label=pos_label, zero_division=0)
        f1 = f1_score(y_test, preds, average=avg_method, pos_label=pos_label, zero_division=0)

        report = classification_report(y_test, preds, zero_division=0)
        cm = confusion_matrix(y_test, preds, labels=unique_labels)

        results[model_name] = {
            "classifier": clf,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "report": report,
            "confusion_matrix": cm,
            "predictions": preds,
        }

    return results


def find_failure_examples(y_test, preds, texts, n=5):
    """Return a few misclassified examples."""
    failures = []
    for i in range(len(y_test)):
        if y_test.iloc[i] != preds[i]:
            failures.append({
                "text": texts.iloc[i],
                "true_label": y_test.iloc[i],
                "predicted": preds[i],
            })
            if len(failures) >= n:
                break
    return failures


def run_training():
    df = load_data()
    os.makedirs(models_dir, exist_ok=True)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    train_texts = train_df["utterance"].fillna("")
    test_texts = test_df["utterance"].fillna("")

    vectorizer, x_train, x_test = build_tfidf(train_texts, test_texts)

    # save the shared vectorizer
    vec_path = os.path.join(models_dir, "tfidf_vectorizer.joblib")
    joblib.dump(vectorizer, vec_path)
    print(f"TF-IDF vectorizer saved to {vec_path}")

    model_selection = {}
    full_report = {}

    for label_col in label_columns:
        print(f"\n{'='*60}")
        print(f"Training models for: {label_col}")
        print(f"{'='*60}")

        y_train = train_df[label_col].fillna("unknown")
        y_test = test_df[label_col].fillna("unknown")

        n_classes = y_train.nunique()
        print(f"  Classes ({n_classes}): {sorted(y_train.unique())}")

        results = train_and_evaluate(x_train, y_train, x_test, y_test, label_col)

        best_model_name = None
        best_f1 = -1

        for model_name, res in results.items():
            print(f"\n  --- {model_name.upper()} ---")
            print(f"  Accuracy:  {res['accuracy']:.4f}")
            print(f"  Precision: {res['precision']:.4f}")
            print(f"  Recall:    {res['recall']:.4f}")
            print(f"  F1 Score:  {res['f1']:.4f}")
            print(f"\n  Classification Report:\n{res['report']}")

            # show failure examples
            failures = find_failure_examples(y_test, res["predictions"], test_texts)
            if failures:
                print(f"  Sample misclassifications ({model_name}):")
                for fail in failures:
                    print(f"    Text: \"{fail['text'][:80]}...\"")
                    print(f"    True: {fail['true_label']}  |  Predicted: {fail['predicted']}")

            # save model
            model_path = os.path.join(models_dir, f"{label_col}_{model_name}.joblib")
            joblib.dump(res["classifier"], model_path)

            if res["f1"] > best_f1:
                best_f1 = res["f1"]
                best_model_name = model_name

        best_path = os.path.join(models_dir, f"{label_col}_{best_model_name}.joblib")
        model_selection[label_col] = {
            "best_model": best_model_name,
            "model_path": best_path,
            "f1_score": round(best_f1, 4),
        }

        print(f"\n  >> Best model for '{label_col}': {best_model_name} (F1={best_f1:.4f})")

    # also store vectorizer path in selection
    model_selection["_vectorizer_path"] = vec_path

    os.makedirs(os.path.dirname(selection_path), exist_ok=True)
    with open(selection_path, "w") as f:
        json.dump(model_selection, f, indent=2)
    print(f"\nModel selection saved to {selection_path}")


if __name__ == "__main__":
    run_training()