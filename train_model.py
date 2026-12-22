import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def train_model():
    root = Path(__file__).resolve().parent

    data_path = root / "data" / "gestures.csv"
    model_path = root / "models" / "gesture_model.pkl"

    # Load dataset
    data = pd.read_csv(data_path)

    # Keep the latest 10 recordings per gesture
    trials = data[
        ["trial_id", "label"]
    ].drop_duplicates()

    trials = trials.groupby(
        "label", sort=False
    ).tail(10)

    data = data[
        data["trial_id"].isin(trials["trial_id"])
    ]

    features = [
        column for column in data.columns
        if column not in ["trial_id", "label"]
    ]

    # Split by recording rather than individual frame
    train_ids, test_ids = train_test_split(
        trials["trial_id"],
        test_size=0.3,
        random_state=42,
        stratify=trials["label"]
    )

    train = data[data["trial_id"].isin(train_ids)]
    test = data[data["trial_id"].isin(test_ids)]

    X_train = train[features]
    y_train = train["label"]

    X_test = test[features]
    y_test = test["label"]

    # Create our machine learning model
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Retrain using all selected recordings
    model.fit(data[features], data["label"])

    # Save model and feature names
    joblib.dump(
        {
            "model": model,
            "features": features
        },
        model_path
    )

    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    train_model()
