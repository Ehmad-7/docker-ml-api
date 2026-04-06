"""
MLOps Assignment - Model Training Script
Trains a Random Forest Classifier on the Iris dataset
and saves the model to disk.
"""

import pickle
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def train_and_save_model():
    print("=" * 50)
    print("   MLOps Assignment - Model Training")
    print("=" * 50)

    # Load dataset
    print("\n[1] Loading Iris dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    class_names = list(iris.target_names)
    print(f"    Dataset shape: {X.shape}")
    print(f"    Features: {feature_names}")
    print(f"    Classes: {class_names}")

    # Train/test split
    print("\n[2] Splitting into train/test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"    Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    # Train model
    print("\n[3] Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("    Training complete!")

    # Evaluate
    print("\n[4] Evaluating model...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"    Accuracy: {acc * 100:.2f}%")
    print("\n    Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Save model and metadata
    print("[5] Saving model to 'model.pkl'...")
    model_data = {
        "model": model,
        "feature_names": feature_names,
        "class_names": class_names
    }
    with open("model.pkl", "wb") as f:
        pickle.dump(model_data, f)
    print("    Model saved successfully!")
    print("\n" + "=" * 50)
    print("   Training Complete!")
    print("=" * 50)

if __name__ == "__main__":
    train_and_save_model()
