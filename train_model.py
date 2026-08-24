import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

def train_and_save_model():
    print("Loading dataset...")
    df = pd.read_csv('dataset.csv')
    
    # Feature columns (all except disease)
    feature_cols = [col for col in df.columns if col != 'disease']
    X = df[feature_cols]
    y = df['disease']

    print(f"Features: {feature_cols}")
    print(f"Number of samples: {len(df)}")
    print(f"Unique diseases ({len(y.unique())}): {list(y.unique())}")

    # Encode label
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Train Model
    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy on Test Set: {accuracy * 100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    # Save artifacts
    print("Saving model artifacts...")
    joblib.dump(clf, 'disease_model.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    print("Successfully saved disease_model.pkl and label_encoder.pkl!")

if __name__ == '__main__':
    train_and_save_model()
