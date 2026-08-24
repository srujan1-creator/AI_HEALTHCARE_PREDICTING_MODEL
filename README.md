# AI Healthcare Diagnostic System 🩺

An intelligent Machine Learning web application that analyzes user-selected symptoms to predict potential health conditions, assess risk severity levels, provide confidence probabilities, and offer medical action precautions.

---

## 📁 Project Structure

```
AI_Healthcare_Diagnostic_System
│
├── app.py                    # Flask web application backend
├── train_model.py            # Machine learning model training script
├── disease_model.pkl         # Serialized Random Forest ML model
├── label_encoder.pkl         # Serialized disease target label encoder
├── dataset.csv               # Multi-symptom healthcare dataset
│
├── templates
│   └── index.html            # Responsive HTML5 frontend interface
│
├── static
│   └── style.css             # Healthcare-themed CSS design
│
├── requirements.txt          # Python package dependencies
└── README.md                 # System documentation & setup guide
```

---

## ✨ Features

- **Machine Learning Engine**: Powered by `scikit-learn`'s `RandomForestClassifier` trained on multi-symptom diagnostic data.
- **Interactive Symptom Selection**: Real-time search, category filtering (Respiratory, Gastrointestinal, Neurological, etc.), and multi-select pill checkboxes.
- **Probabilistic Risk Scoring**: Displays model confidence percentages and calculates alternative differential diagnoses.
- **Risk Severity Badges**: Categorizes predicted conditions into **Low**, **Moderate**, and **High** risk levels.
- **Actionable Precautions**: Provides condition-specific medical precautions, home remedies, and emergency guidance.
- **Responsive UI**: Modern medical-themed dashboard designed for desktop, tablet, and mobile browsers.

---

## 🛠️ Installation & Quickstart Guide

### Prerequisites
- Python 3.8+ installed on your system.

### 1. Clone / Navigate to Directory
```bash
cd AI_Healthcare_Diagnostic_System
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model (Optional / Initial Run)
The repository includes pre-trained `disease_model.pkl` and `label_encoder.pkl` artifacts. If you want to re-train the model on `dataset.csv`:
```bash
python train_model.py
```

### 4. Run the Flask Web Application
```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 📊 Dataset & Model Architecture

- **Dataset**: `dataset.csv` contains binary symptom feature indicators mapped to target diseases.
- **Model**: `RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)`.
- **Target Diseases (15)**: Common Cold, Influenza, COVID-19, Pneumonia, Malaria, Migraine, Gastroenteritis, Allergy, Asthma, Hypertension, Diabetes, Dengue, Arthritis, Typhoid, Tonsillitis.
- **Accuracy**: Achieves high accuracy across test split classifications.

---

## ⚠️ Medical Disclaimer

> **Important Notice:** The AI Healthcare Diagnostic System is intended solely for educational, informational, and preliminary triage reference. It is **not** a certified medical diagnostic device and does not replace professional clinical advice, diagnosis, or treatment. Always consult a qualified medical professional for health concerns.
