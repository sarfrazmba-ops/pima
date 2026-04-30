# Pima Diabetes Prediction Model

A machine learning application that predicts diabetes using the Pima Indians Diabetes Dataset.

## Features

- **RandomForest Classification Model**: Trained on the Pima Indians Diabetes dataset
- **Streamlit Web Interface**: Interactive web app for real-time predictions
- **High Accuracy**: Achieves ~75-80% accuracy on test data

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sarfrazmba-ops/pima.git
cd pima
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Train the Model
```bash
python model.py
```

### Run the Streamlit App
```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`

## Files

- `model.py`: Model training and evaluation script
- `app.py`: Streamlit web application
- `requirements.txt`: Python dependencies
- `Pima (1) (1).csv`: Dataset
- `diabetes_model.pkl`: Trained model

## Dataset

The Pima Indians Diabetes Dataset contains 768 records with the following features:
- Pregnancy Count
- Glucose Concentration
- Diastolic Blood Pressure
- Triceps Skin Fold Thickness
- Two Hour Serum Insulin
- BMI
- Diabetes Pedigree Function
- Age

## Deployment

The app is deployed on Streamlit Cloud: [View Live App](https://89f4ainfucmsidxtseckmn.streamlit.app)

## Author

Developed by sarfrazmba-ops (sarfrazmba@gmail.com)
