import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load data
df = pd.read_csv('Pima  (1) (1).csv')

# Features and target
X = df.drop('diabetes_class', axis=1)
y = df['diabetes_class']

# Handle missing values (0s in certain columns)
cols_with_zero = ['glucose_concentration', 'diastolic_bp', 'triceps_skin_fold_thickness', 'two_hr_serum_insulin', 'bmi']
X[cols_with_zero] = X[cols_with_zero].replace(0, X[cols_with_zero].median())

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'Accuracy: {acc:.4f}')

# Save model
joblib.dump(model, 'diabetes_model.pkl')