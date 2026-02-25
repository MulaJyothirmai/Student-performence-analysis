import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("student_data.csv")

# Convert target labels
df['final_result'] = df['final_result'].map({'Pass': 1, 'Fail': 0})

# Features and target
X = df[['study_hours', 'attendance', 'previous_score']]
y = df['final_result']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
# print("Classification Report:\n", classification_report(y_test, y_pred))
print("Classification Report:\n",
      classification_report(y_test, y_pred, zero_division=0))

# Test with new student
new_student = pd.DataFrame(
    [[5, 70, 60]],
    columns=['study_hours', 'attendance', 'previous_score']
)
prediction = model.predict(new_student)

print("Prediction for new student:", "Pass" if prediction[0] == 1 else "Fail")
