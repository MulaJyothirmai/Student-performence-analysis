from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# ---------------- LOAD & TRAIN MODEL ----------------
df = pd.read_csv("student_data.csv")
df['final_result'] = df['final_result'].map({'Pass': 1, 'Fail': 0})

X = df[['study_hours', 'attendance', 'previous_score']]
y = df['final_result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

# ---------------- ROUTES ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        study_hours = float(request.form["study_hours"])
        attendance = float(request.form["attendance"])
        previous_score = float(request.form["previous_score"])

        new_student = pd.DataFrame(
            [[study_hours, attendance, previous_score]],
            columns=['study_hours', 'attendance', 'previous_score']
        )

        prediction = model.predict(new_student)
        result = "PASS ✅" if prediction[0] == 1 else "FAIL ❌"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
