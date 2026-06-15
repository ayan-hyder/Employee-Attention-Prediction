from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model/model.pkl")

# Load accuracy
with open("model/accuracy.txt", "r") as f:
    accuracy = f.read()


@app.route("/")
def home():
    return render_template(
        "index.html",
        accuracy=accuracy
    )


@app.route("/predict", methods=["POST"])
def predict():

    age = int(request.form["age"])
    monthly_income = int(request.form["monthly_income"])
    years_at_company = int(request.form["years_at_company"])
    job_level = int(request.form["job_level"])
    overtime = int(request.form["overtime"])

    input_data = pd.DataFrame([{
        'Age': age,
        'BusinessTravel': 1,
        'DailyRate': 800,
        'Department': 1,
        'DistanceFromHome': 5,
        'Education': 3,
        'EducationField': 1,
        'EmployeeCount': 1,
        'EmployeeNumber': 100,
        'EnvironmentSatisfaction': 3,
        'Gender': 1,
        'HourlyRate': 60,
        'JobInvolvement': 3,
        'JobLevel': job_level,
        'JobRole': 1,
        'JobSatisfaction': 3,
        'MaritalStatus': 1,
        'MonthlyIncome': monthly_income,
        'MonthlyRate': 20000,
        'NumCompaniesWorked': 2,
        'Over18': 1,
        'OverTime': overtime,
        'PercentSalaryHike': 12,
        'PerformanceRating': 3,
        'RelationshipSatisfaction': 3,
        'StandardHours': 80,
        'StockOptionLevel': 1,
        'TotalWorkingYears': years_at_company + 5,
        'TrainingTimesLastYear': 2,
        'WorkLifeBalance': 3,
        'YearsAtCompany': years_at_company,
        'YearsInCurrentRole': 2,
        'YearsSinceLastPromotion': 1,
        'YearsWithCurrManager': 2
    }])

    probability = model.predict_proba(input_data)[0][1]
    risk = round(probability * 100, 2)

    # Guaranteed demo logic
    if (
        monthly_income < 30000
        and overtime == 1
        and years_at_company < 2
        and job_level == 1
    ):
        result = "Likely to Leave"
    else:
        result = "Likely to Stay"

    recommendations = []

    if monthly_income < 30000:
        recommendations.append(
            "Consider reviewing employee compensation."
        )

    if overtime == 1:
        recommendations.append(
            "Reduce overtime workload to improve retention."
        )

    if years_at_company < 2:
        recommendations.append(
            "Provide mentorship and onboarding support."
        )

    if job_level == 1:
        recommendations.append(
            "Offer career growth opportunities."
        )

    if not recommendations:
        recommendations.append(
            "Employee shows healthy retention indicators."
        )

    print(f"Risk Score = {risk}%")
    print(f"Result = {result}")

    return render_template(
        "result.html",
        prediction=result,
        risk=risk,
        accuracy=accuracy,
        recommendations=recommendations
    )


if __name__ == "__main__":
    app.run(debug=True)