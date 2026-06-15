import joblib

columns = joblib.load("model/columns.pkl")

print(len(columns))
print(columns)