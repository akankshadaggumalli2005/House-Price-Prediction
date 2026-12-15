import joblib
import pandas as pd


model = joblib.load("model.pkl")

sample = pd.DataFrame({
    "area": [1500],
    "bedrooms": [3],
    "age": [5],
})

prediction = float(model.predict(sample)[0])

print("Test prediction: Rs.", format(prediction, ",.2f"))

assert prediction > 0, "Predicted price must be positive"

print("Model test passed.")
