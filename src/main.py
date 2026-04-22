from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(title="Iris MLOps API")

# Load model
model = joblib.load("models/iris_model.pkl")

# Prometheus
Instrumentator().instrument(app).expose(app)

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.post("/predict")
def predict(data: IrisInput):
    input_data = np.array([[data.sepal_length, data.sepal_width,
                            data.petal_length, data.petal_width]])
    prediction = model.predict(input_data)[0]
    species = ["setosa", "versicolor", "virginica"][prediction]
    return {"predicted_species": species, "prediction": int(prediction)}

@app.get("/health")
def health():
    return {"status": "healthy"}