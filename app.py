from fastapi import FastAPI
from pydantic import BaseModel # Define and validate input data 
import pandas as pd
import joblib

app = FastAPI()

class InputData(BaseModel):
    Gender: str
    Age: int
    HasDrivingLicense: int
    RegionID: float
    Switch: int
    PastAccident: str
    AnnualPremium: float

model = joblib.load('models/model.pkl')

############# Health check for Checking API 
@app.get("/")
async def read_root():
    return {"health_check": "OK", "model_version": 1}

@app.post("/predict")
# input_data should follow the structure defined by InputData 
async def predict(input_data: InputData): 
        
    # Converting the Pydantic object into a pandas DataFrame
        df = pd.DataFrame([input_data.model_dump().values()], 
                          columns=input_data.model_dump().keys())
        pred = model.predict(df)
        return {"predicted_class": int(pred[0])}