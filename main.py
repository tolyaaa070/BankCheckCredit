from fastapi import FastAPI , HTTPException
import uvicorn
from pydantic import BaseModel
import joblib
bank_app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

class BankSchema(BaseModel):
    person_age : float
    person_income : float
    person_emp_exp : float
    person_home_ownership : str
    loan_amnt : float
    loan_int_rate : float
    credit_score : int

@bank_app.post('/predict/')
async def predict(person : BankSchema):
    person_dict = person.dict()

    new_home_owner = person_dict.pop('person_home_ownership')
    home0_1 = [
        1 if new_home_owner == "MORTGAGE" else 0,
        1 if new_home_owner == "OTHER" else 0,
        1 if new_home_owner == "OWN" else 0,
        1 if new_home_owner == "RENT" else 0,

    ]

    features = list(person_dict.values()) + home0_1
    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]
    return {'approved' : bool(pred),
            'probability' : round(prob)}


if __name__ == '__main__':
    uvicorn.run(bank_app , host= '127.0.0.1' , port=8001)


















