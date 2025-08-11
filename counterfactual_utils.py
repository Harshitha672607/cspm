from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dowhy.gcm import counterfactual_samples
import pandas as pd
import numpy as np

# Globals to store the trained model and data
CAUSAL_MODEL = None
DATA = None

def save_model_and_data(model, data):
    """Store the trained causal model and dataset globally."""
    global CAUSAL_MODEL, DATA
    CAUSAL_MODEL = model
    DATA = data

class CounterfactualRequest(BaseModel):
    interventions: dict
    observed_data: list = None  # Optional


async def run_counterfactual(req: CounterfactualRequest):
    global CAUSAL_MODEL, DATA

    if CAUSAL_MODEL is None:
        return JSONResponse(status_code=400, content={"error": "No causal model found. Upload YAML first."})

    if req.observed_data:
        df = pd.DataFrame(req.observed_data)
    else:
        df = DATA.copy()

    try:
        safe_globals = {"np": np}  # allow numpy in lambda
        interventions_callable = {}
        for var, func_str in req.interventions.items():
            func = eval(func_str, safe_globals)
            if not callable(func):
                raise ValueError(f"Intervention for '{var}' is not callable")
            interventions_callable[var] = func

        cf_df = counterfactual_samples(CAUSAL_MODEL, interventions_callable, df)
        return cf_df.to_dict(orient="records")

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

