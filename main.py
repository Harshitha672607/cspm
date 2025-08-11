from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
import yaml,json
from causal_utils import process_yaml
from counterfactual_utils import save_model_and_data, run_counterfactual, CounterfactualRequest

app = FastAPI()

@app.post("/process-causal-yaml/")
async def process_causal_yaml(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        decoded = contents.decode("utf-8")
        yaml_data = yaml.safe_load(decoded)

        if not isinstance(yaml_data, dict):
            raise ValueError("Uploaded file does not contain a valid YAML mapping with 'nodes', 'edges', etc.")

        model, data, result = await process_yaml(yaml_data)
        save_model_and_data(model, data)
        return result

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/counterfactual/")
async def counterfactual(req: str = Form(...), file: UploadFile = File(None)):
    req_dict = json.loads(req)
    req_obj = CounterfactualRequest(**req_dict)

    if file:
        contents = await file.read()
        yaml_data = yaml.safe_load(contents)
        model, data, _ = await process_yaml(yaml_data)
        save_model_and_data(model, data)

    return await run_counterfactual(req_obj)
