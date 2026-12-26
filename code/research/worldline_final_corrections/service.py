"""Optional local HTTP adapter over explicit, standalone model bundles."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def create_app(registry_path):
    from fastapi import FastAPI,HTTPException
    from .inference import Forecaster
    registry_path = Path(registry_path).resolve()
    registry = json.loads(registry_path.read_text())
    models = {}
    for model_id,relative in registry["models"].items():
        path = (registry_path.parent/relative).resolve()
        if not path.is_relative_to(registry_path.parent):
            raise ValueError("registry_path_escape")
        predictor = Forecaster(path)
        if predictor.meta["model_id"] != model_id:
            raise ValueError("registry_model_identity_mismatch")
        models[model_id] = predictor
    app = FastAPI(title="WORLDLINE known-close model service",version="1.0")

    @app.get("/health")
    def health():
        return {"status":"ready","models":list(models),"training_on_request":False}

    @app.get("/models")
    def inventory():
        return [{"model_id":key,"kind":value.kind,"source_end":str(value.source.sessions[-1]),
                 "marginal_horizons":[1,5,20],"conditional_supervised_horizons":[20],
                 "latest_input_only_snapshot":True} for key,value in models.items()]

    def predict(payload,all_names):
        key = payload.get("model_id")
        if key not in models:
            raise HTTPException(400,"An explicit model_id from /models is required")
        try:
            if all_names:
                return models[key].predict_all(payload.get("as_of"),payload.get("scenario"))
            ticker = payload.get("ticker")
            if not isinstance(ticker,str):
                raise ValueError("ticker_required")
            return models[key].predict_one(ticker,payload.get("as_of"),payload.get("scenario"))
        except ValueError as error:
            raise HTTPException(422,str(error)) from error

    @app.post("/predict-one")
    def predict_one(payload:dict):
        return predict(payload,False)

    @app.post("/predict-all")
    def predict_all(payload:dict):
        return predict(payload,True)

    @app.post("/monitor")
    def response_monitor(payload:dict):
        from .monitor import ResponseMonitor
        key = payload.get("model_id")
        if key not in models:
            raise HTTPException(400,"An explicit model_id from /models is required")
        try:
            ticker = payload.get("ticker")
            if not isinstance(ticker,str):
                raise ValueError("ticker_required")
            return ResponseMonitor(models[key]).analyze(ticker,payload.get("as_of"))
        except FileNotFoundError as error:
            raise HTTPException(503,"Monitor package has not been attached") from error
        except ValueError as error:
            raise HTTPException(422,str(error)) from error

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry",type=Path,required=True)
    parser.add_argument("--port",type=int,default=8088)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(args.registry),host="127.0.0.1",port=args.port)


if __name__=="__main__":
    main()
