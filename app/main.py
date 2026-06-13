from fastapi import FastAPI, HTTPException
from typing import List
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

app = FastAPI(title="Cartel Detection API", description="AI-powered public procurement fraud detection")

# Load model assets from the central saved_models directory
ASSETS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "saved_models", "model_assets.joblib"))

if not os.path.exists(ASSETS_PATH):
    # This is a fallback for initialization
    model_assets = None
    print("Warning: model_assets.joblib not found. Please run train_and_export.py first.")
else:
    print(f"Loading model assets from {ASSETS_PATH}...")
    model_assets = joblib.load(ASSETS_PATH)
    print("Model assets loaded successfully.")

class ContractInput(BaseModel):
    country: str
    tender_year: int
    bidder_id: str
    buyer_id: str
    main_cpv_2: str
    main_cpv_3: str
    bid_price: float
    lot_bidscount: float
    singleb: int
    bid_isconsortium: int
    bid_issubcontracted: int

@app.get("/")
async def root():
    return {"message": "Cartel Detection API is online", "model_loaded": model_assets is not None}


@app.post("/predict")
async def predict(data: ContractInput):
    """Predict a single contract risk score"""
    results = await predict_batch([data])
    return results[0]

@app.post("/predict_bulk")
async def predict_bulk(data: List[ContractInput]):
    """Predict multiple contracts (bulk processing)"""
    return await predict_batch(data)

async def predict_batch(data: List[ContractInput]):
    if model_assets is None:
        raise HTTPException(status_code=503, detail="Model assets not loaded on server.")
    
    try:
        # 1. Convert all inputs to a single DataFrame
        input_list = [d.dict() for d in data]
        df_raw = pd.DataFrame(input_list)
        
        # 2. Vectorized Market Processing
        df_raw['cpv2_smp'] = df_raw['main_cpv_2'].apply(
            lambda x: x if x in model_assets['top_34_markets'] else "Other"
        )
        
        # 3. Vectorized Historical Lookups
        # Lookup Bidder aggregates
        def get_bidder_stats(row):
            return model_assets['bidder_lookup'].get((row['bidder_id'], row['tender_year']), {})
        
        bidder_stats = df_raw.apply(get_bidder_stats, axis=1)
        df_stats = pd.DataFrame(bidder_stats.tolist(), index=df_raw.index)
        
        # Lookup Benford MAD
        def get_mad(row):
            return model_assets['mad_lookup'].get((row['buyer_id'], row['main_cpv_3']), {"mad": np.nan})
        
        mad_stats = df_raw.apply(get_mad, axis=1)
        df_mad = pd.DataFrame(mad_stats.tolist(), index=df_raw.index)

        # 4. Assemble Final Feature Matrix
        features_dict = {
            "lot_bidscount": df_raw['lot_bidscount'],
            "singleb": df_raw['singleb'],
            "avg_bids": df_stats['avg_bids'] if 'avg_bids' in df_stats else np.nan,
            "avg_rel_value": df_stats['avg_rel_value'] if 'avg_rel_value' in df_stats else np.nan,
            "contracts": df_stats['contracts'] if 'contracts' in df_stats else np.nan,
            "n_buyers": df_stats['n_buyers'] if 'n_buyers' in df_stats else np.nan,
            "n_markets": df_stats['n_markets'] if 'n_markets' in df_stats else np.nan,
            "lag_contracts": df_stats['contracts'].fillna(0) if 'contracts' in df_stats else 0,
            "lag_singleb": df_stats['singleb_rate'].fillna(0) if 'singleb_rate' in df_stats else 0,
            "lag_avg_rel_value": df_stats['avg_rel_value'].fillna(0) if 'avg_rel_value' in df_stats else 0,
            "bid_isconsortium": df_raw['bid_isconsortium'],
            "bid_issubcontracted": df_raw['bid_issubcontracted'],
            "mad": df_mad['mad'],
            "cpv2_smp": df_raw['cpv2_smp']
        }
        
        df_features = pd.DataFrame(features_dict)
        
        # 5. Handle Categoricals and Align with Training
        df_final = pd.get_dummies(df_features)
        df_final = df_final.reindex(columns=model_assets['training_columns'], fill_value=0)
        
        # 6. Fill missing values with training means
        for col in df_final.columns:
            if col in model_assets['global_means']:
                df_final[col] = df_final[col].fillna(model_assets['global_means'][col])
        
        # 7. Batch Prediction
        probs = model_assets['pipeline'].predict_proba(df_final)[:, 1]
        
        # 8. Format results
        output = []
        for i, prob in enumerate(probs):
            output.append({
                "bidder_id": input_list[i]['bidder_id'],
                "risk_score": round(float(prob), 4),
                "risk_level": "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low",
                "flags": {
                    "high_mad": bool(features_dict['mad'].iloc[i] > 0.08) if not pd.isna(features_dict['mad'].iloc[i]) else False,
                    "single_bid": bool(input_list[i]['singleb'] == 1),
                    "subcontracted": bool(input_list[i]['bid_issubcontracted'] == 1)
                }
            })
        
        return output
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
