# Cartel Detection ML Microservice

This is the AI service for the Public Procurement Cartel Detection system. It implements a Gradient Boosting Classifier based on the research study "Public procurement cartels: A large-sample testing of screens using machine learning."

## Features
- **Generalization**: Uses regularized tree parameters to prevent overfitting.
- **Historical Analysis**: Automatically looks up bidder-year aggregates and Benford Law (MAD) scores.
- **Leakage Protection**: Uses tender-level cluster validation logic.
- **Production Ready**: Built with FastAPI and Pydantic.

## Quick Start

### 1. Installation
Ensure you have Python 3.9+ installed and run:
```bash
pip install -r requirements.txt
```

### 2. Train the Model
Place your `cartels_contracts_data.csv` in the `uploads/` folder and run:
```bash
python train_and_export.py
```
This generates `app/model_assets.joblib`, which contains the "brain" of the service.

### 3. Run the API
```bash
uvicorn app.main:app --reload
```
The API will be available at `http://localhost:8000`. You can view the interactive documentation at `http://localhost:8000/docs`.

## API Endpoints

### `POST /predict`
Submit contract details to get a risk score.

**Sample Request Body:**
```json
{
  "country": "ES",
  "tender_year": 2010,
  "bidder_id": "Bidder_39229",
  "buyer_id": "Buyer_13610",
  "main_cpv_2": "market_6",
  "main_cpv_3": "market_6_46",
  "bid_price": 500000,
  "lot_bidscount": 2,
  "singleb": 0,
  "bid_isconsortium": 0,
  "bid_issubcontracted": 0
}
```

**Output:**
```json
{
  "bidder_id": "Bidder_39229",
  "risk_score": 0.8421,
  "risk_level": "High",
  "flags": {
    "high_mad": true,
    "single_bid": false,
    "subcontracted": false
  }
}
```
