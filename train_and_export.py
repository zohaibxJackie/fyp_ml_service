import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

def benford_mad(x):
    x = x[x > 0]
    if len(x) < 100:  # Threshold from research
        return np.nan
    first_digit = x.astype(str).str[0].astype(int)
    obs = first_digit.value_counts(normalize=True).sort_index()
    benford = np.log10(1 + 1 / np.arange(1, 10))
    benford = pd.Series(benford, index=np.arange(1, 10))
    obs = obs.reindex(range(1, 10), fill_value=0)
    return np.mean(np.abs(obs - benford))

def train_and_export():
    print("Starting Model Training Pipeline...")
    
    # 1. Load Dataset
    data_path = "uploads/cartels_contracts_data.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows.")

    # 2. Section II: Data Cleaning
    countries_to_filter = ["HU", "SE", "PT"]
    df = df[~((df["country"].isin(countries_to_filter)) & (df["bid_iswinning"] == False))]
    df = df[df["tender_year"] != 2022]
    df["is_cartel"] = pd.to_numeric(df["is_cartel"].replace({"TRUE": 1, "FALSE": 0, True: 1, False: 0}), errors="coerce")
    
    # 3. Section III: Feature Engineering
    # Bid Count & Relative Value
    df["lot_bidscount"] = df["lot_bidscount"].replace([999999, 888888], np.nan)
    df.loc[df["lot_bidscount"] > 50, "lot_bidscount"] = np.nan
    
    df["relative_value"] = df["bid_price"] / df["lot_estimatedprice"]
    fallback = df["tender_finalprice"] / df["tender_estimatedprice"]
    df["relative_value"] = df["relative_value"].fillna(fallback)
    df.loc[(df["relative_value"] <= 0.50) | (df["relative_value"] >= 1.30), "relative_value"] = np.nan
    
    # Binary vars
    df["bid_isconsortium"] = df["bid_isconsortium"].fillna(False).astype(int)
    df["bid_issubcontracted"] = df["bid_issubcontracted"].fillna(False).astype(int)

    # 4. Section IV: Bidder Aggregates & Lags
    print("Calculating Bidder Statistics...")
    bidder_stats = df.groupby(["bidder_id", "tender_year"]).agg(
        contracts=("row_id", "count"),
        singleb_rate=("singleb", "mean"),
        avg_bids=("lot_bidscount", "mean"),
        avg_rel_value=("relative_value", "mean"),
        n_buyers=("buyer_id", "nunique"),
        n_markets=("main_cpv_3", "nunique")
    ).reset_index()
    
    df = df.merge(bidder_stats, on=["bidder_id", "tender_year"], how="left")
    
    # Lags
    df = df.sort_values(["bidder_id", "tender_year"])
    df["lag_contracts"] = df.groupby("bidder_id")["contracts"].shift(1).fillna(0)
    df["lag_singleb"] = df.groupby("bidder_id")["singleb_rate"].shift(1).fillna(0)
    df["lag_avg_rel_value"] = df.groupby("bidder_id")["avg_rel_value"].shift(1).fillna(0)
    
    # 5. Section V: Small Sample Filter Redux (Strict)
    behavioral_cols = ["singleb_rate", "avg_bids", "avg_rel_value", "lag_contracts", "lag_singleb", "lag_avg_rel_value"]
    df.loc[df["contracts"] <= 3, behavioral_cols] = np.nan
    
    # 6. Benford Law
    print("Calculating Benford MAD...")
    mad_stats = df.groupby(["buyer_id", "main_cpv_3"]).agg(
        mad=("bid_price", benford_mad)
    ).reset_index()
    df = df.merge(mad_stats, on=["buyer_id", "main_cpv_3"], how="left")
    
    # 7. CPV Processing
    df["cpv2"] = df["main_cpv_2"].fillna("Unknown").astype(str)
    top_34_markets = df["cpv2"].value_counts().nlargest(34).index
    df["cpv2_smp"] = np.where(df["cpv2"].isin(top_34_markets), df["cpv2"], "Other")

    # 8. Final Model Training
    print("Training Final Random Forest Model...")
    df_labeled = df[df["is_cartel"].isin([0, 1])].copy()
    df_labeled["is_cartel"] = df_labeled["is_cartel"].astype(int)
    
    features = [
        "lot_bidscount", "singleb", "avg_bids", "avg_rel_value", "contracts",
        "n_buyers", "n_markets", "lag_contracts", "lag_singleb", "lag_avg_rel_value",
        "bid_isconsortium", "bid_issubcontracted", "mad", "cpv2_smp"
    ]
    
    # Prep X and y
    data_X = pd.get_dummies(df_labeled[features], drop_first=True)
    y = df_labeled["is_cartel"]
    
    # We save the features list to ensure API uses SAME columns after get_dummies
    training_columns = data_X.columns.tolist()
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(n_estimators=1000, max_depth=10, min_samples_leaf=50, random_state=42, n_jobs=-1))
    ])
    
    pipeline.fit(data_X.fillna(data_X.mean()), y)
    
    # 9. Create Historical Lookup Objects for API
    # These will be used by the API to look up stats for a bidder/buyer name
    bidder_lookup = bidder_stats.set_index(["bidder_id", "tender_year"]).to_dict('index')
    mad_lookup = mad_stats.set_index(["buyer_id", "main_cpv_3"]).to_dict('index')
    
    # Save Everything
    artifacts = {
        "pipeline": pipeline,
        "features": features,
        "training_columns": training_columns,
        "global_means": data_X.mean().to_dict(),
        "bidder_lookup": bidder_lookup,
        "mad_lookup": mad_lookup,
        "top_34_markets": top_34_markets.tolist()
    }
    
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(artifacts, "saved_models/model_assets.joblib")
    print("SUCCESS: Model assets saved to saved_models/model_assets.joblib")

if __name__ == "__main__":
    train_and_export()
