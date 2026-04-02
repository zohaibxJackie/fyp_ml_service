import pandas as pd
import numpy as np
from app.models.model_loader import get_models

def generate_explanations(df: pd.DataFrame, error_array: np.ndarray, feature_names: list, iso_forest, df_scaled: pd.DataFrame, index: int):
    explanations = []
    row = df.iloc[index]
    errors = error_array[index]
    
    feature_importance = list(zip(feature_names, errors))
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    top_contributors = []
    for feat_name, error in feature_importance[:3]:
        if error > 0.01:
            clean_name = str(feat_name).replace('num__', '').replace('cat__', '')
            top_contributors.append(f"{clean_name} (error: {error:.4f})")
            
    if top_contributors:
        explanations.append(f"Top contributing features: {', '.join(top_contributors)}")
        
    amount = row.get('Supplier Contract Amount (USD)', 0)
    method = str(row.get('Procurement Method', ''))
    
    if amount > 1000000 and 'Direct' in method:
        explanations.append(f"Large contract (${amount:,.2f}) via Direct Selection - typically requires competitive bidding")
    if amount < 10:
        explanations.append(f"Unusually low contract amount (${amount:,.2f}) - may be unrealistic")
    
    try:
        if_score = -iso_forest.score_samples(df_scaled.values[index].reshape(1, -1))[0]
        if if_score > 0.6:
            explanations.append(f"Isolation Forest flagged as outlier (score: {if_score:.3f})")
    except:
        pass
        
    if not explanations:
        explanations.append("Pattern deviates from normal procurement behavior learned by the ensemble model")
        
    return explanations

def predict_anomalies(df: pd.DataFrame, include_explanations: bool = True):
    models, preprocessor, metadata = get_models()
    autoencoder = models['autoencoder']
    iso_forest = models['isolation_forest']
    oc_svm = models['oneclass_svm']
    
    df_scaled = preprocessor.preprocess_predict(df)
    
    # Autoencoder prediction
    reconstructed = autoencoder.predict(df_scaled.values)
    weighted_errors = np.power(df_scaled.values - reconstructed, 2) * metadata['feature_weights']
    reconstruction_error = np.mean(weighted_errors, axis=1)
    ae_anomalies = reconstruction_error > metadata['threshold']
    
    # Isolation Forest
    if_predictions = iso_forest.predict(df_scaled.values)
    if_anomalies = if_predictions == -1
    
    # SVM
    svm_predictions = oc_svm.predict(df_scaled.values)
    svm_anomalies = svm_predictions == -1
    
    # Ensemble
    anomaly_votes = ae_anomalies.astype(int) + if_anomalies.astype(int) + svm_anomalies.astype(int)
    ensemble_anomalies = anomaly_votes >= 2
    
    results = []
    for i in range(len(df)):
        risk_level = 'Low'
        if anomaly_votes[i] == 1: risk_level = 'Medium'
        elif anomaly_votes[i] == 2: risk_level = 'High'
        elif anomaly_votes[i] == 3: risk_level = 'Critical'
        
        explanation = None
        if include_explanations and ensemble_anomalies[i]:
            explanation = generate_explanations(df, weighted_errors, metadata['feature_names_out'], iso_forest, df_scaled, i)
            
        results.append({
            "record_index": i,
            "prediction": bool(ensemble_anomalies[i]),
            "anomaly_score": float(reconstruction_error[i]),
            "ensemble_votes": int(anomaly_votes[i]),
            "risk_level": risk_level,
            "explanation": explanation
        })
        
    return results
