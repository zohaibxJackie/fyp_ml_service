import os
import joblib
import pandas as pd
import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from app.utils.preprocessing import ProcurementPreprocessor
from app.core.config import settings
from app.models.model_loader import load_models

# Ignore ConvergenceWarning caused by max_iter=1 in MLPRegressor
warnings.filterwarnings("ignore", category=ConvergenceWarning)
def train_anomaly_models(df: pd.DataFrame, epochs: int=50, contamination: float=0.05, test_size: float=0.2):
    preprocessor = ProcurementPreprocessor()
    df_scaled = preprocessor.preprocess_train(df)
    
    X_train, X_test = train_test_split(df_scaled, test_size=test_size, random_state=42)
    input_dim = X_train.shape[1]
    
    # Autoencoder
    hidden_layer_sizes = (64, 32, 8, 32, 64)
    autoencoder = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes, activation='relu', solver='adam',
        max_iter=1, warm_start=True, random_state=42, learning_rate_init=0.001
    )
    
    train_losses, val_losses = [], []
    for epoch in range(epochs):
        autoencoder.fit(X_train.values, X_train.values)
        
        train_pred = autoencoder.predict(X_train.values)
        weighted_train_error = np.power(X_train.values - train_pred, 2) * preprocessor.feature_weights
        train_losses.append(np.mean(weighted_train_error))
        
        val_pred = autoencoder.predict(X_test.values)
        weighted_val_error = np.power(X_test.values - val_pred, 2) * preprocessor.feature_weights
        val_losses.append(np.mean(weighted_val_error))
        
    # Isolation Forest
    iso_forest = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
    iso_forest.fit(X_train.values)
    
    # One-Class SVM
    sample_size = min(5000, len(X_train))
    svm_train = X_train.sample(n=sample_size, random_state=42) if len(X_train) > sample_size else X_train
    oc_svm = OneClassSVM(kernel='rbf', gamma='scale', nu=contamination)
    oc_svm.fit(svm_train.values)
    
    # Compute threshold
    X_pred = autoencoder.predict(X_test.values)
    weighted_errors = np.power(X_test.values - X_pred, 2) * preprocessor.feature_weights
    reconstruction_error = np.mean(weighted_errors, axis=1)
    threshold = np.percentile(reconstruction_error, 95)
    
    metadata = {
        'threshold': float(threshold),
        'input_dim': input_dim,
        'n_features': len(preprocessor.feature_names_out),
        'feature_weights': preprocessor.feature_weights,
        'feature_names_out': preprocessor.feature_names_out
    }
    
    # Save models
    os.makedirs(settings.MODEL_DIR, exist_ok=True)
    joblib.dump(autoencoder, os.path.join(settings.MODEL_DIR, "autoencoder.pkl"))
    joblib.dump(iso_forest, os.path.join(settings.MODEL_DIR, "isolation_forest.pkl"))
    joblib.dump(oc_svm, os.path.join(settings.MODEL_DIR, "oneclass_svm.pkl"))
    joblib.dump(preprocessor, os.path.join(settings.MODEL_DIR, "preprocessor.pkl"))
    joblib.dump(metadata, os.path.join(settings.MODEL_DIR, "model_metadata.pkl"))
    
    # Refresh cache
    load_models()
    
    return {
        'history': {'loss': train_losses, 'val_loss': val_losses},
        'train_size': len(X_train),
        'test_size': len(X_test),
        'threshold': float(threshold)
    }
