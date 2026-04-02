import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

class ProcurementPreprocessor:
    def __init__(self, max_categories=20):
        self.scaler = MinMaxScaler()
        self.preprocessor = None
        self.feature_names_out = None
        self.max_categories = max_categories
        
        self.categorical_cols = [
            'Region', 'Borrower Country / Economy', 'Project Global Practice',
            'Procurement Category', 'Procurement Method',
            'Supplier Country / Economy', 'Review type'
        ]
        self.numeric_cols = [
            'Fiscal Year', 'Supplier Contract Amount (USD)'
        ]
        self.financial_cols = ['Supplier Contract Amount (USD)']
        self.drop_cols = [
            'As of Date', 'WB Contract Number', 'Borrower Contract Reference Number',
            'Contract Signing Date', 'Supplier ID', 'Project ID', 'Project Name',
            'Contract Description', 'Supplier', 'Borrower Country / Economy Code'
        ]
        self.financial_weight = 3.0
        self.feature_weights = None
        
    def _limit_categories(self, df, col, max_cats):
        value_counts = df[col].value_counts()
        top_cats = value_counts.head(max_cats).index.tolist()
        return df[col].apply(lambda x: x if x in top_cats else 'Other')

    def preprocess_train(self, df: pd.DataFrame):
        df = df.copy()
        df = df.drop(columns=self.drop_cols, errors='ignore')
        df = df.dropna(subset=['Supplier Contract Amount (USD)'])
        
        for col in self.categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown').astype(str)
                df[col] = self._limit_categories(df, col, self.max_categories)
                
        for col in self.numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                
        available_cat_cols = [c for c in self.categorical_cols if c in df.columns]
        available_num_cols = [c for c in self.numeric_cols if c in df.columns]
        
        self._top_categories = {}
        for col in available_cat_cols:
            self._top_categories[col] = df[col].unique().tolist()
            
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', MinMaxScaler(), available_num_cols),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), available_cat_cols)
            ],
            remainder='drop'
        )
        transformed = self.preprocessor.fit_transform(df).astype(np.float32)
        
        self._extract_feature_names(available_num_cols, available_cat_cols)
        self._calculate_feature_weights()
            
        return pd.DataFrame(transformed, columns=self.feature_names_out)

    def preprocess_predict(self, df: pd.DataFrame):
        df = df.copy()
        df = df.drop(columns=self.drop_cols, errors='ignore')
        
        # When predicting, missing amounts should probably be 0
        if 'Supplier Contract Amount (USD)' not in df.columns:
            df['Supplier Contract Amount (USD)'] = 0
            
        for col in self.categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown').astype(str)
                if hasattr(self, '_top_categories') and col in self._top_categories:
                    top_cats = self._top_categories[col]
                    df[col] = df[col].apply(lambda x: x if x in top_cats else 'Other')
                    
        for col in self.numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        if self.preprocessor is None:
            raise ValueError("Preprocessor has not been fitted.")
            
        transformed = self.preprocessor.transform(df).astype(np.float32)
        return pd.DataFrame(transformed, columns=self.feature_names_out)

    def _extract_feature_names(self, available_num_cols, available_cat_cols):
        try:
            self.feature_names_out = self.preprocessor.get_feature_names_out()
        except:
            num_features = available_num_cols
            cat_features = []
            if hasattr(self.preprocessor.named_transformers_['cat'], 'categories_'):
                for i, col in enumerate(available_cat_cols):
                    for cat in self.preprocessor.named_transformers_['cat'].categories_[i]:
                        cat_features.append(f"{col}_{cat}")
            self.feature_names_out = num_features + cat_features

    def _calculate_feature_weights(self):
        self.feature_weights = np.ones(len(self.feature_names_out))
        for i, name in enumerate(self.feature_names_out):
            if any(fc in str(name) for fc in self.financial_cols):
                self.feature_weights[i] = self.financial_weight
        self.feature_weights = self.feature_weights / self.feature_weights.sum() * len(self.feature_weights)
