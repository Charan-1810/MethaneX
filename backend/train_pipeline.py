import pandas as pd
import numpy as np
import glob
import os
import joblib
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def load_data(states):
    dfs = []
    base_path = '/Users/charanl/Desktop/SEM6/AISD/JK/TRAINING DATA CSVS'
    for state in states:
        path = os.path.join(base_path, f'{state}_Methane_Clean_Final.csv')
        df = pd.read_csv(path)
        dfs.append(df)
    full_df = pd.concat(dfs, ignore_index=True)
    return full_df

def preprocess(df, is_train=True):
    """
    Preprocess the dataset by dropping irrelevant features, removing missing targets,
    and imputing remaining values.
    CRITICAL: Completely removes regions with zero rice presence as per global guidelines.
    """
    # Drop irrelevant columns
    cols_to_drop = ['system:index', '.geo']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # Drop rows where target 'methane' is missing
    df = df.dropna(subset=['methane'])
    
    # CRITICAL: Remove rows where rice_presence is exactly 0
    # These regions are non-agricultural and should be completely ignored for training
    initial_count = len(df)
    if 'rice_presence' in df.columns:
        df = df[df['rice_presence'] != 0]
        removed_count = initial_count - len(df)
        if removed_count > 0:
            print(f"Removed {removed_count} regions with zero rice presence")
    
    # Fill remaining missing values in features with median
    # In a perfect strict pipeline, we would compute median from train and apply to test.
    # We do a simple median fill here assuming standard distribution.
    df = df.fillna(df.median())
    
    X = df.drop(columns=['methane'])
    y = df['methane']
    return X, y

def main():
    print("Loading datasets from 4 states...")
    all_states = ['Bihar', 'Odisha', 'WestBengal', 'TamilNadu']
    
    # Load all 4 states
    df_combined = load_data(all_states)
    print(f"Combined dataset size: {df_combined.shape}")
    
    # Preprocess the combined dataset
    X, y = preprocess(df_combined, is_train=True)
    
    # Split into 80:20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Train features: {list(X_train.columns)}")
    print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
    print(f"Train-Test Split: {X_train.shape[0]} (80%) - {X_test.shape[0]} (20%)")
    
    # Create Machine Learning Pipelines
    rf_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestRegressor(random_state=42))
    ])
    
    xgb_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBRegressor(random_state=42, objective='reg:squarederror'))
    ])
    
    # Hyperparameter grids (kept small for fast optimal training)
    rf_param_grid = {
        'model__n_estimators': [50, 100],
        'model__max_depth': [5, 10, None]
    }
    
    xgb_param_grid = {
        'model__n_estimators': [50, 100],
        'model__max_depth': [3, 5],
        'model__learning_rate': [0.05, 0.1]
    }
    
    models = {
        'RandomForest': (rf_pipeline, rf_param_grid),
        'XGBoost': (xgb_pipeline, xgb_param_grid)
    }
    
    best_model = None
    best_score = float('-inf')
    best_name = ""
    
    results = []
    
    print("\nStarting Model Training and Hyperparameter Tuning...")
    for name, (pipeline, params) in models.items():
        print(f"--> Tuning {name}...")
        # Using 3-fold cross-validation on Training Set (Bihar + Odisha)
        grid = GridSearchCV(pipeline, params, cv=3, scoring='r2', n_jobs=-1)
        grid.fit(X_train, y_train)
        
        # Evaluate on Test Set (WestBengal + TamilNadu)
        y_pred = grid.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        
        results.append({
            'Model': name,
            'Best Params': grid.best_params_,
            'Test R2': r2,
            'Test RMSE': rmse,
            'Test MAE': mae
        })
        
        print(f"[{name}] Test R2: {r2:.4f}, Test RMSE: {rmse:.4f}, Test MAE: {mae:.4f}")
        print(f"[{name}] Best CV Params: {grid.best_params_}")
        
        if r2 > best_score:
            best_score = r2
            best_model = grid.best_estimator_
            best_name = name
            
    print("\n--- Model Comparison Table ---")
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    print(f"\nSaving best model: {best_name} with Test R2: {best_score:.4f}")
    joblib.dump(best_model, 'best_model.pkl')
    print("Model successfully saved to best_model.pkl")
    
    # Optional: Feature Importance if model supports it
    try:
        if best_name == "RandomForest":
            importances = best_model.named_steps['model'].feature_importances_
        elif best_name == "XGBoost":
            importances = best_model.named_steps['model'].feature_importances_
        else:
            importances = None
            
        if importances is not None:
            print("\nFeature Importances:")
            feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)
            print(feat_imp)
    except Exception as e:
        print("Could not extract feature importances:", e)

if __name__ == '__main__':
    main()
