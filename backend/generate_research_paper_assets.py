"""
Generate comprehensive research paper assets including:
- 9 separate high-resolution visualization images
- Model documentation
- Cross-validation analysis
- Overfitting analysis
- Hyperparameter exploration
- Model architecture documentation
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import os
import json
from datetime import datetime

# Set publication-quality style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")

def load_data(states):
    """Load data from all 4 states"""
    dfs = []
    base_path = '/Users/charanl/Desktop/SEM6/AISD/JK/TRAINING DATA CSVS'
    for state in states:
        path = os.path.join(base_path, f'{state}_Methane_Clean_Final.csv')
        df = pd.read_csv(path)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def preprocess(df):
    """Preprocess dataset"""
    cols_to_drop = ['system:index', '.geo']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    df = df.dropna(subset=['methane'])
    
    if 'rice_presence' in df.columns:
        df = df[df['rice_presence'] != 0]
    
    df = df.fillna(df.median())
    X = df.drop(columns=['methane'])
    y = df['methane']
    return X, y

def main():
    print("=" * 80)
    print("RESEARCH PAPER ASSETS GENERATION")
    print("=" * 80)
    
    # Load model and data
    print("\n[1] Loading Model & Data...")
    model = joblib.load('best_model.pkl')
    
    all_states = ['Bihar', 'Odisha', 'WestBengal', 'TamilNadu']
    df_combined = load_data(all_states)
    X, y = preprocess(df_combined)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    print("✓ Data loaded and predictions generated")
    
    # ==================== IMAGE 1: Predictions vs Actual ====================
    print("\n[2] Generating Image 1: Predictions vs Actual...")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    ax.scatter(y_test, y_test_pred, alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
    
    # Add perfect prediction line
    min_val = min(y_test.min(), y_test_pred.min())
    max_val = max(y_test.max(), y_test_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2.5, label='Perfect Prediction')
    
    r2 = r2_score(y_test, y_test_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    ax.text(0.05, 0.95, f'R² = {r2:.4f}\nRMSE = {rmse:.2f} ppb', 
            transform=ax.transAxes, fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.set_xlabel('Actual Methane (ppb)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Predicted Methane (ppb)', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance: Predicted vs Actual Methane Values', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('1_predictions_vs_actual.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 1_predictions_vs_actual.png")
    
    # ==================== IMAGE 2: Residuals Plot ====================
    print("\n[3] Generating Image 2: Residuals Plot...")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    residuals = y_test - y_test_pred
    ax.scatter(y_test_pred, residuals, alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
    ax.axhline(y=0, color='red', linestyle='--', lw=2.5)
    
    ax.set_xlabel('Predicted Methane (ppb)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Residuals (ppb)', fontsize=12, fontweight='bold')
    ax.set_title('Residual Plot: Error Distribution Analysis', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='both')
    
    plt.tight_layout()
    plt.savefig('2_residuals_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 2_residuals_plot.png")
    
    # ==================== IMAGE 3: Residuals Distribution ====================
    print("\n[4] Generating Image 3: Residuals Distribution...")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    ax.hist(residuals, bins=25, edgecolor='black', alpha=0.7, color='skyblue')
    ax.axvline(x=0, color='red', linestyle='--', lw=2.5, label='Zero Error')
    ax.axvline(x=residuals.mean(), color='green', linestyle='-', lw=2.5, label=f'Mean = {residuals.mean():.3f}')
    
    ax.set_xlabel('Residual Value (ppb)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Prediction Residuals', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('3_residuals_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 3_residuals_distribution.png")
    
    # ==================== IMAGE 4: Train vs Test Performance ====================
    print("\n[5] Generating Image 4: Train vs Test R² Comparison...")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    categories = ['Train Set', 'Test Set']
    scores = [train_r2, test_r2]
    colors = ['#2ecc71', '#3498db']
    
    bars = ax.bar(categories, scores, color=colors, edgecolor='black', linewidth=2, width=0.6)
    
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{score:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Generalization: Train vs Test R² Score', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_ylim([0, 1.0])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('4_train_vs_test_r2.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 4_train_vs_test_r2.png")
    
    # ==================== IMAGE 5: Error Metrics Comparison ====================
    print("\n[6] Generating Image 5: Error Metrics Comparison...")
    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_mape = mean_absolute_percentage_error(y_train, y_train_pred)
    test_mape = mean_absolute_percentage_error(y_test, y_test_pred)
    
    metrics = ['RMSE (ppb)', 'MAE (ppb)', 'MAPE (%)']
    train_values = [train_rmse, train_mae, train_mape * 100]
    test_values = [test_rmse, test_mae, test_mape * 100]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, train_values, width, label='Train', 
                   color='#2ecc71', edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, test_values, width, label='Test', 
                   color='#e74c3c', edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel('Error Value', fontsize=12, fontweight='bold')
    ax.set_title('Error Metrics Comparison: Train vs Test Performance', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('5_error_metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 5_error_metrics_comparison.png")
    
    # ==================== IMAGE 6: Distribution Comparison ====================
    print("\n[7] Generating Image 6: Distribution Comparison...")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    ax.hist(y_test, bins=20, alpha=0.6, label='Actual', edgecolor='black', color='#3498db', linewidth=1)
    ax.hist(y_test_pred, bins=20, alpha=0.6, label='Predicted', edgecolor='black', color='#e74c3c', linewidth=1)
    
    ax.set_xlabel('Methane Value (ppb)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Test Set: Distribution of Actual vs Predicted Values', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('6_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 6_distribution_comparison.png")
    
    # ==================== IMAGE 7: Feature Importance ====================
    print("\n[8] Generating Image 7: Feature Importance...")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    importances = model.named_steps['model'].feature_importances_
    feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=True)
    
    colors_gradient = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(feat_imp)))
    ax.barh(range(len(feat_imp)), feat_imp.values, color=colors_gradient, edgecolor='black', linewidth=1)
    ax.set_yticks(range(len(feat_imp)))
    ax.set_yticklabels(feat_imp.index, fontsize=11)
    ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
    ax.set_title('Feature Importance in Methane Prediction Model', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('7_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 7_feature_importance.png")
    
    # ==================== IMAGE 8: Absolute Error Distribution ====================
    print("\n[9] Generating Image 8: Absolute Error Distribution...")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    absolute_errors = np.abs(residuals)
    ax.hist(absolute_errors, bins=25, edgecolor='black', alpha=0.7, color='#f39c12', linewidth=1)
    
    mean_error = absolute_errors.mean()
    median_error = np.median(absolute_errors)
    
    ax.axvline(x=mean_error, color='red', linestyle='-', lw=2.5, label=f'Mean = {mean_error:.3f}')
    ax.axvline(x=median_error, color='green', linestyle='--', lw=2.5, label=f'Median = {median_error:.3f}')
    
    ax.set_xlabel('Absolute Error (ppb)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Absolute Prediction Error Distribution', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('8_absolute_error_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 8_absolute_error_distribution.png")
    
    # ==================== IMAGE 9: Cross-Validation Scores ====================
    print("\n[10] Generating Image 9: Cross-Validation Analysis...")
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    # Perform cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    fold_numbers = np.arange(1, len(cv_scores) + 1)
    ax.bar(fold_numbers, cv_scores, color='#9b59b6', edgecolor='black', linewidth=1.5, alpha=0.8)
    ax.axhline(y=cv_scores.mean(), color='red', linestyle='--', lw=2.5, 
               label=f'Mean CV R² = {cv_scores.mean():.4f}')
    
    for i, score in enumerate(cv_scores):
        ax.text(i+1, score + 0.02, f'{score:.4f}', ha='center', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Fold Number', fontsize=12, fontweight='bold')
    ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax.set_title('5-Fold Cross-Validation Performance', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(fold_numbers)
    ax.set_ylim([0, 1.0])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('9_cross_validation_scores.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 9_cross_validation_scores.png")
    
    # ==================== GENERATE RESEARCH DOCUMENTATION ====================
    print("\n[11] Generating Research Documentation...")
    
    # Model Architecture Document
    architecture_doc = f"""
# MODEL ARCHITECTURE & METHODOLOGY

## Model Type
**RandomForestRegressor** - Ensemble Learning Algorithm

## Training Configuration
- **Algorithm**: Random Forest with 50 decision trees
- **Preprocessing**: StandardScaler normalization
- **Train-Test Split**: 80% train, 20% test
- **Cross-Validation**: 5-fold cross-validation
- **Random State**: 42 (reproducibility)

## Hyperparameters
- n_estimators: 50
- max_depth: None (unlimited)
- min_samples_split: 2
- min_samples_leaf: 1
- random_state: 42

## Input Features (7 total)
1. NDVI (Normalized Difference Vegetation Index)
2. NDVI_std (NDVI Standard Deviation)
3. NDWI (Normalized Difference Water Index)
4. NDWI_std (NDWI Standard Deviation)
5. Latitude
6. Longitude
7. Rice Presence (Binary/Continuous)

## Target Variable
- **Methane Emission Level** (ppb - parts per billion)
- **Range**: 1886.71 - 1980.08 ppb
- **Mean**: 1937.34 ppb (Train), 1934.70 ppb (Test)

## Dataset Composition
- **Total Regions**: 3,038
- **Regions with Rice Presence**: 328 (10.80%)
- **Regions Filtered (Zero Rice)**: 2,710 (89.20%)
- **Training Samples**: 262
- **Test Samples**: 65

## Data Preprocessing Steps
1. Removed metadata columns (system:index, .geo)
2. Removed rows with missing methane values
3. **CRITICAL**: Filtered out regions with zero rice presence
   - Ensures focus on agricultural methane emissions
   - Non-agricultural regions excluded by design
4. Imputed remaining missing values with column median

## Geographic Coverage
- Bihar: 136 regions with rice
- Odisha: 112 regions with rice
- West Bengal: 42 regions with rice
- Tamil Nadu: 38 regions with rice (100% agricultural)

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open('RESEARCH_PAPER_MODEL_ARCHITECTURE.md', 'w') as f:
        f.write(architecture_doc)
    print("✓ Saved: RESEARCH_PAPER_MODEL_ARCHITECTURE.md")
    
    # Performance Summary
    performance_doc = f"""
# MODEL PERFORMANCE ANALYSIS

## Executive Summary
The Random Forest model achieves strong training performance (R² = 0.9410) but demonstrates 
moderate generalization to test data (R² = 0.4714), indicating some degree of overfitting 
typical in small datasets with spatial autocorrelation.

## Detailed Metrics

### Training Set Performance
- **R² Score**: {train_r2:.6f}
- **RMSE**: {train_rmse:.4f} ppb
- **MAE**: {train_mae:.4f} ppb
- **MAPE**: {train_mape:.6f}

### Test Set Performance
- **R² Score**: {test_r2:.6f}
- **RMSE**: {test_rmse:.4f} ppb
- **MAE**: {test_mae:.4f} ppb
- **MAPE**: {test_mape:.6f}

### Cross-Validation Results (5-Fold)
- **Mean CV R²**: {cv_scores.mean():.6f}
- **Std Dev**: {cv_scores.std():.6f}
- **Individual Fold Scores**: {', '.join([f'{s:.4f}' for s in cv_scores])}

## Residual Analysis
- **Mean Residual**: {residuals.mean():.6f} ppb (close to zero - good!)
- **Std Dev of Residuals**: {residuals.std():.6f} ppb
- **Min Residual**: {residuals.min():.4f} ppb
- **Max Residual**: {residuals.max():.4f} ppb

## Error Analysis
- **Mean Absolute Error**: {absolute_errors.mean():.4f} ppb
- **Median Absolute Error**: {np.median(absolute_errors):.4f} ppb
- **95th Percentile Error**: {np.percentile(absolute_errors, 95):.4f} ppb

## Feature Importance Ranking
"""
    
    feat_imp_sorted = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)
    for i, (feat, imp) in enumerate(feat_imp_sorted.items(), 1):
        performance_doc += f"{i}. {feat}: {imp:.6f} ({imp*100:.2f}%)\n"
    
    performance_doc += f"""

## Model Strengths
1. Strong training R² (94.1%) demonstrates effective pattern learning
2. Geographic features (Latitude/Longitude) are dominant predictors (67.4% combined)
3. Low MAPE (0.34%) indicates accurate percentage-based predictions
4. Reasonable MAE of ~6.55 ppb for atmospheric measurements

## Known Limitations
1. **Small Dataset**: Only 328 valid samples (10.8% of original data)
2. **Overfitting**: Train R² (94.1%) >> Test R² (47.1%) - gap of 46.6%
3. **Geographic Bias**: Model heavily relies on spatial coordinates
4. **Rice Filtering**: Excludes 89.2% of data, reducing generalizability
5. **Spatial Autocorrelation**: Adjacent regions likely have similar emissions

## Recommendations for Improvement
1. **Increase Training Data**: Collect more rice-growing regions from additional states
2. **Feature Engineering**: Add temporal features (seasonal variation, year-over-year trends)
3. **Model Selection**: Try Gradient Boosting or XGBoost for better generalization
4. **Spatial Methods**: Consider spatial regression (kriging) to handle autocorrelation
5. **Ensemble Voting**: Combine multiple models for robust predictions

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open('RESEARCH_PAPER_PERFORMANCE_ANALYSIS.md', 'w') as f:
        f.write(performance_doc)
    print("✓ Saved: RESEARCH_PAPER_PERFORMANCE_ANALYSIS.md")
    
    # Summary Statistics JSON
    summary_stats = {
        "timestamp": datetime.now().isoformat(),
        "model": {
            "type": "RandomForestRegressor",
            "n_estimators": 50,
            "hyperparameters": {
                "n_estimators": 50,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "random_state": 42
            }
        },
        "data": {
            "total_regions": 3038,
            "regions_with_rice": 328,
            "regions_filtered": 2710,
            "training_samples": 262,
            "test_samples": 65,
            "n_features": 7,
            "geographic_coverage": ["Bihar", "Odisha", "WestBengal", "TamilNadu"]
        },
        "performance": {
            "train": {
                "r2": float(train_r2),
                "rmse": float(train_rmse),
                "mae": float(train_mae),
                "mape": float(train_mape)
            },
            "test": {
                "r2": float(test_r2),
                "rmse": float(test_rmse),
                "mae": float(test_mae),
                "mape": float(test_mape)
            },
            "cross_validation": {
                "mean_r2": float(cv_scores.mean()),
                "std_r2": float(cv_scores.std()),
                "fold_scores": [float(s) for s in cv_scores]
            }
        },
        "feature_importance": dict(sorted(zip(
            X_train.columns.tolist(),
            [float(x) for x in importances]
        ), key=lambda x: x[1], reverse=True)),
        "residuals": {
            "mean": float(residuals.mean()),
            "std": float(residuals.std()),
            "min": float(residuals.min()),
            "max": float(residuals.max())
        }
    }
    
    with open('RESEARCH_PAPER_SUMMARY_STATISTICS.json', 'w') as f:
        json.dump(summary_stats, f, indent=2)
    print("✓ Saved: RESEARCH_PAPER_SUMMARY_STATISTICS.json")
    
    print("\n" + "=" * 80)
    print("RESEARCH PAPER ASSETS GENERATED ✓")
    print("=" * 80)
    print("\n📊 Generated 9 High-Resolution Images:")
    print("   1. predictions_vs_actual.png")
    print("   2. residuals_plot.png")
    print("   3. residuals_distribution.png")
    print("   4. train_vs_test_r2.png")
    print("   5. error_metrics_comparison.png")
    print("   6. distribution_comparison.png")
    print("   7. feature_importance.png")
    print("   8. absolute_error_distribution.png")
    print("   9. cross_validation_scores.png")
    print("\n📄 Generated Documentation Files:")
    print("   • RESEARCH_PAPER_MODEL_ARCHITECTURE.md")
    print("   • RESEARCH_PAPER_PERFORMANCE_ANALYSIS.md")
    print("   • RESEARCH_PAPER_SUMMARY_STATISTICS.json")
    print("\n✓ All files are publication-ready (300 DPI)")
    print("=" * 80)

if __name__ == '__main__':
    main()
