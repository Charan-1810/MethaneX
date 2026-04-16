import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
import os
import json

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_data(states):
    """Load data from all 4 states"""
    dfs = []
    base_path = '/Users/charanl/Desktop/SEM6/AISD/JK/TRAINING DATA CSVS'
    for state in states:
        path = os.path.join(base_path, f'{state}_Methane_Clean_Final.csv')
        df = pd.read_csv(path)
        dfs.append(df)
    full_df = pd.concat(dfs, ignore_index=True)
    return full_df

def preprocess(df):
    """Preprocess the dataset"""
    cols_to_drop = ['system:index', '.geo']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    df = df.dropna(subset=['methane'])
    
    initial_count = len(df)
    if 'rice_presence' in df.columns:
        df = df[df['rice_presence'] != 0]
        removed_count = initial_count - len(df)
        if removed_count > 0:
            print(f"Removed {removed_count} regions with zero rice presence")
    
    df = df.fillna(df.median())
    X = df.drop(columns=['methane'])
    y = df['methane']
    return X, y

def main():
    print("=" * 80)
    print("MODEL ANALYSIS AND METRICS REPORT")
    print("=" * 80)
    
    # Load model
    print("\n[1] Loading Model...")
    try:
        model = joblib.load('best_model.pkl')
        print("✓ Model loaded successfully from best_model.pkl")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return
    
    # Determine model type
    model_type = type(model.named_steps['model']).__name__
    print(f"✓ Model Type: {model_type}")
    
    # Load and prepare data
    print("\n[2] Loading Training Data...")
    all_states = ['Bihar', 'Odisha', 'WestBengal', 'TamilNadu']
    df_combined = load_data(all_states)
    X, y = preprocess(df_combined)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Test set: {X_test.shape[0]} samples")
    print(f"✓ Total features: {X.shape[1]}")
    
    # Generate predictions
    print("\n[3] Generating Predictions...")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    print("✓ Predictions generated")
    
    # Calculate metrics
    print("\n[4] Calculating Metrics...")
    metrics = {
        'Train Metrics': {
            'R² Score': r2_score(y_train, y_train_pred),
            'RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'MAE': mean_absolute_error(y_train, y_train_pred),
            'MAPE': mean_absolute_percentage_error(y_train, y_train_pred),
            'Mean Prediction': np.mean(y_train_pred),
            'Std Prediction': np.std(y_train_pred)
        },
        'Test Metrics': {
            'R² Score': r2_score(y_test, y_test_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'MAE': mean_absolute_error(y_test, y_test_pred),
            'MAPE': mean_absolute_percentage_error(y_test, y_test_pred),
            'Mean Prediction': np.mean(y_test_pred),
            'Std Prediction': np.std(y_test_pred)
        },
        'Target Statistics': {
            'Train Mean': y_train.mean(),
            'Train Std': y_train.std(),
            'Train Min': y_train.min(),
            'Train Max': y_train.max(),
            'Test Mean': y_test.mean(),
            'Test Std': y_test.std(),
            'Test Min': y_test.min(),
            'Test Max': y_test.max()
        }
    }
    
    # Print metrics
    print("\n📊 TRAIN METRICS:")
    for metric, value in metrics['Train Metrics'].items():
        print(f"   {metric}: {value:.6f}")
    
    print("\n📊 TEST METRICS:")
    for metric, value in metrics['Test Metrics'].items():
        print(f"   {metric}: {value:.6f}")
    
    print("\n📊 TARGET STATISTICS:")
    print(f"   Train - Mean: {metrics['Target Statistics']['Train Mean']:.2f}, Std: {metrics['Target Statistics']['Train Std']:.2f}")
    print(f"   Train - Range: [{metrics['Target Statistics']['Train Min']:.2f}, {metrics['Target Statistics']['Train Max']:.2f}]")
    print(f"   Test - Mean: {metrics['Target Statistics']['Test Mean']:.2f}, Std: {metrics['Target Statistics']['Test Std']:.2f}")
    print(f"   Test - Range: [{metrics['Target Statistics']['Test Min']:.2f}, {metrics['Target Statistics']['Test Max']:.2f}]")
    
    # Feature importance
    print("\n[5] Extracting Feature Importance...")
    try:
        if hasattr(model.named_steps['model'], 'feature_importances_'):
            importances = model.named_steps['model'].feature_importances_
            feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)
            print("\n📈 TOP 10 MOST IMPORTANT FEATURES:")
            for i, (feat, imp) in enumerate(feat_imp.head(10).items(), 1):
                print(f"   {i:2d}. {feat:20s}: {imp:.6f}")
        else:
            print("✗ Model does not have feature importances")
            feat_imp = None
    except Exception as e:
        print(f"✗ Could not extract features: {e}")
        feat_imp = None
    
    # Model hyperparameters
    print("\n[6] Model Hyperparameters...")
    print(f"   Model Info: {model}")
    
    # Generate visualizations
    print("\n[7] Generating Visualizations...")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(f'{model_type} Model - Comprehensive Analysis Report', fontsize=20, fontweight='bold')
    
    # 1. Predictions vs Actual (Test Set)
    ax1 = plt.subplot(3, 3, 1)
    ax1.scatter(y_test, y_test_pred, alpha=0.5, s=20)
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax1.set_xlabel('Actual Methane (ppb)', fontsize=10)
    ax1.set_ylabel('Predicted Methane (ppb)', fontsize=10)
    ax1.set_title(f'Test Set: Predictions vs Actual\nR² = {metrics["Test Metrics"]["R² Score"]:.4f}', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Residuals Plot
    residuals_test = y_test - y_test_pred
    ax2 = plt.subplot(3, 3, 2)
    ax2.scatter(y_test_pred, residuals_test, alpha=0.5, s=20)
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel('Predicted Methane (ppb)', fontsize=10)
    ax2.set_ylabel('Residuals', fontsize=10)
    ax2.set_title('Test Set: Residuals Plot\n(Should be randomly around 0)', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. Residuals Distribution
    ax3 = plt.subplot(3, 3, 3)
    ax3.hist(residuals_test, bins=30, edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='r', linestyle='--', lw=2)
    ax3.set_xlabel('Residual Value', fontsize=10)
    ax3.set_ylabel('Frequency', fontsize=10)
    ax3.set_title(f'Test Residuals Distribution\nMean: {residuals_test.mean():.4f}, Std: {residuals_test.std():.4f}', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Train vs Test R² Score
    ax4 = plt.subplot(3, 3, 4)
    scores = ['Train R²', 'Test R²']
    values = [metrics['Train Metrics']['R² Score'], metrics['Test Metrics']['R² Score']]
    bars = ax4.bar(scores, values, color=['#2ecc71', '#3498db'], alpha=0.8, edgecolor='black', linewidth=2)
    ax4.set_ylabel('R² Score', fontsize=10)
    ax4.set_title('Model Performance: Train vs Test', fontsize=11, fontweight='bold')
    ax4.set_ylim([0, 1])
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Error Metrics Comparison
    ax5 = plt.subplot(3, 3, 5)
    error_metrics = ['RMSE', 'MAE', 'MAPE']
    train_errors = [metrics['Train Metrics']['RMSE'], metrics['Train Metrics']['MAE'], metrics['Train Metrics']['MAPE']]
    test_errors = [metrics['Test Metrics']['RMSE'], metrics['Test Metrics']['MAE'], metrics['Test Metrics']['MAPE']]
    
    x = np.arange(len(error_metrics))
    width = 0.35
    
    bars1 = ax5.bar(x - width/2, train_errors, width, label='Train', alpha=0.8, edgecolor='black')
    bars2 = ax5.bar(x + width/2, test_errors, width, label='Test', alpha=0.8, edgecolor='black')
    
    ax5.set_ylabel('Error Value', fontsize=10)
    ax5.set_title('Error Metrics Comparison', fontsize=11, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels(error_metrics)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Distribution of Actual vs Predicted
    ax6 = plt.subplot(3, 3, 6)
    ax6.hist(y_test, bins=30, alpha=0.6, label='Actual', edgecolor='black')
    ax6.hist(y_test_pred, bins=30, alpha=0.6, label='Predicted', edgecolor='black')
    ax6.set_xlabel('Methane Value (ppb)', fontsize=10)
    ax6.set_ylabel('Frequency', fontsize=10)
    ax6.set_title('Test Set: Distribution Comparison', fontsize=11, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. Feature Importance (if available)
    ax7 = plt.subplot(3, 3, 7)
    if feat_imp is not None:
        top_feat = feat_imp.head(10)
        ax7.barh(range(len(top_feat)), top_feat.values, alpha=0.8, edgecolor='black')
        ax7.set_yticks(range(len(top_feat)))
        ax7.set_yticklabels(top_feat.index, fontsize=9)
        ax7.set_xlabel('Importance Score', fontsize=10)
        ax7.set_title('Top 10 Feature Importances', fontsize=11, fontweight='bold')
        ax7.grid(True, alpha=0.3, axis='x')
    else:
        ax7.text(0.5, 0.5, 'Feature Importance\nNot Available', ha='center', va='center', fontsize=12)
        ax7.set_xlim([0, 1])
        ax7.set_ylim([0, 1])
    
    # 8. Error Distribution by Magnitude
    ax8 = plt.subplot(3, 3, 8)
    error_magnitude = np.abs(residuals_test)
    ax8.hist(error_magnitude, bins=30, edgecolor='black', alpha=0.7, color='coral')
    ax8.set_xlabel('Absolute Error (ppb)', fontsize=10)
    ax8.set_ylabel('Frequency', fontsize=10)
    ax8.set_title(f'Absolute Error Distribution\nMean: {error_magnitude.mean():.4f}, Median: {np.median(error_magnitude):.4f}', fontsize=11, fontweight='bold')
    ax8.grid(True, alpha=0.3)
    
    # 9. Metrics Summary Table
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    
    summary_data = [
        ['Metric', 'Value'],
        ['Model Type', model_type],
        ['Train Samples', f'{X_train.shape[0]:,}'],
        ['Test Samples', f'{X_test.shape[0]:,}'],
        ['Features', f'{X.shape[1]}'],
        ['Train R²', f'{metrics["Train Metrics"]["R² Score"]:.4f}'],
        ['Test R²', f'{metrics["Test Metrics"]["R² Score"]:.4f}'],
        ['Test RMSE', f'{metrics["Test Metrics"]["RMSE"]:.4f}'],
        ['Test MAE', f'{metrics["Test Metrics"]["MAE"]:.4f}'],
        ['Test MAPE', f'{metrics["Test Metrics"]["MAPE"]:.4f}'],
    ]
    
    table = ax9.table(cellText=summary_data, cellLoc='center', loc='center',
                     colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(summary_data)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
            else:
                table[(i, j)].set_facecolor('#ffffff')
    
    ax9.set_title('Model Summary', fontsize=11, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('model_metrics_report.png', dpi=300, bbox_inches='tight')
    print("✓ Comprehensive metrics report saved as 'model_metrics_report.png'")
    
    # Save metrics to JSON
    print("\n[8] Saving Metrics to JSON...")
    metrics_json = {
        'model_type': model_type,
        'train_metrics': {k: float(v) for k, v in metrics['Train Metrics'].items()},
        'test_metrics': {k: float(v) for k, v in metrics['Test Metrics'].items()},
        'target_statistics': {k: float(v) for k, v in metrics['Target Statistics'].items()},
        'data_info': {
            'train_samples': int(X_train.shape[0]),
            'test_samples': int(X_test.shape[0]),
            'total_features': int(X.shape[1]),
            'feature_names': X.columns.tolist()
        }
    }
    
    if feat_imp is not None:
        metrics_json['feature_importance'] = {
            feat: float(imp) for feat, imp in feat_imp.items()
        }
    
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics_json, f, indent=2)
    print("✓ Metrics saved to 'model_metrics.json'")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE ✓")
    print("=" * 80)
    print("\nGenerated Files:")
    print("  1. model_metrics_report.png - Comprehensive visualization with 9 subplots")
    print("  2. model_metrics.json - Detailed metrics in JSON format")

if __name__ == '__main__':
    main()
