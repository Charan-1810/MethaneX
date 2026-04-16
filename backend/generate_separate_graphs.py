import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
import os

# Set style for better visualizations
plt.style.use('seaborn-v0_8-whitegrid')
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
    print("GENERATING 9 SEPARATE MODEL METRIC IMAGES")
    print("=" * 80)
    
    # Load model
    print("\n[Loading Model...]")
    model = joblib.load('best_model.pkl')
    model_type = type(model.named_steps['model']).__name__
    print(f"✓ Model Type: {model_type}")
    
    # Load and prepare data
    print("[Loading Training Data...]")
    all_states = ['Bihar', 'Odisha', 'WestBengal', 'TamilNadu']
    df_combined = load_data(all_states)
    X, y = preprocess(df_combined)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Generate predictions
    print("[Generating Predictions...]")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'train_r2': r2_score(y_train, y_train_pred),
        'test_r2': r2_score(y_test, y_test_pred),
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'train_mae': mean_absolute_error(y_train, y_train_pred),
        'test_mae': mean_absolute_error(y_test, y_test_pred),
        'train_mape': mean_absolute_percentage_error(y_train, y_train_pred),
        'test_mape': mean_absolute_percentage_error(y_test, y_test_pred),
    }
    
    residuals_test = y_test - y_test_pred
    residuals_train = y_train - y_train_pred
    
    # Extract feature importance
    if hasattr(model.named_steps['model'], 'feature_importances_'):
        importances = model.named_steps['model'].feature_importances_
        feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)
    else:
        feat_imp = None
    
    output_dir = '/Users/charanl/Desktop/SEM6/AISD/JK/backend/model_graphs'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n[Generating Images in {output_dir}...]")
    
    # ===== IMAGE 1: Predictions vs Actual (Test Set) =====
    print("1. Generating Predictions vs Actual (Test Set)...")
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(y_test, y_test_pred, alpha=0.6, s=100, edgecolors='black', linewidth=1)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=3, label='Perfect Prediction')
    ax.set_xlabel('Actual Methane (ppb)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Predicted Methane (ppb)', fontsize=14, fontweight='bold')
    ax.set_title(f'Test Set: Predictions vs Actual\nR² Score: {metrics["test_r2"]:.4f}', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_predictions_vs_actual.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== IMAGE 2: Residuals Plot (Test Set) =====
    print("2. Generating Residuals Plot (Test Set)...")
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(y_test_pred, residuals_test, alpha=0.6, s=100, edgecolors='black', linewidth=1, color='coral')
    ax.axhline(y=0, color='r', linestyle='--', lw=3)
    ax.set_xlabel('Predicted Methane (ppb)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Residuals (ppb)', fontsize=14, fontweight='bold')
    ax.set_title('Test Set: Residuals Plot\n(Should be randomly distributed around 0)', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/2_residuals_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== IMAGE 3: Residuals Distribution =====
    print("3. Generating Residuals Distribution...")
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.hist(residuals_test, bins=25, edgecolor='black', alpha=0.8, color='steelblue')
    ax.axvline(x=0, color='r', linestyle='--', lw=3)
    ax.set_xlabel('Residual Value (ppb)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    ax.set_title(f'Test Residuals Distribution\nMean: {residuals_test.mean():.4f}, Std: {residuals_test.std():.4f}', 
                 fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/3_residuals_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== IMAGE 4: Train vs Test R² Score =====
    print("4. Generating Train vs Test R² Score...")
    fig, ax = plt.subplots(figsize=(12, 9))
    scores = ['Train R²', 'Test R²']
    values = [metrics['train_r2'], metrics['test_r2']]
    colors = ['#2ecc71', '#3498db']
    bars = ax.bar(scores, values, color=colors, alpha=0.85, edgecolor='black', linewidth=2)
    ax.set_ylabel('R² Score', fontsize=14, fontweight='bold')
    ax.set_title('Model Performance: Train vs Test R² Score', fontsize=16, fontweight='bold')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/4_train_vs_test_r2.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== IMAGE 5: Error Metrics Comparison =====
    print("5. Generating Error Metrics Comparison...")
    fig, ax = plt.subplots(figsize=(12, 9))
    error_metrics = ['RMSE', 'MAE', 'MAPE']
    train_errors = [metrics['train_rmse'], metrics['train_mae'], metrics['train_mape']]
    test_errors = [metrics['test_rmse'], metrics['test_mae'], metrics['test_mape']]
    
    x = np.arange(len(error_metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, train_errors, width, label='Train', alpha=0.85, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x + width/2, test_errors, width, label='Test', alpha=0.85, edgecolor='black', linewidth=1.5)
    
    ax.set_ylabel('Error Value', fontsize=14, fontweight='bold')
    ax.set_title('Error Metrics Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(error_metrics, fontsize=12, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/5_error_metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== IMAGE 6: Distribution Comparison =====
    print("6. Generating Distribution Comparison...")
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.hist(y_test, bins=25, alpha=0.6, label='Actual', edgecolor='black', color='steelblue')
    ax.hist(y_test_pred, bins=25, alpha=0.6, label='Predicted', edgecolor='black', color='coral')
    ax.set_xlabel('Methane Value (ppb)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    ax.set_title('Test Set: Actual vs Predicted Distribution', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/6_distribution_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== IMAGE 7: Feature Importance =====
    print("7. Generating Feature Importance...")
    fig, ax = plt.subplots(figsize=(12, 9))
    if feat_imp is not None:
        top_feat = feat_imp.head(10)
        colors_bar = plt.cm.viridis(np.linspace(0, 1, len(top_feat)))
        ax.barh(range(len(top_feat)), top_feat.values, alpha=0.85, edgecolor='black', linewidth=1.5, color=colors_bar)
        ax.set_yticks(range(len(top_feat)))
        ax.set_yticklabels(top_feat.index, fontsize=12, fontweight='bold')
        ax.set_xlabel('Importance Score', fontsize=14, fontweight='bold')
        ax.set_title('Top 10 Feature Importances', fontsize=16, fontweight='bold')
    else:
        ax.text(0.5, 0.5, 'Feature Importance\nNot Available', ha='center', va='center', fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/7_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== IMAGE 8: Absolute Error Distribution =====
    print("8. Generating Absolute Error Distribution...")
    fig, ax = plt.subplots(figsize=(12, 9))
    error_magnitude = np.abs(residuals_test)
    ax.hist(error_magnitude, bins=25, edgecolor='black', alpha=0.8, color='#e74c3c')
    ax.axvline(x=error_magnitude.mean(), color='darkred', linestyle='--', lw=3, label=f'Mean: {error_magnitude.mean():.4f}')
    ax.axvline(x=np.median(error_magnitude), color='darkblue', linestyle='--', lw=3, label=f'Median: {np.median(error_magnitude):.4f}')
    ax.set_xlabel('Absolute Error (ppb)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    ax.set_title('Absolute Error Distribution', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/8_absolute_error_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===== IMAGE 9: Model Performance Summary Table =====
    print("9. Generating Model Summary Table...")
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.axis('tight')
    ax.axis('off')
    
    summary_data = [
        ['Metric', 'Value'],
        ['Model Type', model_type],
        ['Train Samples', f'{X_train.shape[0]:,}'],
        ['Test Samples', f'{X_test.shape[0]:,}'],
        ['Total Features', f'{X.shape[1]}'],
        ['', ''],
        ['Train R² Score', f'{metrics["train_r2"]:.4f}'],
        ['Test R² Score', f'{metrics["test_r2"]:.4f}'],
        ['', ''],
        ['Train RMSE', f'{metrics["train_rmse"]:.4f}'],
        ['Test RMSE', f'{metrics["test_rmse"]:.4f}'],
        ['', ''],
        ['Train MAE', f'{metrics["train_mae"]:.4f}'],
        ['Test MAE', f'{metrics["test_mae"]:.4f}'],
        ['', ''],
        ['Train MAPE', f'{metrics["train_mape"]:.4f}'],
        ['Test MAPE', f'{metrics["test_mape"]:.4f}'],
    ]
    
    table = ax.table(cellText=summary_data, cellLoc='center', loc='center',
                     colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white', fontsize=13)
    
    # Style data rows
    for i in range(1, len(summary_data)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
            else:
                table[(i, j)].set_facecolor('#ffffff')
            if summary_data[i][0] == '':
                table[(i, j)].set_facecolor('#d5dbdb')
            table[(i, j)].set_text_props(fontsize=11)
    
    plt.title('Model Performance Summary', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/9_model_summary_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n" + "=" * 80)
    print("✓ ALL 9 IMAGES GENERATED SUCCESSFULLY!")
    print("=" * 80)
    print(f"\nImages saved in: {output_dir}")
    print("\nGenerated Files:")
    print("  1. 1_predictions_vs_actual.png - Scatter plot of predictions vs actual values")
    print("  2. 2_residuals_plot.png - Residuals distribution across predictions")
    print("  3. 3_residuals_distribution.png - Histogram of residuals")
    print("  4. 4_train_vs_test_r2.png - Bar chart comparing R² scores")
    print("  5. 5_error_metrics_comparison.png - RMSE, MAE, MAPE comparison")
    print("  6. 6_distribution_comparison.png - Actual vs Predicted distribution")
    print("  7. 7_feature_importance.png - Bar chart of top 10 features")
    print("  8. 8_absolute_error_distribution.png - Histogram of absolute errors")
    print("  9. 9_model_summary_table.png - Summary statistics table")
    print("\n" + "=" * 80)

if __name__ == '__main__':
    main()
