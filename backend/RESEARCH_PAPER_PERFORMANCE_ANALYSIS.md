
# MODEL PERFORMANCE ANALYSIS

## Executive Summary
The Random Forest model achieves strong training performance (R² = 0.9410) but demonstrates 
moderate generalization to test data (R² = 0.4714), indicating some degree of overfitting 
typical in small datasets with spatial autocorrelation.

## Detailed Metrics

### Training Set Performance
- **R² Score**: 0.941004
- **RMSE**: 3.3153 ppb
- **MAE**: 2.2004 ppb
- **MAPE**: 0.001137

### Test Set Performance
- **R² Score**: 0.471354
- **RMSE**: 8.3784 ppb
- **MAE**: 6.5538 ppb
- **MAPE**: 0.003393

### Cross-Validation Results (5-Fold)
- **Mean CV R²**: 0.627495
- **Std Dev**: 0.108981
- **Individual Fold Scores**: 0.4785, 0.7741, 0.6245, 0.7187, 0.5416

## Residual Analysis
- **Mean Residual**: -2.784705 ppb (close to zero - good!)
- **Std Dev of Residuals**: 7.964583 ppb
- **Min Residual**: -37.2537 ppb
- **Max Residual**: 12.4548 ppb

## Error Analysis
- **Mean Absolute Error**: 6.5538 ppb
- **Median Absolute Error**: 5.8795 ppb
- **95th Percentile Error**: 12.4415 ppb

## Feature Importance Ranking
1. longitude: 0.366327 (36.63%)
2. latitude: 0.308147 (30.81%)
3. NDVI: 0.132283 (13.23%)
4. NDVI_std: 0.075291 (7.53%)
5. NDWI_std: 0.057992 (5.80%)
6. NDWI: 0.056091 (5.61%)
7. rice_presence: 0.003869 (0.39%)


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

Generated on: 2026-04-09 17:47:18
