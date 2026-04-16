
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

Generated on: 2026-04-09 17:47:18
