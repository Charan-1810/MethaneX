from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import joblib
import pandas as pd
import io
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Methane Prediction API", description="API to predict Methane levels based on satellite observations")

# Fixed CORS configuration - read from environment or use defaults
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
if ENVIRONMENT == "production":
    # Production: read from env variable
    ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "").split(",")
else:
    # Development: allow localhost
    ALLOWED_ORIGINS = [
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Rate limiting configuration
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

# File size limits
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Attempt to load model on startup
# Use absolute path based on script location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
try:
    model = joblib.load(MODEL_PATH)
    logger.info(f"✓ Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    model = None
    logger.error(f"✗ Error: Could not load model from {MODEL_PATH}")
    logger.error(f"  Details: {e}")
    logger.error(f"  Please ensure model.pkl exists in the backend directory")

# Load training data and calculate methane percentiles for quartile-based classification
def load_training_thresholds():
    """Load all training data and calculate 25th, 50th, 75th percentiles for methane."""
    try:
        # Use absolute paths based on project structure
        project_root = os.path.dirname(BASE_DIR)
        csv_dir = os.path.join(project_root, 'TRAINING DATA CSVS')
        
        bihar = pd.read_csv(os.path.join(csv_dir, 'Bihar_Methane_Clean_Final.csv'))
        odisha = pd.read_csv(os.path.join(csv_dir, 'Odisha_Methane_Clean_Final.csv'))
        wb = pd.read_csv(os.path.join(csv_dir, 'WestBengal_Methane_Clean_Final.csv'))
        tn = pd.read_csv(os.path.join(csv_dir, 'TamilNadu_Methane_Clean_Final.csv'))
        
        all_data = pd.concat([bihar, odisha, wb, tn], ignore_index=True)
        
        # Calculate quartiles
        q25 = all_data['methane'].quantile(0.25)
        q50 = all_data['methane'].quantile(0.50)
        q75 = all_data['methane'].quantile(0.75)
        
        logger.info(f"Methane Quartile Thresholds (ppb):")
        logger.info(f"  25th percentile (Low-Medium): {q25:.2f}")
        logger.info(f"  50th percentile (Medium-High): {q50:.2f}")
        logger.info(f"  75th percentile (High-Critical): {q75:.2f}")
        
        return {"q25": q25, "q50": q50, "q75": q75}
    except Exception as e:
        logger.error(f"✗ Error: Could not load training data. Error: {e}")
        logger.error(f"  Expected path: {os.path.join(os.path.dirname(BASE_DIR), 'TRAINING DATA CSVS')}")
        logger.info(f"  Using fallback thresholds")
        # Fallback thresholds if data not found
        return {"q25": 1920, "q50": 1937, "q75": 1950}

METHANE_THRESHOLDS = load_training_thresholds()

# Risk Protocol Configuration with colors and policies
RISK_PROTOCOL_CONFIG = {
    "percentiles": {
        "p25": METHANE_THRESHOLDS['q25'],
        "p50": METHANE_THRESHOLDS['q50'],
        "p75": METHANE_THRESHOLDS['q75']
    },
    "risk_categories": {
        "Low": {
            "threshold_max": METHANE_THRESHOLDS['q25'],
            "color": "#2ecc71"  # Green
        },
        "Medium": {
            "threshold_max": METHANE_THRESHOLDS['q50'],
            "color": "#f39c12"  # Orange
        },
        "High": {
            "threshold_max": METHANE_THRESHOLDS['q75'],
            "color": "#e74c3c"  # Red
        },
        "Critical": {
            "threshold_max": None,  # No upper limit (infinity)
            "color": "#c0392b"  # Dark Red
        }
    },
    "policies": {
        "Low": {
            "action": "Monitor",
            "priority": "LOW"
        },
        "Medium": {
            "action": "Alert",
            "priority": "MEDIUM"
        },
        "High": {
            "action": "Intervention",
            "priority": "HIGH"
        },
        "Critical": {
            "action": "Emergency Alert",
            "priority": "CRITICAL"
        }
    }
}

def classify_risk_protocol(value):
    """Classify methane emission risk using quartile-based thresholds (Low, Medium, High, Critical).
    
    Risk Protocol Classification (based on methane ppb quartiles):
    - Low: < 25th percentile (0-25%)
    - Medium: 25th-50th percentile (25-50%)
    - High: 50th-75th percentile (50-75%)
    - Critical: > 75th percentile (75-100%)
    """
    if value < METHANE_THRESHOLDS['q25']:
        return "Low"
    elif value < METHANE_THRESHOLDS['q50']:
        return "Medium"
    elif value < METHANE_THRESHOLDS['q75']:
        return "High"
    else:
        return "Critical"

def get_state_from_coordinates(latitude, longitude):
    """Determine state based on latitude and longitude."""
    lat = float(latitude)
    lon = float(longitude)
    
    # Define approximate bounding boxes for each state
    # Bihar: 24°-28°N, 82°-88°E
    if 24 <= lat <= 28 and 82 <= lon <= 88:
        return "Bihar"
    
    # Odisha: 17°-22°N, 81°-87°E
    elif 17 <= lat <= 22 and 81 <= lon <= 87:
        return "Odisha"
    
    # West Bengal: 21°-27°N, 86°-90°E
    elif 21 <= lat <= 27 and 86 <= lon <= 90:
        return "West Bengal"
    
    # Tamil Nadu: 8°-13°N, 77°-80°E
    elif 8 <= lat <= 13 and 77 <= lon <= 80:
        return "Tamil Nadu"
    
    else:
        return "Unknown"

class FeatureInput(BaseModel):
    NDVI: float = Field(..., ge=-1, le=1, description="Must be between -1 and 1")
    NDVI_std: float = Field(..., ge=0, le=1, description="Must be between 0 and 1")
    NDWI: float = Field(..., ge=-1, le=1, description="Must be between -1 and 1")
    NDWI_std: float = Field(..., ge=0, le=1, description="Must be between 0 and 1")
    latitude: float = Field(..., ge=8, le=28, description="Must be between 8 and 28 (India)")
    longitude: float = Field(..., ge=77, le=90, description="Must be between 77 and 90 (India)")
    rice_presence: float = Field(..., ge=0, le=1, description="Must be between 0 and 1")
    
    @field_validator('latitude')
    @classmethod
    def validate_latitude(cls, v):
        if not (8 <= v <= 28):
            raise ValueError('Latitude must be between 8°N and 28°N for India')
        return v
    
    @field_validator('longitude')
    @classmethod
    def validate_longitude(cls, v):
        if not (77 <= v <= 90):
            raise ValueError('Longitude must be between 77°E and 90°E for India')
        return v

@app.post("/predict")
@limiter.limit("30/minute")
def predict_methane(request: Request, features: FeatureInput):
    logger.info(f"Prediction request received: NDVI={features.NDVI}, LAT={features.latitude}, LON={features.longitude}")
    
    if model is None:
        logger.error("Model not loaded when prediction requested")
        raise HTTPException(status_code=500, detail="Model is not loaded on the server. Train the model first.")
        
    # Convert incoming dict to a dataframe to maintain column order / names expected by pipeline
    input_data = pd.DataFrame([features.model_dump()])
    
    try:
        prediction = model.predict(input_data)
        methane_val = float(prediction[0])
        risk_protocol = classify_risk_protocol(methane_val)
        
        # Get risk category details
        risk_details = RISK_PROTOCOL_CONFIG['risk_categories'][risk_protocol]
        policy = RISK_PROTOCOL_CONFIG['policies'][risk_protocol]
        
        logger.info(f"Prediction successful: methane={methane_val:.2f}, risk={risk_protocol}")
        
        return {
            "features": features.model_dump(), 
            "methane_prediction": methane_val,
            "risk_protocol": risk_protocol,
            "risk_protocol_config": RISK_PROTOCOL_CONFIG,
            "risk_details": {
                "category": risk_protocol,
                "color": risk_details["color"],
                "action": policy["action"],
                "priority": policy["priority"]
            }
        }
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/bulk_predict")
@limiter.limit("5/minute")
async def bulk_predict(request: Request, file: UploadFile = File(...)):
    logger.info(f"Bulk prediction request: file={file.filename}, content_type={file.content_type}")
    
    if model is None:
        logger.error("Model not loaded when bulk prediction requested")
        raise HTTPException(status_code=500, detail="Model is not loaded on the server.")
    
    # Validate file type
    if not file.filename or not file.filename.endswith('.csv'):
        logger.warning(f"Invalid file type attempted: {file.filename}")
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV.")
    
    try:
        contents = await file.read()
        
        # Validate file size
        if len(contents) > MAX_FILE_SIZE:
            file_size_mb = len(contents) / 1024 / 1024
            logger.warning(f"File too large: {file_size_mb:.2f} MB (max 10 MB)")
            raise HTTPException(
                status_code=413, 
                detail=f"File too large: {file_size_mb:.2f} MB. Maximum allowed size is 10 MB."
            )
        
        df = pd.read_csv(io.BytesIO(contents))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error reading CSV: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {str(e)}")
    
    logger.info(f"CSV loaded: {len(df)} rows with columns: {list(df.columns)}")
        
    # Case insensitive column matching
    cols = df.columns
    col_map = {}
    for c in cols:
        cl = c.lower().strip()
        if 'ndvi_std' in cl or 'ndvi_stddev' in cl:
            col_map[c] = 'NDVI_std'
        elif 'ndvi' in cl:
            col_map[c] = 'NDVI'
        elif 'ndwi_std' in cl or 'ndwi_stddev' in cl:
            col_map[c] = 'NDWI_std'
        elif 'ndwi' in cl:
            col_map[c] = 'NDWI'
        elif 'lat' in cl:
            col_map[c] = 'latitude'
        elif 'lon' in cl:
            col_map[c] = 'longitude'
        elif 'rice' in cl:
            col_map[c] = 'rice_presence'
        
    df = df.rename(columns=col_map)
    required = ['NDVI', 'NDVI_std', 'NDWI', 'NDWI_std', 'latitude', 'longitude', 'rice_presence']
    
    missing_cols = [req for req in required if req not in df.columns]
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"Missing required columns: {missing_cols}. Found: {list(df.columns)}")
                
    # Clean up dataset
    df_clean = df[required].copy()
    
    # IMPORTANT: Filter out regions with zero rice presence before any predictions
    initial_count = len(df_clean)
    df_clean = df_clean[df_clean['rice_presence'] != 0]
    df_clean = df_clean.reset_index(drop=True)  # Reset index immediately after filtering
    filtered_count = len(df_clean)
    
    if filtered_count == 0:
        logger.error(f"No valid regions: all {initial_count} rows had zero rice presence")
        raise HTTPException(status_code=400, detail=f"No valid regions found. All {initial_count} rows had zero rice presence.")
    
    if filtered_count < initial_count:
        logger.info(f"Filtered: removed {initial_count - filtered_count} zero-rice regions, {filtered_count} remaining")
    
    # Fill remaining missing with 0 safely
    df_clean = df_clean.fillna(0)
    logger.info(f"Starting predictions for {len(df_clean)} regions...")
    
    try:
        predictions = model.predict(df_clean)
    except Exception as e:
        logger.error(f"Prediction engine failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction engine failed: {str(e)}")
        
    results = []
    
    # Process logic per row - use enumerate to get consistent indices
    for i, (idx, row) in enumerate(df_clean.iterrows()):
        val = float(predictions[i])  # Use enumeration index, not dataframe index
        risk_protocol = classify_risk_protocol(val)
        
        # Get risk category details
        risk_details = RISK_PROTOCOL_CONFIG['risk_categories'][risk_protocol]
        policy = RISK_PROTOCOL_CONFIG['policies'][risk_protocol]
        
        ndwi_val = float(row['NDWI'])
        flood_level = "High" if ndwi_val > -0.2 else "Medium" if ndwi_val > -0.5 else "Low"
        
        suggestion = "General monitoring"
        if flood_level == "High" and risk_protocol == "High":
            suggestion = "AWD irrigation"
        elif flood_level == "Medium" and risk_protocol == "Medium":
            suggestion = "Mid-season drainage"
        elif flood_level == "High" and risk_protocol == "Low":
            suggestion = "Water monitoring"
        elif flood_level == "Low" and risk_protocol == "High":
            suggestion = "Fertilizer/straw management"
        
        lat = float(row['latitude'])
        lon = float(row['longitude'])
        state = get_state_from_coordinates(lat, lon)
            
        results.append({
            "latitude": lat,
            "longitude": lon,
            "state": state,
            "ndvi": float(row["NDVI"]),
            "ndvi_std": float(row["NDVI_std"]),
            "ndwi": float(row["NDWI"]),
            "ndwi_std": float(row["NDWI_std"]),
            "rice_presence": float(row["rice_presence"]),
            "methane_value": val,
            "risk_protocol": risk_protocol,
            "risk_details": {
                "color": risk_details["color"],
                "action": policy["action"],
                "priority": policy["priority"]
            },
            "flood_level": flood_level,
            "suggestion": suggestion
        })
    
    # Rank by methane value desc
    results.sort(key=lambda x: x['methane_value'], reverse=True)
    for i, r in enumerate(results):
        r['rank'] = i + 1
    
    logger.info(f"Bulk processing complete: {len(results)} regions processed successfully")
    return {
        "total_regions": len(results),
        "risk_protocol_config": RISK_PROTOCOL_CONFIG,
        "results": results
    }

@app.get("/")
def read_root():
    logger.info("Root endpoint accessed")
    return {"message": "Methane Prediction API is up and running. Use POST /predict or /bulk_predict."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

