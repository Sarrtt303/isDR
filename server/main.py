from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import io
import logging
import os
from pathlib import Path
import traceback
import cv2

# Try importing TensorFlow/Keras with fallback
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
    TENSORFLOW_AVAILABLE = True
except ImportError as e:
    print(f"TensorFlow import error: {e}")
    TENSORFLOW_AVAILABLE = False
    
# Try importing PIL
try:
    from PIL import Image, ImageOps
    PIL_AVAILABLE = True
except ImportError as e:
    print(f"PIL import error: {e}")
    PIL_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="DR Predictor API",
    description="Diabetic Retinopathy Detection API using Deep Learning",
    version="1.0.0"
)

# CORS middleware with more specific configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],  # More specific origins
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Global variables
model = None
MODEL_PATH = "../models/ResNet152_1(228).h5"
TARGET_SIZE = (228, 228)  # Standard ResNet input size

# Define class names (APTOS DR dataset has 5 classes)
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

# Severity descriptions for better user understanding
CLASS_DESCRIPTIONS = {
    "No DR": "No signs of diabetic retinopathy detected.",
    "Mild": "Mild non-proliferative diabetic retinopathy. Regular monitoring recommended.",
    "Moderate": "Moderate non-proliferative diabetic retinopathy. Medical follow-up advised.",
    "Severe": "Severe non-proliferative diabetic retinopathy. Immediate medical attention required.",
    "Proliferative DR": "Proliferative diabetic retinopathy. Urgent medical intervention needed."
}

def load_model_safely():
    """Load the ML model with proper error handling"""
    global model
    
    # Check dependencies first
    if not TENSORFLOW_AVAILABLE:
        logger.error("TensorFlow is not available. Please install: pip install tensorflow")
        return False
        
    if not PIL_AVAILABLE:
        logger.error("PIL is not available. Please install: pip install Pillow")
        return False
    
    try:
        model_path = Path(MODEL_PATH)
        if not model_path.exists():
            logger.error(f"Model file not found at {MODEL_PATH}")
            logger.info(f"Current working directory: {os.getcwd()}")
            logger.info(f"Looking for model at: {model_path.absolute()}")
            return False
            
        logger.info(f"Loading model from {MODEL_PATH}")
        model = load_model(MODEL_PATH)
        logger.info("Model loaded successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.error(f"Full traceback: {traceback.format_exc()}")
        return False

def preprocess_image(img: Image.Image) -> np.ndarray:
    """
    Preprocess the image for model prediction with improved handling
    - Matches the training preprocessing:
      Grayscale → CLAHE → Gaussian + Median filters → RGB dispersion → Resize → Normalize
    """
    if not PIL_AVAILABLE:
        raise HTTPException(status_code=500, detail="PIL not available for image processing")
        
    try:
        # Convert to RGB if not already
        if img.mode != 'RGB':
            img = img.convert('RGB')

         # Resize image to target size
        img = img.resize(TARGET_SIZE, Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS)
        # --- Convert to NumPy array for preprocessing ---
        img_np = np.array(img)

        # --- Step 1: Grayscale ---
        img_gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        # --- Step 2: CLAHE (adaptive histogram equalization) ---
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_clahe = clahe.apply(img_gray)

        # --- Step 3: Gaussian blur ---
        img_blur = cv2.GaussianBlur(img_clahe, (5, 5), 0)

        # --- Step 4: Median filter ---
        img_median = cv2.medianBlur(img_blur, 3)

        # --- Step 5: RGB dispersion (replicate single channel into 3 channels) ---
        img_processed = cv2.merge([img_median, img_median, img_median])

        # --- Step 6: Resize to target size using PIL style ---
        img_processed = Image.fromarray(img_processed)
        img_processed = img_processed.resize(
            TARGET_SIZE, 
            Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS
        )

        # --- Step 7: Convert to array and normalize ---
        if TENSORFLOW_AVAILABLE:
            x = image.img_to_array(img_processed)
        else:
            x = np.array(img_processed)

        x = np.expand_dims(x, axis=0)
        x = x / 255.0  # Normalize to [0,1] range
        
        return x

    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=400, detail=f"Image preprocessing failed: {str(e)}")

def validate_image(file: UploadFile) -> None:
    """Validate uploaded image file"""
    # Check file size (max 10MB)
    max_size = 10 * 1024 * 1024  # 10MB
    if hasattr(file, 'size') and file.size > max_size:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10MB.")
    
    # Check content type
    allowed_types = ['image/jpeg', 'image/jpg', 'image/png', 'image/bmp']
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Allowed types: {', '.join(allowed_types)}"
        )

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    if not load_model_safely():
        logger.warning("Model could not be loaded. Predictions will not be available.")

@app.get("/")
def home():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    return {
        "message": "DR Predictor Backend is running 🚀",
        "status": "healthy",
        "model_status": model_status,
        "version": "1.0.0",
        "tensorflow_available": TENSORFLOW_AVAILABLE,
        "pil_available": PIL_AVAILABLE,
        "current_directory": str(Path.cwd()),
        "model_path_exists": Path(MODEL_PATH).exists()
    }

@app.get("/health")
def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "target_size": TARGET_SIZE,
        "classes": CLASSES
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict diabetic retinopathy from retinal image
    """
    logger.info(f"Received prediction request for file: {file.filename}")
    
    # Check dependencies
    if not TENSORFLOW_AVAILABLE:
        raise HTTPException(status_code=500, detail="TensorFlow not available. Please install tensorflow.")
    
    if not PIL_AVAILABLE:
        raise HTTPException(status_code=500, detail="PIL not available. Please install Pillow.")
    
    # Check if model is loaded
    if model is None:
        logger.error("Model is not loaded")
        raise HTTPException(
            status_code=503, 
            detail="Model not available. Please check server logs."
        )
    
    try:
        # Validate the uploaded file
        validate_image(file)
        
        # Read and process the image
        logger.info(f"Processing file: {file.filename}, type: {file.content_type}")
        
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        logger.info(f"File size: {len(contents)} bytes")
        
        # Open and preprocess image
        img = Image.open(io.BytesIO(contents))
        logger.info(f"Image mode: {img.mode}, size: {img.size}")
        
        x = preprocess_image(img)
        logger.info(f"Preprocessed image shape: {x.shape}")
        
        # Make prediction
        logger.info("Making prediction...")
        preds = model.predict(x, verbose=0)
        logger.info(f"Raw predictions: {preds}")
        
        # Get results
        class_idx = np.argmax(preds[0])
        confidence = float(np.max(preds[0]))
        predicted_class = CLASSES[class_idx]
        
        # Get all class probabilities for detailed response
        all_probabilities = {
            CLASSES[i]: float(preds[0][i] * 100) 
            for i in range(len(CLASSES))
        }
        
        logger.info(f"Prediction: {predicted_class}, Confidence: {confidence:.2%}")
        
        return {
            "success": True,
            "class": predicted_class,
            "confidence": round(confidence * 100, 2),
            "description": CLASS_DESCRIPTIONS.get(predicted_class, ""),
            "all_probabilities": all_probabilities,
            "filename": file.filename
        }
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(f"Full traceback: {traceback.format_exc()}")
        raise HTTPException(
            status_code=500, 
            detail=f"Internal server error during prediction: {str(e)}"
        )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {str(exc)}")
    logger.error(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "detail": str(exc)
        }
    )

if __name__ == "__main__":
    import uvicorn
    
    # Check if model exists before starting
    if not Path(MODEL_PATH).exists():
        logger.warning(f"Model file not found at {MODEL_PATH}. Server will start but predictions won't work.")
    
    uvicorn.run(
        "main:app", 
        host="127.0.0.1", 
        port=8000, 
        reload=True,
        log_level="info"
    )