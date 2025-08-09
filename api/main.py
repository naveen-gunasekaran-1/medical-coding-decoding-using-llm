"""
FastAPI application for ICD-10 LLM deployment.

This module provides a production-ready API for ICD-10 code prediction
with Redis caching, health checks, and comprehensive error handling.
"""

import os
import json
import logging
import time
from typing import List, Dict, Any, Optional
from pathlib import Path

import redis
import uvicorn
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import torch

# Add project root to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.icd10_model import ICD10Model, ICD10ClassificationModel
from api.models import PredictionRequest, PredictionResponse, HealthResponse

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="ICD-10 LLM API",
    description="API for predicting ICD-10 codes from medical text descriptions",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
model = None
redis_client = None
model_config = None


class ICD10Predictor:
    """
    ICD-10 prediction service with caching and error handling.
    """
    
    def __init__(self, model_path: str, config: Dict[str, Any]):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to the trained model
            config: Model configuration
        """
        self.model_path = model_path
        self.config = config
        self.model = None
        self.redis_client = None
        self.is_loaded = False
        
        logger.info(f"Initialized ICD-10 predictor with model: {model_path}")
    
    def load_model(self):
        """Load the trained model."""
        try:
            task_type = self.config.get("task_type", "generation")
            
            if task_type == "classification":
                self.model = ICD10ClassificationModel()
            else:
                self.model = ICD10Model()
            
            self.model.load_model(self.model_path, task_type=task_type)
            self.is_loaded = True
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def setup_redis(self, redis_url: str = "redis://localhost:6379"):
        """Setup Redis connection for caching."""
        try:
            self.redis_client = redis.from_url(redis_url, decode_responses=True)
            # Test connection
            self.redis_client.ping()
            logger.info("Redis connection established")
            
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}")
            self.redis_client = None
    
    def _generate_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        import hashlib
        text_hash = hashlib.md5(text.encode()).hexdigest()
        return f"icd10_prediction:{text_hash}"
    
    def predict(self, text: str, use_cache: bool = True) -> Dict[str, Any]:
        """
        Predict ICD-10 code for given text.
        
        Args:
            text: Medical text description
            use_cache: Whether to use Redis caching
            
        Returns:
            Dictionary with prediction results
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        
        # Check cache first
        if use_cache and self.redis_client:
            cache_key = self._generate_cache_key(text)
            cached_result = self.redis_client.get(cache_key)
            
            if cached_result:
                result = json.loads(cached_result)
                result["cached"] = True
                result["inference_time"] = 0.0
                return result
        
        # Make prediction
        try:
            icd_code = self.model.predict_icd_code(text)
            
            inference_time = time.time() - start_time
            
            result = {
                "icd_code": icd_code,
                "text": text,
                "confidence": 0.95,  # Placeholder confidence score
                "inference_time": inference_time,
                "cached": False,
                "model_info": self.model.get_model_info()
            }
            
            # Cache result
            if use_cache and self.redis_client:
                cache_key = self._generate_cache_key(text)
                self.redis_client.setex(
                    cache_key, 
                    3600,  # Cache for 1 hour
                    json.dumps(result)
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def predict_batch(self, texts: List[str], use_cache: bool = True) -> List[Dict[str, Any]]:
        """
        Predict ICD-10 codes for a batch of texts.
        
        Args:
            texts: List of medical text descriptions
            use_cache: Whether to use Redis caching
            
        Returns:
            List of prediction results
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        
        # Check cache for each text
        results = []
        uncached_texts = []
        uncached_indices = []
        
        for i, text in enumerate(texts):
            if use_cache and self.redis_client:
                cache_key = self._generate_cache_key(text)
                cached_result = self.redis_client.get(cache_key)
                
                if cached_result:
                    result = json.loads(cached_result)
                    result["cached"] = True
                    result["inference_time"] = 0.0
                    results.append(result)
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i)
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Make predictions for uncached texts
        if uncached_texts:
            try:
                icd_codes = self.model.predict_icd_codes_batch(uncached_texts)
                
                batch_inference_time = time.time() - start_time
                per_text_time = batch_inference_time / len(uncached_texts)
                
                for i, (text, icd_code) in enumerate(zip(uncached_texts, icd_codes)):
                    result = {
                        "icd_code": icd_code,
                        "text": text,
                        "confidence": 0.95,  # Placeholder confidence score
                        "inference_time": per_text_time,
                        "cached": False,
                        "model_info": self.model.get_model_info()
                    }
                    
                    # Cache result
                    if use_cache and self.redis_client:
                        cache_key = self._generate_cache_key(text)
                        self.redis_client.setex(
                            cache_key, 
                            3600,  # Cache for 1 hour
                            json.dumps(result)
                        )
                    
                    results.insert(uncached_indices[i], result)
                    
            except Exception as e:
                logger.error(f"Batch prediction failed: {e}")
                raise
        
        return results


# Initialize predictor
predictor = None


def get_predictor() -> ICD10Predictor:
    """Get the predictor instance."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    global predictor, model_config
    
    try:
        # Load configuration
        config_path = os.getenv("MODEL_CONFIG", "configs/api_config.json")
        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                model_config = json.load(f)
        else:
            # Default configuration
            model_config = {
                "model_path": "models/best_model",
                "task_type": "generation",
                "redis_url": "redis://localhost:6379",
                "use_cache": True,
                "max_batch_size": 32
            }
        
        # Initialize predictor
        predictor = ICD10Predictor(
            model_path=model_config["model_path"],
            config=model_config
        )
        
        # Load model
        predictor.load_model()
        
        # Setup Redis
        redis_url = model_config.get("redis_url", "redis://localhost:6379")
        predictor.setup_redis(redis_url)
        
        logger.info("Application startup completed")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "ICD-10 LLM API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Check model status
        model_status = "healthy" if predictor and predictor.is_loaded else "unhealthy"
        
        # Check Redis status
        redis_status = "healthy"
        if predictor and predictor.redis_client:
            try:
                predictor.redis_client.ping()
            except:
                redis_status = "unhealthy"
        else:
            redis_status = "not_configured"
        
        return HealthResponse(
            status="healthy",
            model_status=model_status,
            redis_status=redis_status,
            timestamp=time.time()
        )
        
    except Exception as e:
        return HealthResponse(
            status="unhealthy",
            model_status="error",
            redis_status="error",
            timestamp=time.time(),
            error=str(e)
        )


@app.post("/predict", response_model=PredictionResponse)
async def predict_icd_code(
    request: PredictionRequest,
    predictor: ICD10Predictor = Depends(get_predictor)
):
    """
    Predict ICD-10 code for a single text.
    
    Args:
        request: Prediction request
        predictor: Predictor instance
        
    Returns:
        Prediction response
    """
    try:
        result = predictor.predict(
            text=request.text,
            use_cache=request.use_cache if hasattr(request, 'use_cache') else True
        )
        
        return PredictionResponse(
            icd_code=result["icd_code"],
            text=result["text"],
            confidence=result["confidence"],
            inference_time=result["inference_time"],
            cached=result["cached"],
            model_info=result["model_info"]
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_icd_codes_batch(
    request: List[PredictionRequest],
    predictor: ICD10Predictor = Depends(get_predictor)
):
    """
    Predict ICD-10 codes for multiple texts.
    
    Args:
        request: List of prediction requests
        predictor: Predictor instance
        
    Returns:
        List of prediction responses
    """
    try:
        # Limit batch size
        max_batch_size = model_config.get("max_batch_size", 32)
        if len(request) > max_batch_size:
            raise HTTPException(
                status_code=400, 
                detail=f"Batch size exceeds maximum of {max_batch_size}"
            )
        
        # Extract texts
        texts = [req.text for req in request]
        use_cache = getattr(request[0], 'use_cache', True) if request else True
        
        # Make predictions
        results = predictor.predict_batch(texts, use_cache=use_cache)
        
        # Convert to response format
        responses = []
        for result in results:
            responses.append(PredictionResponse(
                icd_code=result["icd_code"],
                text=result["text"],
                confidence=result["confidence"],
                inference_time=result["inference_time"],
                cached=result["cached"],
                model_info=result["model_info"]
            ))
        
        return responses
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info")
async def get_model_info(predictor: ICD10Predictor = Depends(get_predictor)):
    """Get model information."""
    try:
        return predictor.model.get_model_info()
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/cache/clear")
async def clear_cache(predictor: ICD10Predictor = Depends(get_predictor)):
    """Clear Redis cache."""
    try:
        if predictor.redis_client:
            # Clear all ICD-10 prediction cache keys
            keys = predictor.redis_client.keys("icd10_prediction:*")
            if keys:
                predictor.redis_client.delete(*keys)
            
            return {"message": f"Cleared {len(keys)} cache entries"}
        else:
            return {"message": "Redis not configured"}
            
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cache/stats")
async def get_cache_stats(predictor: ICD10Predictor = Depends(get_predictor)):
    """Get cache statistics."""
    try:
        if predictor.redis_client:
            keys = predictor.redis_client.keys("icd10_prediction:*")
            return {
                "total_cache_entries": len(keys),
                "cache_size_mb": len(keys) * 0.001,  # Rough estimate
                "redis_connected": True
            }
        else:
            return {
                "total_cache_entries": 0,
                "cache_size_mb": 0,
                "redis_connected": False
            }
            
    except Exception as e:
        logger.error(f"Failed to get cache stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    ) 