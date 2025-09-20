# src/api.py - FastAPI ML Service for Code Review
import os
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))

# Import our modules
from analyzer import ComplexityAnalyzer
from embedder import CodeEmbedder
from llm_reviewer import LLMReviewer

# Global variables for models
complexity_model = None
code_embedder = None
llm_reviewer = None
analyzer = None

# Model paths
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application lifecycle"""
    # Startup
    global complexity_model, code_embedder, llm_reviewer, analyzer
    
    logger.info("🚀 Starting AI Code Review Agent...")
    
    try:
        # Initialize analyzer
        analyzer = ComplexityAnalyzer()
        logger.info("✅ Code analyzer initialized")
        
        # Load complexity model if available
        complexity_model_path = MODEL_DIR / "complexity_model.pkl"
        if complexity_model_path.exists():
            complexity_model = joblib.load(complexity_model_path)
            logger.info("✅ Complexity model loaded from file")
        else:
            logger.warning("⚠️ Complexity model not found, using fallback scoring")
        
        # Initialize code embedder
        try:
            code_embedder = CodeEmbedder(model_path=str(MODEL_DIR / "embeddings"))
            logger.info("✅ Code embedder initialized")
        except Exception as e:
            logger.warning(f"⚠️ Code embedder initialization failed: {e}")
            code_embedder = None
        
        # Initialize LLM reviewer
        try:
            llm_endpoint = os.getenv("LLM_ENDPOINT", "local")
            api_key = os.getenv("LLM_API_KEY")
            llm_reviewer = LLMReviewer(model_endpoint=llm_endpoint, api_key=api_key)
            logger.info(f"✅ LLM reviewer initialized (endpoint: {llm_endpoint})")
        except Exception as e:
            logger.warning(f"⚠️ LLM reviewer initialization failed: {e}")
            llm_reviewer = None
        
        logger.info("🎉 AI Code Review Agent startup complete!")
        
    except Exception as e:
        logger.error(f"❌ Startup failed: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("🔄 Shutting down AI Code Review Agent...")
    
    if llm_reviewer:
        await llm_reviewer.close()
    
    if code_embedder:
        code_embedder._save_cache()
    
    logger.info("✅ Shutdown complete")

# FastAPI app with lifespan
app = FastAPI(
    title="AI Code Review Agent",
    description="Containerized ML service for intelligent code review using GenAI and traditional ML",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Request/Response models
class CodeReviewRequest(BaseModel):
    code: str = Field(..., description="Code to review", min_length=1)
    language: str = Field(default="python", description="Programming language")
    context: Optional[str] = Field(None, description="Additional context about the code")
    review_level: str = Field(default="standard", description="Review level: basic, standard, thorough")
    include_llm_review: bool = Field(default=True, description="Include LLM-generated review")
    include_similarity: bool = Field(default=False, description="Include similarity analysis")

class CodeReviewResponse(BaseModel):
    complexity_score: float = Field(..., description="Complexity score (0-1, higher = more complex)")
    similarity_score: Optional[float] = Field(None, description="Similarity score if context provided")
    issues: List[Dict[str, Any]] = Field(..., description="List of detected issues")
    suggestions: List[str] = Field(..., description="Improvement suggestions")
    overall_rating: str = Field(..., description="Overall quality rating")
    llm_feedback: Optional[str] = Field(None, description="LLM-generated review")
    analysis_time_ms: int = Field(..., description="Analysis time in milliseconds")

class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}  # Allow model_ fields
    
    status: str
    models_loaded: Dict[str, bool]
    model_details: Dict[str, Any]

class ModelInfoResponse(BaseModel):
    complexity_model: Dict[str, Any]
    embedder: Dict[str, Any]
    llm_reviewer: Dict[str, Any]

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "AI Code Review Agent API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for container orchestration"""
    
    models_loaded = {
        "complexity_model": complexity_model is not None,
        "code_embedder": code_embedder is not None,
        "llm_reviewer": llm_reviewer is not None,
        "analyzer": analyzer is not None
    }
    
    model_info = {
        "complexity_model_path": str(MODEL_DIR / "complexity_model.pkl"),
        "embedder_cache_size": len(code_embedder.cache) if code_embedder else 0,
        "llm_endpoint": llm_reviewer.endpoint if llm_reviewer else "none"
    }
    
    # Determine overall status
    critical_models = ["analyzer"]  # Only analyzer is truly critical
    status = "healthy" if all(models_loaded[model] for model in critical_models) else "degraded"
    
    return HealthResponse(
        status=status,
        models_loaded=models_loaded,
        model_details=model_info
    )

@app.post("/review", response_model=CodeReviewResponse)
async def review_code(request: CodeReviewRequest):
    """Main endpoint for AI-powered code review"""
    
    import time
    start_time = time.time()
    
    try:
        if not analyzer:
            raise HTTPException(status_code=503, detail="Code analyzer not available")
        
        # Step 1: Extract complexity features
        complexity_features = analyzer.extract_features(request.code, request.language)
        
        # Step 2: Compute complexity score
        complexity_score = 0.5  # Default fallback
        if complexity_model is not None:
            try:
                complexity_score = float(complexity_model.predict([complexity_features])[0])
                complexity_score = max(0.0, min(1.0, complexity_score))  # Clamp to [0,1]
            except Exception as e:
                logger.warning(f"Complexity model prediction failed: {e}")
                # Fallback to feature-based scoring
                complexity_score = np.mean(complexity_features)
        else:
            # Simple fallback based on features
            complexity_score = np.mean(complexity_features)
        
        # Step 3: Semantic similarity analysis (if requested and context provided)
        similarity_score = None
        if request.include_similarity and request.context and code_embedder:
            try:
                similarity_score = code_embedder.compute_similarity(request.code, request.context)
            except Exception as e:
                logger.warning(f"Similarity computation failed: {e}")
        
        # Step 4: Static analysis for issues
        issues = analyzer.find_issues(request.code, request.language)
        
        # Step 5: Generate suggestions
        suggestions = analyzer.generate_suggestions(complexity_score, issues)
        
        # Step 6: Calculate overall rating
        overall_rating = _calculate_overall_rating(complexity_score, len(issues), similarity_score)
        
        # Step 7: LLM review (if requested and available)
        llm_feedback = None
        if request.include_llm_review and llm_reviewer:
            try:
                llm_feedback = await llm_reviewer.review_code(
                    code=request.code,
                    context=request.context,
                    complexity_score=complexity_score,
                    issues=issues,
                    level=request.review_level
                )
            except Exception as e:
                logger.warning(f"LLM review failed: {e}")
        
        # Calculate timing
        analysis_time_ms = int((time.time() - start_time) * 1000)
        
        return CodeReviewResponse(
            complexity_score=complexity_score,
            similarity_score=similarity_score,
            issues=issues,
            suggestions=suggestions,
            overall_rating=overall_rating,
            llm_feedback=llm_feedback,
            analysis_time_ms=analysis_time_ms
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Code review failed: {e}")
        raise HTTPException(status_code=500, detail=f"Code review failed: {str(e)}")

@app.get("/models/info", response_model=ModelInfoResponse)
async def model_info():
    """Get detailed information about loaded models"""
    
    complexity_info = {
        "loaded": complexity_model is not None,
        "type": type(complexity_model).__name__ if complexity_model else None,
        "path": str(MODEL_DIR / "complexity_model.pkl")
    }
    
    embedder_info = {
        "loaded": code_embedder is not None,
        "cache_size": len(code_embedder.cache) if code_embedder else 0,
        "model_info": code_embedder.get_model_info() if code_embedder else {}
    }
    
    llm_info = {
        "loaded": llm_reviewer is not None,
        "config": llm_reviewer.get_config() if llm_reviewer else {}
    }
    
    return ModelInfoResponse(
        complexity_model=complexity_info,
        embedder=embedder_info,
        llm_reviewer=llm_info
    )

@app.post("/models/train")
async def trigger_model_training(background_tasks: BackgroundTasks):
    """Trigger model training in the background"""
    
    def train_model():
        """Background task to train the model"""
        try:
            logger.info("Starting model training...")
            # Import training script
            sys.path.append(str(Path(__file__).parent.parent / "scripts"))
            from train_model import train_complexity_model
            
            # Train and save model
            model_path = train_complexity_model(
                data_dir=Path("data/sample_code"),
                output_path=MODEL_DIR / "complexity_model.pkl"
            )
            
            # Reload the model
            global complexity_model
            complexity_model = joblib.load(model_path)
            
            logger.info("Model training completed and loaded")
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
    
    background_tasks.add_task(train_model)
    
    return {
        "message": "Model training started in background",
        "status": "training"
    }

@app.post("/embedder/clear-cache")
async def clear_embedder_cache():
    """Clear the code embedder cache"""
    
    if not code_embedder:
        raise HTTPException(status_code=503, detail="Code embedder not available")
    
    cache_size = len(code_embedder.cache)
    code_embedder.clear_cache()
    
    return {
        "message": f"Cleared {cache_size} cached embeddings",
        "cache_size_before": cache_size,
        "cache_size_after": 0
    }

def _calculate_overall_rating(
    complexity_score: float, 
    issue_count: int, 
    similarity_score: Optional[float]
) -> str:
    """Calculate overall code quality rating"""
    
    # Normalize complexity (0-1 scale, lower is better for rating)
    complexity_penalty = complexity_score
    
    # Issue penalty (scaled)
    issue_penalty = min(issue_count * 0.1, 0.5)  # Cap at 0.5
    
    # Similarity bonus (if available)
    similarity_bonus = 0.0
    if similarity_score is not None:
        # Bonus for high similarity to good context
        similarity_bonus = max(0, (similarity_score - 0.7) * 0.2)
    
    # Calculate final score (0-1 scale, higher is better)
    final_score = 1.0 - complexity_penalty - issue_penalty + similarity_bonus
    final_score = max(0.0, min(1.0, final_score))  # Clamp to [0,1]
    
    # Convert to rating
    if final_score >= 0.8:
        return "excellent"
    elif final_score >= 0.6:
        return "good"
    elif final_score >= 0.4:
        return "fair"
    else:
        return "needs_improvement"

# Add error handlers
from fastapi.responses import JSONResponse

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"error": "Endpoint not found", "path": str(request.url)}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Internal error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )

if __name__ == "__main__":
    import uvicorn
    
    # Development server
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
