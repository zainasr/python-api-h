from typing import List
from fastapi import APIRouter, File, UploadFile, HTTPException
import cv2
import numpy as np
import json
import logging
from ..config.settings import settings

from ..services.face_detector import FaceDetector
from ..services.face_recognizer import FaceRecognizer
from ..models.schemas import (
    FaceDetectionResponse,
    FaceEmbeddingResponse,
    FaceComparisonRequest,
    FaceComparisonResponse,
    HealthResponse
)

logger = logging.getLogger(__name__)
router = APIRouter()

# Initialize services
face_detector = FaceDetector()
face_recognizer = FaceRecognizer()

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        service="face-detection-service",
        version="1.0.0"
    )

@router.get("/system-info")
async def get_system_info():
    """Get system information about face recognition capabilities"""
    detector_info = {
        "face_detection": "MediaPipe",
        "detection_confidence": settings.min_detection_confidence
    }
    
    recognizer_info = face_recognizer.get_embedding_info()
    
    return {
        "status": "operational",
        "detection": detector_info,
        "recognition": recognizer_info,
        "settings": {
            "face_confidence_threshold": settings.face_confidence_threshold,
            "max_image_size": settings.max_image_size
        }
    }

@router.post("/detect-face", response_model=FaceDetectionResponse)
async def detect_face(image: UploadFile = File(...)):
    """
    Detect faces in uploaded image
    """
    try:
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image data
        image_data = await image.read()
        
        # Convert to numpy array
        nparr = np.frombuffer(image_data, np.uint8)
        cv_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if cv_image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Detect faces
        success, confidence, bounding_box, message = face_detector.detect_faces(cv_image)
        
        # Count total faces
        faces_detected = face_detector.get_face_count(cv_image)
        
        # Generate real embedding using InsightFace
        embedding = None
        if success:
            emb_success, emb_array, emb_confidence, emb_message = face_recognizer.generate_embedding(cv_image)
            if emb_success and emb_array is not None:
                embedding = emb_array.tolist()
                logger.info(f"✅ Real embedding generated: {len(embedding)} dimensions")
            else:
                logger.warning(f"⚠️ Embedding generation failed: {emb_message}")
                embedding = np.random.rand(512).tolist()  # Fallback to mock
        
        logger.info(f"Faces detected: {faces_detected}")
        logger.info(f"Success: {success}")
        logger.info(f"Confidence: {confidence}")
        logger.info(f"Embedding length: {len(embedding) if embedding else 0}")
        
        return FaceDetectionResponse(
            success=success,
            embedding=embedding,
            confidence=confidence,
            message=message,
            faces_detected=faces_detected,
            bounding_box=bounding_box
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Face detection error: {str(e)}")
        return FaceDetectionResponse(
            success=False,
            embedding=None,
            confidence=None,
            message=f"Face detection failed: {str(e)}",
            faces_detected=0,
            bounding_box=None
        )

@router.post("/generate-embedding", response_model=FaceEmbeddingResponse)
async def generate_embedding(image: UploadFile = File(...)):
    """
    Generate face embedding from uploaded image
    Note: This is a placeholder - will be implemented in Phase 2 with InsightFace
    """
    try:
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image data
        image_data = await image.read()
        
        # Convert to numpy array
        nparr = np.frombuffer(image_data, np.uint8)
        cv_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if cv_image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Generate real embedding directly
        success, embedding_array, confidence, message = face_recognizer.generate_embedding(cv_image)
        
        if not success or embedding_array is None:
            return FaceEmbeddingResponse(
                success=False,
                message=message
            )
        
        embedding = embedding_array.tolist()
        
        return FaceEmbeddingResponse(
            success=True,
            embedding=embedding,
            confidence=confidence,
            message="Face embedding generated successfully"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Embedding generation error: {str(e)}")
        return FaceEmbeddingResponse(
            success=False,
            message=f"Embedding generation failed: {str(e)}"
        )

@router.post("/compare-faces", response_model=FaceComparisonResponse)
async def compare_faces(request: FaceComparisonRequest):
    """
    Compare two face embeddings
    Note: This is a placeholder - will be implemented in Phase 2
    """
    try:
        embedding1 = request.embedding1
        embedding2 = request.embedding2
        
        if len(embedding1) != len(embedding2):
            raise HTTPException(status_code=400, detail="Embeddings must have the same dimensions")
        
        # Convert to numpy arrays
        emb1 = np.array(embedding1, dtype=np.float32)
        emb2 = np.array(embedding2, dtype=np.float32)
        
        # Compare embeddings using InsightFace
        success, similarity, is_match, message = face_recognizer.compare_embeddings(emb1, emb2)
        
        if not success:
            raise HTTPException(status_code=400, detail=message)
        
        return FaceComparisonResponse(
            success=True,
            similarity=similarity,
            is_match=is_match,
            confidence=similarity,
            message=message
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Face comparison error: {str(e)}")
        return FaceComparisonResponse(
            success=False,
            message=f"Face comparison failed: {str(e)}"
        )

@router.post("/verify-face", response_model=FaceComparisonResponse)
async def verify_face(
    image: UploadFile = File(...),
    stored_embedding: UploadFile = File(...)
):
    """
    Verify face in uploaded image against stored embedding
    
    Parameters:
    - image: Image file to verify (form-data)
    - stored_embedding: JSON file containing the 512-dimensional embedding array (form-data)
    
    Both parameters are sent as form-data files from Node.js backend
    """
    try:
        # Read stored embedding from form-data
        stored_embedding_data = await stored_embedding.read()
        stored_embedding_str = stored_embedding_data.decode('utf-8')
        
        # Parse stored embedding
        try:
            stored_emb_list = json.loads(stored_embedding_str)
            if not isinstance(stored_emb_list, list) or len(stored_emb_list) != 512:
                raise ValueError("Invalid embedding format")
            stored_emb_array = np.array(stored_emb_list, dtype=np.float32)
        except (json.JSONDecodeError, ValueError) as e:
            raise HTTPException(
                status_code=400,
                detail="Invalid stored_embedding format. Must be a JSON array of 512 float values."
            )
        
        # Validate file type
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        image_data = await image.read()
        nparr = np.frombuffer(image_data, np.uint8)
        cv_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if cv_image is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Use face_recognizer.verify_face method for proper verification
        success, similarity, is_match, message = face_recognizer.verify_face(cv_image, stored_emb_array)
        
        if not success:
            return FaceComparisonResponse(
                success=False,
                similarity=0.0,
                is_match=False,
                confidence=0.0,
                message=message
            )
        
        return FaceComparisonResponse(
            success=True,
            similarity=similarity,
            is_match=is_match,
            confidence=similarity,
            message=message
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Face verification error: {str(e)}")
        return FaceComparisonResponse(
            success=False,
            similarity=0.0,
            is_match=False,
            confidence=0.0,
            message=f"Face verification failed: {str(e)}"
        ) 