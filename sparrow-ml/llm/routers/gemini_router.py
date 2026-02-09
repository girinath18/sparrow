"""
FastAPI Router for Gemini-based document processing
Provides endpoints parallel to existing Sparrow pipelines
"""

import os
import tempfile
import json
from typing import Dict, Any, Optional
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agents.gemini_agent import GeminiAgent


# Create router
router = APIRouter(
    prefix="/api/v1/sparrow-gemini",
    tags=["Gemini Pipeline"]
)


# Pydantic models for request/response
class ExtractionResponse(BaseModel):
    status: str
    data: Optional[Dict[str, Any]]
    model: str
    valid: bool
    error: Optional[str] = None


class AnalysisResponse(BaseModel):
    status: str
    question: str
    answer: str
    model: str
    error: Optional[str] = None


# Initialize Gemini Agent (singleton pattern)
_gemini_agent: Optional[GeminiAgent] = None

def get_gemini_agent() -> GeminiAgent:
    """Get or create Gemini Agent instance"""
    global _gemini_agent
    if _gemini_agent is None:
        _gemini_agent = GeminiAgent()
    return _gemini_agent


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        agent = get_gemini_agent()
        return {
            "status": "healthy",
            "service": "Sparrow Gemini Pipeline",
            "model": agent.model_name
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")


@router.post("/extract", response_model=ExtractionResponse)
async def extract_data(
    file: UploadFile = File(..., description="Document file (image/PDF)"),
    schema: str = Form(..., description="JSON schema for extraction"),
    prompt: Optional[str] = Form(None, description="Custom extraction prompt")
):
    """
    Extract structured data from document using Gemini API
    
    Args:
        file: Uploaded document (PNG, JPG, PDF)
        schema: JSON schema defining fields to extract
        prompt: Optional custom prompt for extraction
        
    Returns:
        Extracted structured data
        
    Example:
        schema: '{"invoice_number": "str", "date": "str", "total": 0.0}'
    """
    temp_file = None
    
    try:
        # Parse schema
        try:
            schema_dict = json.loads(schema)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON schema format")
        
        # Save uploaded file to temp location
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix)
        content = await file.read()
        temp_file.write(content)
        temp_file.close()
        
        # Process with Gemini
        agent = get_gemini_agent()
        result = agent.process_document(
            file_path=temp_file.name,
            extraction_schema=schema_dict,
            prompt_template=prompt
        )
        
        return JSONResponse(content=result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # Cleanup temp file
        if temp_file and os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_document(
    file: UploadFile = File(..., description="Document file (image/PDF)"),
    question: str = Form(..., description="Question to ask about the document")
):
    """
    Free-form document analysis with custom question
    
    Args:
        file: Uploaded document
        question: Question to ask about the document
        
    Returns:
        Analysis result with answer
        
    Example:
        question: "What is the total amount on this invoice?"
    """
    temp_file = None
    
    try:
        # Save uploaded file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix)
        content = await file.read()
        temp_file.write(content)
        temp_file.close()
        
        # Analyze with Gemini
        agent = get_gemini_agent()
        result = agent.analyze_document(
            file_path=temp_file.name,
            question=question
        )
        
        return JSONResponse(content=result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if temp_file and os.path.exists(temp_file.name):
            os.unlink(temp_file.name)


@router.post("/batch-extract")
async def batch_extract_data(
    files: list[UploadFile] = File(..., description="Multiple documents"),
    schema: str = Form(..., description="JSON schema for extraction")
):
    """
    Batch extraction from multiple documents
    
    Args:
        files: List of uploaded documents
        schema: JSON schema for extraction
        
    Returns:
        List of extraction results
    """
    try:
        schema_dict = json.loads(schema)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON schema format")
    
    agent = get_gemini_agent()
    results = []
    
    for file in files:
        temp_file = None
        try:
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix)
            content = await file.read()
            temp_file.write(content)
            temp_file.close()
            
            result = agent.process_document(
                file_path=temp_file.name,
                extraction_schema=schema_dict
            )
            result["filename"] = file.filename
            results.append(result)
            
        except Exception as e:
            results.append({
                "filename": file.filename,
                "status": "error",
                "error": str(e)
            })
        
        finally:
            if temp_file and os.path.exists(temp_file.name):
                os.unlink(temp_file.name)
    
    return JSONResponse(content={"results": results, "total": len(results)})


@router.get("/models")
async def list_available_models():
    """List available Gemini models"""
    return {
        "models": [
            {
                "name": "gemini-2.5-flash",
                "description": "Fast, efficient multimodal model",
                "status": "active"
            },
            {
                "name": "gemini-1.5-pro",
                "description": "Advanced reasoning model",
                "status": "available"
            }
        ]
    }
