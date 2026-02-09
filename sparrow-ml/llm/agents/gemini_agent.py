"""
Enhanced Gemini API Agent with PDF Support
Author: Gramosoft Integration Team
Description: Provides document extraction with PDF support (converts first page to image)
"""

import os
import json
import base64
import logging
from typing import Dict, Any, Optional, List, Union
from pathlib import Path
import google.generativeai as genai
from PIL import Image
import io

# PDF support
try:
    from pdf2image import convert_from_path
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeminiAgent:
    """
    Agent class for interacting with Google Gemini API
    Supports both images (PNG/JPG) and PDFs (converts first page)
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None, 
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.1,
        max_tokens: int = 8192  # Increased for complex schemas
    ):
        """Initialize Gemini Agent with PDF support"""
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Please set it in .env file or environment variables"
            )
        
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        
        # Initialize model with generation config
        generation_config = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_tokens,
        }
        
        self.model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=generation_config
        )
        
        logger.info(f"✅ Gemini Agent initialized with model: {model_name}")
        if PDF_SUPPORT:
            logger.info("✅ PDF support enabled")
        else:
            logger.warning("⚠️ PDF support disabled (install pdf2image)")
        
    def process_document(
        self,
        file_path: str,
        extraction_schema: Dict[str, Any],
        prompt_template: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process document and extract structured data
        Supports: PNG, JPG, JPEG, PDF (first page)
        """
        try:
            logger.info(f"📄 Processing document: {file_path}")
            
            # Load and prepare image (handles both images and PDFs)
            image = self._load_document(file_path)
            
            # Create extraction prompt
            prompt = self._create_extraction_prompt(extraction_schema, prompt_template)
            
            # Generate response
            logger.info("🤖 Generating response from Gemini API...")
            response = self.model.generate_content([prompt, image])
            
            # Parse and validate response
            extracted_data = self._parse_response(response.text, extraction_schema)
            
            is_valid = self._validate_schema(extracted_data, extraction_schema)
            
            result = {
                "status": "success",
                "data": extracted_data,
                "model": self.model_name,
                "valid": is_valid,
                "confidence": self._calculate_confidence(extracted_data, extraction_schema)
            }
            
            logger.info(f"✅ Extraction completed. Valid: {is_valid}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Extraction failed: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "data": None,
                "valid": False
            }
    
    def _load_document(self, file_path: str) -> Image.Image:
        """
        Load document from file path
        Supports: PNG, JPG, JPEG, PDF (converts first page)
        """
        file_ext = Path(file_path).suffix.lower()
        
        try:
            # Handle PDFs
            if file_ext == '.pdf':
                if not PDF_SUPPORT:
                    raise ValueError(
                        "PDF support not available. Install: pip install pdf2image poppler-utils"
                    )
                
                logger.info("📄 Converting PDF first page to image...")
                images = convert_from_path(file_path, first_page=1, last_page=1)
                
                if not images:
                    raise ValueError("PDF contains no pages")
                
                img = images[0]
                logger.info(f"✅ PDF converted: {img.size}")
            
            # Handle images
            elif file_ext in ['.png', '.jpg', '.jpeg']:
                img = Image.open(file_path)
                logger.info(f"✅ Image loaded: {img.size}")
            
            else:
                raise ValueError(f"Unsupported file type: {file_ext}")
            
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize if too large
            max_dimension = 3072  # Gemini's recommended max
            if max(img.size) > max_dimension:
                ratio = max_dimension / max(img.size)
                new_size = tuple(int(dim * ratio) for dim in img.size)
                img = img.resize(new_size, Image.LANCZOS)
                logger.info(f"📐 Resized to {new_size}")
            
            return img
            
        except Exception as e:
            raise ValueError(f"Failed to load document from {file_path}: {str(e)}")
    
    def _create_extraction_prompt(
        self,
        schema: Dict[str, Any],
        custom_prompt: Optional[str] = None
    ) -> str:
        """Create structured extraction prompt based on schema"""
        
        if custom_prompt:
            # If custom prompt provided, append schema
            return f"""{custom_prompt}

EXTRACTION SCHEMA (JSON format required):
{json.dumps(schema, indent=2)}

CRITICAL INSTRUCTIONS:
1. Extract EXACT values as they appear in the document
2. If a field is not visible, use null
3. Maintain data types strictly
4. Return ONLY valid JSON - no explanations, no markdown
5. For nested structures, preserve the hierarchy
6. For arrays, extract all matching items

Return the extracted data as a JSON object matching the schema above.
"""
        
        # Generate schema-based prompt
        prompt = f"""You are an expert document data extraction system specialized in processing complex invoices and business documents.

Your task is to analyze the provided document image and extract ALL information according to the following detailed schema.

EXTRACTION SCHEMA:
{json.dumps(schema, indent=2)}

CRITICAL EXTRACTION RULES:
1. Extract EXACT values as they appear in the document
2. If a field is not present in the document, use null
3. Maintain the specified data types strictly:
   - Strings: Use "str" or actual text values
   - Numbers: Use numeric values (0, 0.0)
   - Arrays: Extract ALL matching items
4. For nested objects and arrays, preserve the complete structure
5. For financial data (amounts, rates, taxes):
   - Extract numeric values without currency symbols
   - Preserve decimal precision
   - Use 0.0 for missing amounts
6. For dates: Use format as shown in document or ISO format (YYYY-MM-DD)
7. For line items/tables:
   - Extract ALL rows
   - Number them sequentially (Labour-1, Labour-2, Parts-1, Parts-2, etc.)
   - Include all columns

RESPONSE FORMAT:
Return ONLY valid JSON matching the schema structure above.
- NO explanations before or after
- NO markdown code blocks (```json)
- NO comments
- Just the pure JSON object

Begin extraction from the document:
"""
        return prompt
    
    def _parse_response(self, response_text: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Parse LLM response and extract valid JSON"""
        try:
            # Clean response text
            cleaned_text = response_text.strip()
            
            # Remove markdown code blocks if present
            if "```json" in cleaned_text:
                start = cleaned_text.find("```json") + 7
                end = cleaned_text.find("```", start)
                cleaned_text = cleaned_text[start:end].strip()
            elif "```" in cleaned_text:
                start = cleaned_text.find("```") + 3
                end = cleaned_text.find("```", start)
                cleaned_text = cleaned_text[start:end].strip()
            
            # Parse JSON
            data = json.loads(cleaned_text)
            
            # Type coercion based on schema
            data = self._coerce_types(data, schema)
            
            return data
            
        except json.JSONDecodeError as e:
            # Fallback: try to extract JSON using regex
            import re
            # More aggressive JSON extraction for complex nested structures
            json_pattern = r'\{(?:[^{}]|(?:\{[^{}]*\}))*\}'
            matches = re.findall(json_pattern, response_text, re.DOTALL)
            
            if matches:
                # Try the longest match first
                for match in sorted(matches, key=len, reverse=True):
                    try:
                        data = json.loads(match)
                        return self._coerce_types(data, schema)
                    except:
                        continue
            
            logger.error(f"Failed to parse JSON. Response preview: {response_text[:500]}")
            raise ValueError(f"Failed to parse JSON from response: {str(e)}")
    
    def _coerce_types(self, data: Any, schema: Any) -> Any:
        """Recursively coerce extracted data to match schema types"""
        if isinstance(schema, dict) and isinstance(data, dict):
            coerced = {}
            for key, expected_value in schema.items():
                if key not in data:
                    coerced[key] = None
                    continue
                
                actual_value = data[key]
                
                # Recursively handle nested dicts
                if isinstance(expected_value, dict):
                    coerced[key] = self._coerce_types(actual_value, expected_value)
                # Handle arrays
                elif isinstance(expected_value, list):
                    if isinstance(actual_value, list):
                        if len(expected_value) > 0:
                            # Coerce each item in array
                            coerced[key] = [
                                self._coerce_types(item, expected_value[0]) 
                                for item in actual_value
                            ]
                        else:
                            coerced[key] = actual_value
                    else:
                        coerced[key] = [actual_value] if actual_value is not None else []
                # Handle primitives
                else:
                    coerced[key] = self._coerce_primitive(actual_value, expected_value)
            
            return coerced
        
        elif isinstance(schema, list) and isinstance(data, list):
            if len(schema) > 0:
                return [self._coerce_types(item, schema[0]) for item in data]
            return data
        
        else:
            return self._coerce_primitive(data, schema)
    
    def _coerce_primitive(self, actual_value: Any, expected_value: Any) -> Any:
        """Coerce primitive value to expected type"""
        if actual_value is None:
            return None
        
        try:
            if isinstance(expected_value, str):
                return str(actual_value)
            elif isinstance(expected_value, int):
                return int(float(actual_value))
            elif isinstance(expected_value, float):
                return float(actual_value)
            elif isinstance(expected_value, bool):
                return bool(actual_value)
            else:
                return actual_value
        except (ValueError, TypeError):
            return None
    
    def _validate_schema(self, data: Dict[str, Any], schema: Dict[str, Any]) -> bool:
        """Validate extracted data against schema"""
        try:
            # Check if all required keys are present
            for key in schema.keys():
                if key not in data:
                    logger.warning(f"⚠️ Missing key: {key}")
                    return False
            return True
        except:
            return False
    
    def _calculate_confidence(self, data: Dict[str, Any], schema: Dict[str, Any]) -> float:
        """Calculate extraction confidence score"""
        try:
            def count_filled(obj, expected):
                if isinstance(obj, dict) and isinstance(expected, dict):
                    total = len(expected)
                    filled = sum(
                        1 for k in expected.keys() 
                        if k in obj and obj[k] is not None
                    )
                    return filled, total
                return (1 if obj is not None else 0), 1
            
            filled, total = count_filled(data, schema)
            return round(filled / total, 2) if total > 0 else 0.0
        except:
            return 0.0
    
    def analyze_document(self, file_path: str, question: str) -> Dict[str, Any]:
        """Free-form document analysis with custom question"""
        try:
            logger.info(f"💬 Analyzing document with question: {question}")
            
            image = self._load_document(file_path)
            
            prompt = f"""You are a document analysis expert. Carefully examine the provided document and answer the following question accurately and concisely.

QUESTION: {question}

INSTRUCTIONS:
1. Base your answer strictly on the document content
2. Be specific and precise
3. If the information is not in the document, clearly state that
4. Provide relevant details to support your answer

Your answer:
"""
            
            response = self.model.generate_content([prompt, image])
            
            result = {
                "status": "success",
                "question": question,
                "answer": response.text.strip(),
                "model": self.model_name
            }
            
            logger.info("✅ Analysis completed")
            return result
            
        except Exception as e:
            logger.error(f"❌ Analysis failed: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "question": question,
                "answer": None
            }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model configuration info"""
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "pdf_support": PDF_SUPPORT,
            "status": "active"
        }


# Test function
def test_gemini_agent():
    """Test Gemini Agent initialization"""
    try:
        agent = GeminiAgent()
        info = agent.get_model_info()
        
        print("✅ Gemini Agent initialized successfully!")
        print(f"📋 Model: {info['model_name']}")
        print(f"🌡️ Temperature: {info['temperature']}")
        print(f"🎯 Max Tokens: {info['max_tokens']}")
        print(f"📄 PDF Support: {'✅ Yes' if info['pdf_support'] else '❌ No'}")
        
        return agent
    except Exception as e:
        print(f"❌ Failed: {str(e)}")
        return None


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    test_gemini_agent()