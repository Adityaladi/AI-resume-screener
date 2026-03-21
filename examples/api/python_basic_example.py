"""
Basic Python Example - AI Resume Screener API

This script demonstrates basic usage of the AI Resume Screener API
for single resume predictions and job matching.

Prerequisites:
    pip install requests

Environment Variables:
    API_KEY: Your API key (or set directly in the script)
    API_BASE_URL: API base URL (default: http://localhost:5000)
"""

import os
import sys
from pathlib import Path
import requests
from typing import Dict, Any, Optional


# Configuration
API_KEY = os.getenv("API_KEY", "your-api-key-here")
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5000")

# Headers with API key
HEADERS = {
    "X-API-Key": API_KEY,
    "Content-Type": "application/json"
}


def check_health() -> Dict[str, Any]:
    """Check if the API is healthy and models are loaded."""
    print("\n=== Health Check ===")
    
    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5
        )
        response.raise_for_status()
        
        data = response.json()
        print(f"Status: {data['status']}")
        print(f"Models Loaded: {data['models_loaded']}")
        
        return data
        
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        sys.exit(1)


def predict_from_pdf(pdf_path: str) -> Dict[str, Any]:
    """
    Predict job role from a PDF resume.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Prediction response with role and confidence
    """
    print(f"\n=== Predict from PDF: {pdf_path} ===")
    
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        print(f"Error: File not found: {pdf_path}")
        return {}
    
    try:
        # Prepare multipart/form-data request
        files = {
            "file": (pdf_file.name, open(pdf_file, "rb"), "application/pdf")
        }
        
        # Remove Content-Type header to let requests set it with boundary
        headers = {"X-API-Key": API_KEY}
        
        response = requests.post(
            f"{API_BASE_URL}/predict",
            files=files,
            headers=headers,
            timeout=30
        )
        response.raise_for_status()
        
        data = response.json()
        print(f"Predicted Role: {data['predicted_role']}")
        print(f"Confidence: {data['confidence']:.2%}")
        print(f"Processing Time: {data['processing_time_ms']:.2f}ms")
        
        # Show top 3 predictions
        if "top_predictions" in data:
            print("\nTop 3 Predictions:")
            for pred in data["top_predictions"][:3]:
                print(f"  - {pred['role']}: {pred['probability']:.2%}")
        
        return data
        
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        if hasattr(e.response, 'text'):
            print(f"Response: {e.response.text}")
        return {}
    finally:
        if 'files' in locals():
            files['file'][1].close()


def predict_from_text(resume_text: str) -> Dict[str, Any]:
    """
    Predict job role from resume text.
    
    Args:
        resume_text: Resume content as text
        
    Returns:
        Prediction response with role and confidence
    """
    print(f"\n=== Predict from Text ===")
    
    try:
        payload = {"text": resume_text}
        
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=payload,
            headers=HEADERS,
            timeout=30
        )
        response.raise_for_status()
        
        data = response.json()
        print(f"Predicted Role: {data['predicted_role']}")
        print(f"Confidence: {data['confidence']:.2%}")
        print(f"Processing Time: {data['processing_time_ms']:.2f}ms")
        
        return data
        
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        if hasattr(e.response, 'text'):
            print(f"Response: {e.response.text}")
        return {}


def match_resume_with_job(
    resume_text: str,
    job_description: str,
    required_role: Optional[str] = None
) -> Dict[str, Any]:
    """
    Calculate semantic similarity between resume and job description.
    
    Args:
        resume_text: Resume content
        job_description: Job description text
        required_role: Optional required job role
        
    Returns:
        Match response with similarity score
    """
    print(f"\n=== Match Resume with Job ===")
    
    try:
        payload = {
            "resume_text": resume_text,
            "job_description": job_description
        }
        
        if required_role:
            payload["required_role"] = required_role
            print(f"Required Role: {required_role}")
        
        response = requests.post(
            f"{API_BASE_URL}/match",
            json=payload,
            headers=HEADERS,
            timeout=30
        )
        response.raise_for_status()
        
        data = response.json()
        print(f"Match Score: {data['match_score']:.2%}")
        print(f"Match Level: {data['match_level']}")
        print(f"Predicted Role: {data['predicted_role']}")
        print(f"Role Confidence: {data['role_confidence']:.2%}")
        
        if "role_match" in data:
            print(f"Role Match: {data['role_match']}")
        
        print(f"Processing Time: {data['processing_time_ms']:.2f}ms")
        
        return data
        
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        if hasattr(e.response, 'text'):
            print(f"Response: {e.response.text}")
        return {}


def main():
    """Run example demonstrations."""
    print("=" * 60)
    print("AI Resume Screener API - Basic Python Example")
    print("=" * 60)
    
    # 1. Health Check
    health = check_health()
    if not health.get("models_loaded"):
        print("\nError: Models not loaded. Please start the API server.")
        sys.exit(1)
    
    # 2. Predict from PDF (if sample file exists)
    sample_pdf = Path("data/raw/ACCOUNTANT/10183849.pdf")
    if sample_pdf.exists():
        predict_from_pdf(str(sample_pdf))
    else:
        print(f"\nSkipping PDF prediction (file not found: {sample_pdf})")
    
    # 3. Predict from text
    sample_resume = """
    Senior Software Engineer with 8+ years of experience in Python, Java, and cloud technologies.
    
    EXPERIENCE:
    - Led development of microservices architecture using Docker and Kubernetes
    - Designed and implemented RESTful APIs serving 1M+ requests per day
    - Mentored team of 5 junior engineers
    
    SKILLS:
    Python, Java, AWS, Docker, Kubernetes, PostgreSQL, Redis, React
    
    EDUCATION:
    Master of Computer Science, Stanford University, 2015
    """
    predict_from_text(sample_resume)
    
    # 4. Match resume with job description
    job_description = """
    We are looking for a Senior Software Engineer to join our backend team.
    
    Requirements:
    - 5+ years of Python development experience
    - Experience with cloud platforms (AWS/GCP/Azure)
    - Strong knowledge of microservices architecture
    - Experience with containerization (Docker, Kubernetes)
    - Database design and optimization skills
    
    Nice to have:
    - Experience with React or Angular
    - DevOps experience
    - Team leadership experience
    """
    
    match_resume_with_job(
        resume_text=sample_resume,
        job_description=job_description,
        required_role="ENGINEERING"
    )
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
