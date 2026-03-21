"""
Python SDK Example - AI Resume Screener API

This script demonstrates using the ResumeScreenerClient SDK class
for easier API interaction with connection pooling and error handling.

Prerequisites:
    pip install requests

Environment Variables:
    API_KEY: Your API key (or set directly in the script)
    API_BASE_URL: API base URL (default: http://localhost:5000)
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class ResumeScreenerClient:
    """
    Python SDK client for AI Resume Screener API.
    
    Features:
    - Connection pooling for better performance
    - Automatic retry logic with exponential backoff
    - Rate limit handling
    - Type hints for better IDE support
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str = "http://localhost:5000",
        timeout: int = 30,
        max_retries: int = 3
    ):
        """
        Initialize the Resume Screener client.
        
        Args:
            api_key: Your API key
            base_url: API base URL
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        
        # Create session with connection pooling
        self.session = requests.Session()
        
        # Configure retry strategy
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,  # 1, 2, 4 seconds
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST"]
        )
        
        adapter = HTTPAdapter(
            max_retries=retry_strategy,
            pool_connections=10,
            pool_maxsize=20
        )
        
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # Set default headers
        self.session.headers.update({
            "X-API-Key": self.api_key,
            "User-Agent": "ResumeScreenerClient/1.0"
        })
    
    def health_check(self) -> Dict[str, Any]:
        """
        Check API health status.
        
        Returns:
            Health status response
            
        Raises:
            requests.exceptions.RequestException: If request fails
        """
        response = self.session.get(
            f"{self.base_url}/health",
            timeout=5
        )
        response.raise_for_status()
        return response.json()
    
    def predict_role(
        self,
        file_path: Optional[str] = None,
        text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Predict job role from resume.
        
        Args:
            file_path: Path to PDF file (mutually exclusive with text)
            text: Resume text content (mutually exclusive with file_path)
            
        Returns:
            Prediction response with role and confidence
            
        Raises:
            ValueError: If both or neither file_path and text are provided
            requests.exceptions.RequestException: If request fails
        """
        if (file_path is None and text is None) or \
           (file_path is not None and text is not None):
            raise ValueError("Provide either file_path or text, not both")
        
        if file_path:
            # Upload PDF file
            pdf_file = Path(file_path)
            if not pdf_file.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            
            with open(pdf_file, "rb") as f:
                files = {
                    "file": (pdf_file.name, f, "application/pdf")
                }
                response = self.session.post(
                    f"{self.base_url}/predict",
                    files=files,
                    timeout=self.timeout
                )
        else:
            # Send text content
            self.session.headers.update({"Content-Type": "application/json"})
            response = self.session.post(
                f"{self.base_url}/predict",
                json={"text": text},
                timeout=self.timeout
            )
        
        response.raise_for_status()
        return response.json()
    
    def match_resume(
        self,
        resume_text: str,
        job_description: str,
        required_role: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Calculate semantic similarity between resume and job.
        
        Args:
            resume_text: Resume content
            job_description: Job description text
            required_role: Optional required job role
            
        Returns:
            Match response with similarity score
            
        Raises:
            requests.exceptions.RequestException: If request fails
        """
        payload = {
            "resume_text": resume_text,
            "job_description": job_description
        }
        
        if required_role:
            payload["required_role"] = required_role
        
        self.session.headers.update({"Content-Type": "application/json"})
        response = self.session.post(
            f"{self.base_url}/match",
            json=payload,
            timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()
    
    def batch_process(
        self,
        file_paths: Optional[List[str]] = None,
        zip_path: Optional[str] = None,
        job_description: Optional[str] = None,
        required_role: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process multiple resumes in batch.
        
        Args:
            file_paths: List of PDF file paths (max 50)
            zip_path: Path to ZIP file containing PDFs (max 100)
            job_description: Optional job description for matching
            required_role: Optional required job role
            
        Returns:
            Batch processing results
            
        Raises:
            ValueError: If both or neither file_paths and zip_path are provided
            requests.exceptions.RequestException: If request fails
        """
        if (file_paths is None and zip_path is None) or \
           (file_paths is not None and zip_path is not None):
            raise ValueError("Provide either file_paths or zip_path, not both")
        
        files_to_upload = {}
        data = {}
        
        if file_paths:
            if len(file_paths) > 50:
                raise ValueError("Maximum 50 files allowed")
            
            # Open all files
            opened_files = []
            for idx, file_path in enumerate(file_paths):
                pdf_file = Path(file_path)
                if not pdf_file.exists():
                    # Close already opened files
                    for f in opened_files:
                        f.close()
                    raise FileNotFoundError(f"File not found: {file_path}")
                
                f = open(pdf_file, "rb")
                opened_files.append(f)
                files_to_upload[f"files"] = (pdf_file.name, f, "application/pdf")
            
            try:
                if job_description:
                    data["job_description"] = job_description
                if required_role:
                    data["required_role"] = required_role
                
                response = self.session.post(
                    f"{self.base_url}/batch",
                    files=files_to_upload,
                    data=data,
                    timeout=self.timeout * 2  # Longer timeout for batch
                )
                response.raise_for_status()
                return response.json()
            finally:
                # Always close files
                for f in opened_files:
                    f.close()
        
        else:  # zip_path
            zip_file = Path(zip_path)
            if not zip_file.exists():
                raise FileNotFoundError(f"File not found: {zip_path}")
            
            with open(zip_file, "rb") as f:
                files_to_upload["zip_file"] = (zip_file.name, f, "application/zip")
                
                if job_description:
                    data["job_description"] = job_description
                if required_role:
                    data["required_role"] = required_role
                
                response = self.session.post(
                    f"{self.base_url}/batch",
                    files=files_to_upload,
                    data=data,
                    timeout=self.timeout * 3  # Even longer for ZIP
                )
            
            response.raise_for_status()
            return response.json()
    
    def close(self):
        """Close the session and release resources."""
        self.session.close()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def main():
    """Run SDK example demonstrations."""
    print("=" * 60)
    print("AI Resume Screener API - Python SDK Example")
    print("=" * 60)
    
    # Configuration
    API_KEY = os.getenv("API_KEY", "your-api-key-here")
    API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5000")
    
    # Use context manager for automatic cleanup
    with ResumeScreenerClient(api_key=API_KEY, base_url=API_BASE_URL) as client:
        
        # 1. Health Check
        print("\n=== Health Check ===")
        try:
            health = client.health_check()
            print(f"Status: {health['status']}")
            print(f"Models Loaded: {health['models_loaded']}")
            
            if not health.get("models_loaded"):
                print("\nError: Models not loaded. Please start the API server.")
                sys.exit(1)
        except requests.exceptions.RequestException as e:
            print(f"Error: {e}")
            sys.exit(1)
        
        # 2. Predict from PDF
        sample_pdf = Path("data/raw/ACCOUNTANT/10183849.pdf")
        if sample_pdf.exists():
            print(f"\n=== Predict from PDF: {sample_pdf.name} ===")
            try:
                result = client.predict_role(file_path=str(sample_pdf))
                print(f"Predicted Role: {result['predicted_role']}")
                print(f"Confidence: {result['confidence']:.2%}")
                print(f"Processing Time: {result['processing_time_ms']:.2f}ms")
            except requests.exceptions.RequestException as e:
                print(f"Error: {e}")
        else:
            print(f"\nSkipping PDF prediction (file not found: {sample_pdf})")
        
        # 3. Predict from text
        print("\n=== Predict from Text ===")
        sample_resume = """
        Certified Public Accountant with 6+ years of experience in financial reporting and auditing.
        
        EXPERIENCE:
        - Managed financial close process for $50M revenue company
        - Prepared quarterly and annual financial statements
        - Led external audit coordination
        - Implemented new accounting software system
        
        SKILLS:
        GAAP, IFRS, QuickBooks, SAP, Excel, Financial Analysis
        
        CERTIFICATIONS:
        CPA (Certified Public Accountant), 2018
        """
        
        try:
            result = client.predict_role(text=sample_resume)
            print(f"Predicted Role: {result['predicted_role']}")
            print(f"Confidence: {result['confidence']:.2%}")
            
            if "top_predictions" in result:
                print("\nTop 3 Predictions:")
                for pred in result["top_predictions"][:3]:
                    print(f"  - {pred['role']}: {pred['probability']:.2%}")
        except requests.exceptions.RequestException as e:
            print(f"Error: {e}")
        
        # 4. Match resume with job
        print("\n=== Match Resume with Job ===")
        job_description = """
        We are seeking a Senior Accountant to join our finance team.
        
        Requirements:
        - CPA certification required
        - 5+ years of experience in financial reporting
        - Strong knowledge of GAAP and IFRS
        - Experience with month-end and year-end close processes
        - Proficiency in accounting software (QuickBooks, SAP, or similar)
        
        Responsibilities:
        - Prepare financial statements and reports
        - Coordinate external audits
        - Maintain general ledger and reconciliations
        - Support budget and forecasting processes
        """
        
        try:
            result = client.match_resume(
                resume_text=sample_resume,
                job_description=job_description,
                required_role="ACCOUNTANT"
            )
            print(f"Match Score: {result['match_score']:.2%}")
            print(f"Match Level: {result['match_level']}")
            print(f"Predicted Role: {result['predicted_role']}")
            print(f"Role Match: {result.get('role_match', 'N/A')}")
        except requests.exceptions.RequestException as e:
            print(f"Error: {e}")
        
        # 5. Batch processing (if sample files exist)
        sample_dir = Path("data/raw/ACCOUNTANT")
        if sample_dir.exists():
            pdf_files = list(sample_dir.glob("*.pdf"))[:3]  # First 3 files
            
            if pdf_files:
                print(f"\n=== Batch Processing ({len(pdf_files)} files) ===")
                try:
                    result = client.batch_process(
                        file_paths=[str(f) for f in pdf_files],
                        job_description=job_description,
                        required_role="ACCOUNTANT"
                    )
                    
                    print(f"Total Processed: {result['total_processed']}")
                    print(f"Successful: {result['successful']}")
                    print(f"Failed: {result['failed']}")
                    print(f"Processing Time: {result['processing_time_ms']:.2f}ms")
                    
                    if result["results"]:
                        print("\nResults Summary:")
                        for item in result["results"][:3]:  # Show first 3
                            print(f"\n  File: {item['filename']}")
                            if item["status"] == "success":
                                print(f"    Role: {item['predicted_role']}")
                                print(f"    Confidence: {item['confidence']:.2%}")
                                if "match_score" in item:
                                    print(f"    Match Score: {item['match_score']:.2%}")
                            else:
                                print(f"    Error: {item.get('error', 'Unknown')}")
                
                except requests.exceptions.RequestException as e:
                    print(f"Error: {e}")
        
    print("\n" + "=" * 60)
    print("SDK Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
