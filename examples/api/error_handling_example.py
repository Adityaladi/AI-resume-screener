"""
Error Handling Example - AI Resume Screener API

This script demonstrates robust error handling patterns for production use:
1. Network errors and timeouts
2. Authentication errors
3. Rate limiting
4. Validation errors
5. Service unavailability
6. Retry strategies

Prerequisites:
    pip install requests tenacity

Environment Variables:
    API_KEY: Your API key (or set directly in the script)
    API_BASE_URL: API base URL (default: http://localhost:5000)
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)


# Configuration
API_KEY = os.getenv("API_KEY", "your-api-key-here")
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5000")


class APIError(Exception):
    """Base exception for API errors."""
    def __init__(self, message: str, status_code: Optional[int] = None):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class AuthenticationError(APIError):
    """Raised when authentication fails (401)."""
    pass


class RateLimitError(APIError):
    """Raised when rate limit is exceeded (429)."""
    def __init__(self, message: str, retry_after: Optional[int] = None):
        super().__init__(message, 429)
        self.retry_after = retry_after


class ValidationError(APIError):
    """Raised when request validation fails (400)."""
    pass


class ServiceUnavailableError(APIError):
    """Raised when service is unavailable (503)."""
    pass


def handle_api_response(response: requests.Response) -> Dict[str, Any]:
    """
    Handle API response and raise appropriate exceptions.
    
    Args:
        response: Response object
        
    Returns:
        Response JSON data
        
    Raises:
        AuthenticationError: On 401
        ValidationError: On 400
        RateLimitError: On 429
        ServiceUnavailableError: On 503
        APIError: On other errors
    """
    try:
        response.raise_for_status()
        return response.json()
    
    except requests.exceptions.HTTPError as e:
        status_code = response.status_code
        
        # Try to extract error message from response
        try:
            error_data = response.json()
            error_message = error_data.get("error", str(e))
        except:
            error_message = response.text or str(e)
        
        # Map status codes to specific exceptions
        if status_code == 401:
            raise AuthenticationError(error_message, status_code)
        
        elif status_code == 400:
            raise ValidationError(error_message, status_code)
        
        elif status_code == 429:
            # Extract retry-after header if present
            retry_after = response.headers.get("X-RateLimit-Reset")
            if retry_after:
                retry_after = int(retry_after) - int(time.time())
            raise RateLimitError(error_message, retry_after)
        
        elif status_code == 503:
            raise ServiceUnavailableError(error_message, status_code)
        
        else:
            raise APIError(error_message, status_code)


class RobustResumeScreenerClient:
    """
    Production-ready client with comprehensive error handling.
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str = "http://localhost:5000",
        timeout: int = 30,
        max_retries: int = 3
    ):
        """Initialize client with retry strategy."""
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        
        # Create session with retry logic
        self.session = requests.Session()
        
        # Retry only on network errors and 5xx errors
        # Do NOT retry on 4xx errors (client errors)
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET", "POST"],
            raise_on_status=False  # We'll handle status codes manually
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        self.session.headers.update({
            "X-API-Key": self.api_key,
            "User-Agent": "RobustResumeScreenerClient/1.0"
        })
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            ServiceUnavailableError
        ))
    )
    def predict_with_retry(
        self,
        file_path: Optional[str] = None,
        text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Predict with automatic retry on transient failures.
        
        Args:
            file_path: PDF file path
            text: Resume text
            
        Returns:
            Prediction result
            
        Raises:
            Various API exceptions
        """
        if (file_path is None and text is None) or \
           (file_path is not None and text is not None):
            raise ValidationError("Provide either file_path or text, not both")
        
        try:
            if file_path:
                pdf_file = Path(file_path)
                if not pdf_file.exists():
                    raise ValidationError(f"File not found: {file_path}")
                
                with open(pdf_file, "rb") as f:
                    files = {"file": (pdf_file.name, f, "application/pdf")}
                    response = self.session.post(
                        f"{self.base_url}/predict",
                        files=files,
                        timeout=self.timeout
                    )
            else:
                self.session.headers.update({"Content-Type": "application/json"})
                response = self.session.post(
                    f"{self.base_url}/predict",
                    json={"text": text},
                    timeout=self.timeout
                )
            
            return handle_api_response(response)
        
        except requests.exceptions.ConnectionError as e:
            print(f"Connection error (will retry): {e}")
            raise
        
        except requests.exceptions.Timeout as e:
            print(f"Timeout error (will retry): {e}")
            raise
    
    def predict_safe(
        self,
        file_path: Optional[str] = None,
        text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Predict with comprehensive error handling (no exceptions raised).
        
        Returns result dict with status="success" or status="error"
        """
        try:
            result = self.predict_with_retry(file_path, text)
            result["status"] = "success"
            return result
        
        except AuthenticationError as e:
            return {
                "status": "error",
                "error_type": "authentication",
                "error": str(e),
                "message": "Invalid or missing API key. Please check your credentials."
            }
        
        except ValidationError as e:
            return {
                "status": "error",
                "error_type": "validation",
                "error": str(e),
                "message": "Request validation failed. Check your input data."
            }
        
        except RateLimitError as e:
            wait_time = e.retry_after or 60
            return {
                "status": "error",
                "error_type": "rate_limit",
                "error": str(e),
                "retry_after": wait_time,
                "message": f"Rate limit exceeded. Retry after {wait_time}s."
            }
        
        except ServiceUnavailableError as e:
            return {
                "status": "error",
                "error_type": "service_unavailable",
                "error": str(e),
                "message": "Service temporarily unavailable. Try again later."
            }
        
        except requests.exceptions.Timeout:
            return {
                "status": "error",
                "error_type": "timeout",
                "error": "Request timeout",
                "message": f"Request timed out after {self.timeout}s."
            }
        
        except requests.exceptions.ConnectionError:
            return {
                "status": "error",
                "error_type": "connection",
                "error": "Connection failed",
                "message": f"Could not connect to API at {self.base_url}."
            }
        
        except Exception as e:
            return {
                "status": "error",
                "error_type": "unknown",
                "error": str(e),
                "message": "An unexpected error occurred."
            }


def example_1_handle_authentication_error():
    """Example 1: Handle authentication errors."""
    print("\n" + "=" * 80)
    print("Example 1: Authentication Error Handling")
    print("=" * 80)
    
    # Use invalid API key
    client = RobustResumeScreenerClient(
        api_key="invalid-api-key",
        base_url=API_BASE_URL
    )
    
    result = client.predict_safe(text="Software Engineer with Python experience")
    
    print(f"\nResult: {result['status']}")
    if result["status"] == "error":
        print(f"Error Type: {result['error_type']}")
        print(f"Message: {result['message']}")


def example_2_handle_rate_limit():
    """Example 2: Handle rate limit errors."""
    print("\n" + "=" * 80)
    print("Example 2: Rate Limit Handling")
    print("=" * 80)
    
    client = RobustResumeScreenerClient(
        api_key=API_KEY,
        base_url=API_BASE_URL
    )
    
    # Simulate rapid requests (may trigger rate limit)
    print("\nSending rapid requests...")
    
    for i in range(10):
        result = client.predict_safe(
            text=f"Software Engineer {i} with Python experience"
        )
        
        if result["status"] == "error" and result["error_type"] == "rate_limit":
            retry_after = result.get("retry_after", 60)
            print(f"\n✗ Rate limit hit on request {i + 1}")
            print(f"  Message: {result['message']}")
            print(f"  Waiting {retry_after}s before retry...")
            time.sleep(retry_after)
            
            # Retry after waiting
            result = client.predict_safe(
                text=f"Software Engineer {i} with Python experience"
            )
        
        if result["status"] == "success":
            print(f"✓ Request {i + 1}: {result['predicted_role']}")
        else:
            print(f"✗ Request {i + 1}: {result['error_type']}")


def example_3_handle_timeout():
    """Example 3: Handle timeout errors."""
    print("\n" + "=" * 80)
    print("Example 3: Timeout Error Handling")
    print("=" * 80)
    
    # Use very short timeout to simulate timeout
    client = RobustResumeScreenerClient(
        api_key=API_KEY,
        base_url=API_BASE_URL,
        timeout=0.001  # 1 millisecond - will timeout
    )
    
    print("\nAttempting request with very short timeout...")
    result = client.predict_safe(text="Software Engineer with Python experience")
    
    print(f"\nResult: {result['status']}")
    if result["status"] == "error":
        print(f"Error Type: {result['error_type']}")
        print(f"Message: {result['message']}")


def example_4_batch_with_error_handling():
    """Example 4: Batch processing with error handling."""
    print("\n" + "=" * 80)
    print("Example 4: Batch Processing with Error Handling")
    print("=" * 80)
    
    client = RobustResumeScreenerClient(
        api_key=API_KEY,
        base_url=API_BASE_URL
    )
    
    # Mix of valid and invalid inputs
    test_cases = [
        {"text": "Software Engineer with Python experience", "label": "Valid text"},
        {"file_path": "nonexistent.pdf", "label": "Invalid file path"},
        {"text": "", "label": "Empty text"},
        {"text": "Data Analyst with SQL skills", "label": "Valid text"},
    ]
    
    print(f"\nProcessing {len(test_cases)} test cases...\n")
    
    results = {"success": 0, "error": 0}
    
    for i, test_case in enumerate(test_cases, 1):
        label = test_case.pop("label")
        print(f"{i}. {label}")
        
        result = client.predict_safe(**test_case)
        
        if result["status"] == "success":
            print(f"   ✓ Success: {result['predicted_role']}")
            results["success"] += 1
        else:
            print(f"   ✗ Error ({result['error_type']}): {result['message']}")
            results["error"] += 1
        print()
    
    print(f"{'=' * 80}")
    print(f"Summary: {results['success']} succeeded, {results['error']} failed")
    print(f"{'=' * 80}")


def example_5_connection_error():
    """Example 5: Handle connection errors."""
    print("\n" + "=" * 80)
    print("Example 5: Connection Error Handling")
    print("=" * 80)
    
    # Use invalid base URL
    client = RobustResumeScreenerClient(
        api_key=API_KEY,
        base_url="http://invalid-host-xyz.local:5000"
    )
    
    print("\nAttempting to connect to invalid host...")
    result = client.predict_safe(text="Software Engineer with Python experience")
    
    print(f"\nResult: {result['status']}")
    if result["status"] == "error":
        print(f"Error Type: {result['error_type']}")
        print(f"Message: {result['message']}")


def main():
    """Run all error handling examples."""
    print("=" * 80)
    print("AI Resume Screener API - Error Handling Examples")
    print("=" * 80)
    
    # Note: Some examples intentionally cause errors for demonstration
    print("\nNote: Some examples intentionally trigger errors for demonstration.")
    
    try:
        example_1_handle_authentication_error()
        example_2_handle_rate_limit()
        example_3_handle_timeout()
        example_4_batch_with_error_handling()
        example_5_connection_error()
    
    except KeyboardInterrupt:
        print("\n\nExamples interrupted by user.")
        sys.exit(0)
    
    print("\n" + "=" * 80)
    print("Error handling examples completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
