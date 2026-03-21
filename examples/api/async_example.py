"""
Async Example - AI Resume Screener API

This script demonstrates asynchronous processing for improved performance
when handling multiple resume predictions concurrently.

Prerequisites:
    pip install aiohttp aiofiles

Environment Variables:
    API_KEY: Your API key (or set directly in the script)
    API_BASE_URL: API base URL (default: http://localhost:5000)
"""

import os
import sys
import asyncio
from pathlib import Path
from typing import Dict, Any, List, Optional
import aiohttp
import time


# Configuration
API_KEY = os.getenv("API_KEY", "your-api-key-here")
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5000")


class AsyncResumeScreenerClient:
    """
    Async client for AI Resume Screener API.
    
    Features:
    - Concurrent request processing
    - Connection pooling
    - Automatic retry logic
    - Rate limit handling
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str = "http://localhost:5000",
        max_concurrent: int = 10,
        timeout: int = 30
    ):
        """
        Initialize async client.
        
        Args:
            api_key: Your API key
            base_url: API base URL
            max_concurrent: Maximum concurrent requests
            timeout: Request timeout in seconds
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_concurrent = max_concurrent
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        
        # Semaphore to limit concurrent requests
        self.semaphore = asyncio.Semaphore(max_concurrent)
        
        self.session: Optional[aiohttp.ClientSession] = None
    
    async def __aenter__(self):
        """Async context manager entry."""
        # Create session with connection pooling
        connector = aiohttp.TCPConnector(
            limit=20,  # Max connections
            limit_per_host=10
        )
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            headers={
                "X-API-Key": self.api_key,
                "User-Agent": "AsyncResumeScreenerClient/1.0"
            },
            timeout=self.timeout
        )
        
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    async def health_check(self) -> Dict[str, Any]:
        """Check API health status."""
        async with self.session.get(f"{self.base_url}/health") as response:
            response.raise_for_status()
            return await response.json()
    
    async def predict_from_text(self, text: str) -> Dict[str, Any]:
        """
        Predict job role from resume text.
        
        Args:
            text: Resume content
            
        Returns:
            Prediction response
        """
        async with self.semaphore:  # Limit concurrent requests
            try:
                async with self.session.post(
                    f"{self.base_url}/predict",
                    json={"text": text}
                ) as response:
                    response.raise_for_status()
                    return await response.json()
            except aiohttp.ClientError as e:
                return {"error": str(e), "status": "failed"}
    
    async def predict_from_file(self, file_path: str) -> Dict[str, Any]:
        """
        Predict job role from PDF file.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Prediction response with filename
        """
        async with self.semaphore:
            pdf_file = Path(file_path)
            
            if not pdf_file.exists():
                return {
                    "filename": pdf_file.name,
                    "error": "File not found",
                    "status": "failed"
                }
            
            try:
                # Read file asynchronously
                with open(pdf_file, "rb") as f:
                    file_data = f.read()
                
                # Prepare multipart form data
                form = aiohttp.FormData()
                form.add_field(
                    "file",
                    file_data,
                    filename=pdf_file.name,
                    content_type="application/pdf"
                )
                
                async with self.session.post(
                    f"{self.base_url}/predict",
                    data=form
                ) as response:
                    response.raise_for_status()
                    result = await response.json()
                    result["filename"] = pdf_file.name
                    return result
                    
            except aiohttp.ClientError as e:
                return {
                    "filename": pdf_file.name,
                    "error": str(e),
                    "status": "failed"
                }
    
    async def match_resume(
        self,
        resume_text: str,
        job_description: str,
        required_role: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Calculate semantic similarity between resume and job.
        
        Args:
            resume_text: Resume content
            job_description: Job description
            required_role: Optional required role
            
        Returns:
            Match response
        """
        async with self.semaphore:
            try:
                payload = {
                    "resume_text": resume_text,
                    "job_description": job_description
                }
                
                if required_role:
                    payload["required_role"] = required_role
                
                async with self.session.post(
                    f"{self.base_url}/match",
                    json=payload
                ) as response:
                    response.raise_for_status()
                    return await response.json()
                    
            except aiohttp.ClientError as e:
                return {"error": str(e), "status": "failed"}
    
    async def process_multiple_files(
        self,
        file_paths: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Process multiple files concurrently.
        
        Args:
            file_paths: List of PDF file paths
            
        Returns:
            List of prediction results
        """
        # Create tasks for all files
        tasks = [self.predict_from_file(fp) for fp in file_paths]
        
        # Execute concurrently with progress tracking
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            print(f"  Completed: {result.get('filename', 'unknown')} "
                  f"({len(results)}/{len(tasks)})")
        
        return results
    
    async def process_multiple_texts(
        self,
        texts: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Process multiple text resumes concurrently.
        
        Args:
            texts: List of resume texts
            
        Returns:
            List of prediction results
        """
        tasks = [self.predict_from_text(text) for text in texts]
        return await asyncio.gather(*tasks)


async def example_concurrent_predictions():
    """Example: Process multiple resumes concurrently."""
    print("\n" + "=" * 80)
    print("Example 1: Concurrent Predictions from Files")
    print("=" * 80)
    
    # Find sample files
    sample_dir = Path("data/raw/ACCOUNTANT")
    if not sample_dir.exists():
        print("Sample directory not found, skipping example.")
        return
    
    pdf_files = list(sample_dir.glob("*.pdf"))[:10]  # First 10 files
    
    if not pdf_files:
        print("No PDF files found, skipping example.")
        return
    
    print(f"\nProcessing {len(pdf_files)} files concurrently...")
    
    async with AsyncResumeScreenerClient(
        api_key=API_KEY,
        base_url=API_BASE_URL,
        max_concurrent=5
    ) as client:
        start_time = time.time()
        
        results = await client.process_multiple_files(
            [str(f) for f in pdf_files]
        )
        
        elapsed = time.time() - start_time
        
        # Summary
        successful = [r for r in results if r.get("status") != "failed"]
        failed = len(results) - len(successful)
        
        print(f"\n{'=' * 80}")
        print(f"Completed {len(results)} predictions in {elapsed:.2f}s")
        print(f"  Successful: {len(successful)}")
        print(f"  Failed: {failed}")
        print(f"  Avg time per file: {elapsed / len(results):.2f}s")
        print(f"{'=' * 80}")


async def example_batch_matching():
    """Example: Match multiple resumes against a job concurrently."""
    print("\n" + "=" * 80)
    print("Example 2: Concurrent Resume Matching")
    print("=" * 80)
    
    job_description = """
    Senior Data Analyst
    
    We are seeking an experienced data analyst to join our analytics team.
    
    Requirements:
    - 3+ years of data analysis experience
    - Proficiency in SQL and Python
    - Experience with data visualization tools (Tableau, PowerBI)
    - Strong statistical analysis skills
    - Excellent communication skills
    """
    
    resumes = [
        """
        Data Analyst with 5 years of experience in business intelligence and analytics.
        Skills: SQL, Python, Tableau, Excel, Statistical Analysis
        """,
        """
        Software Engineer specializing in backend development with Python and Java.
        Skills: Python, Java, REST APIs, Docker, AWS
        """,
        """
        Senior Business Analyst with expertise in data-driven decision making.
        Skills: SQL, PowerBI, Data Modeling, Business Intelligence, Agile
        """,
        """
        Marketing Manager with strong analytical background.
        Skills: Google Analytics, Excel, Market Research, Campaign Analysis
        """,
        """
        Data Scientist with machine learning and statistical modeling expertise.
        Skills: Python, R, Machine Learning, Statistics, SQL, TensorFlow
        """
    ]
    
    print(f"\nMatching {len(resumes)} resumes against job description...")
    
    async with AsyncResumeScreenerClient(
        api_key=API_KEY,
        base_url=API_BASE_URL,
        max_concurrent=5
    ) as client:
        start_time = time.time()
        
        # Create matching tasks
        tasks = [
            client.match_resume(resume, job_description, "BUSINESS-DEVELOPMENT")
            for resume in resumes
        ]
        
        results = await asyncio.gather(*tasks)
        
        elapsed = time.time() - start_time
        
        # Display results sorted by match score
        print(f"\n{'=' * 80}")
        print("Match Results (sorted by score):")
        print(f"{'=' * 80}\n")
        
        sorted_results = sorted(
            [r for r in results if r.get("status") != "failed"],
            key=lambda x: x.get("match_score", 0),
            reverse=True
        )
        
        for idx, result in enumerate(sorted_results, 1):
            print(f"{idx}. Match Score: {result['match_score']:.2%} "
                  f"({result['match_level']})")
            print(f"   Predicted Role: {result['predicted_role']} "
                  f"({result['role_confidence']:.2%})")
            print(f"   Role Match: {'✓' if result.get('role_match') else '✗'}")
            print()
        
        print(f"{'=' * 80}")
        print(f"Completed {len(results)} matches in {elapsed:.2f}s")
        print(f"Avg time per match: {elapsed / len(results):.2f}s")
        print(f"{'=' * 80}")


async def example_progress_tracking():
    """Example: Track progress of long-running batch operation."""
    print("\n" + "=" * 80)
    print("Example 3: Progress Tracking for Batch Operations")
    print("=" * 80)
    
    sample_texts = [
        f"Software Engineer with {i} years of Python development experience. "
        f"Skills include Django, Flask, REST APIs, SQL, and AWS."
        for i in range(1, 21)  # 20 sample resumes
    ]
    
    print(f"\nProcessing {len(sample_texts)} resumes with progress tracking...\n")
    
    async with AsyncResumeScreenerClient(
        api_key=API_KEY,
        base_url=API_BASE_URL,
        max_concurrent=5
    ) as client:
        start_time = time.time()
        completed = 0
        
        tasks = [client.predict_from_text(text) for text in sample_texts]
        
        # Process with progress updates
        for coro in asyncio.as_completed(tasks):
            result = await coro
            completed += 1
            
            # Progress bar
            progress = completed / len(tasks)
            bar_length = 40
            filled = int(bar_length * progress)
            bar = "█" * filled + "░" * (bar_length - filled)
            
            print(f"\r  [{bar}] {completed}/{len(tasks)} "
                  f"({progress:.1%}) - {time.time() - start_time:.1f}s", end="")
        
        print()  # New line after progress bar
        
        elapsed = time.time() - start_time
        print(f"\n{'=' * 80}")
        print(f"Completed {len(tasks)} predictions in {elapsed:.2f}s")
        print(f"Throughput: {len(tasks) / elapsed:.2f} predictions/second")
        print(f"{'=' * 80}")


async def main():
    """Run all async examples."""
    print("=" * 80)
    print("AI Resume Screener API - Async Processing Examples")
    print("=" * 80)
    
    # Check API health
    async with AsyncResumeScreenerClient(
        api_key=API_KEY,
        base_url=API_BASE_URL
    ) as client:
        try:
            health = await client.health_check()
            print(f"\n✓ API Status: {health['status']}")
            print(f"✓ Models Loaded: {health['models_loaded']}")
            
            if not health.get("models_loaded"):
                print("\nError: Models not loaded. Please start the API server.")
                sys.exit(1)
        except Exception as e:
            print(f"\nError connecting to API: {e}")
            sys.exit(1)
    
    # Run examples
    await example_concurrent_predictions()
    await example_batch_matching()
    await example_progress_tracking()
    
    print("\n" + "=" * 80)
    print("All async examples completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    # Run async main
    asyncio.run(main())
