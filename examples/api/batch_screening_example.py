"""
Batch Screening Example - AI Resume Screener API

This script demonstrates bulk resume processing workflows:
1. Processing individual files
2. Processing files from a ZIP archive
3. Filtering and ranking results
4. Generating screening reports

Prerequisites:
    pip install requests

Environment Variables:
    API_KEY: Your API key (or set directly in the script)
    API_BASE_URL: API base URL (default: http://localhost:5000)
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List
import requests
import json
from datetime import datetime


# Configuration
API_KEY = os.getenv("API_KEY", "your-api-key-here")
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:5000")

HEADERS = {
    "X-API-Key": API_KEY
}


def batch_process_files(
    file_paths: List[str],
    job_description: str,
    required_role: str
) -> Dict[str, Any]:
    """
    Process multiple resume files in a single batch request.
    
    Args:
        file_paths: List of PDF file paths (max 50)
        job_description: Job description for matching
        required_role: Required job role
        
    Returns:
        Batch processing results
    """
    print(f"\n=== Processing {len(file_paths)} files ===")
    
    if len(file_paths) > 50:
        raise ValueError("Maximum 50 files allowed per batch")
    
    # Open all files
    files = []
    opened_files = []
    
    try:
        for file_path in file_paths:
            pdf_file = Path(file_path)
            if not pdf_file.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            
            f = open(pdf_file, "rb")
            opened_files.append(f)
            files.append(("files", (pdf_file.name, f, "application/pdf")))
        
        # Prepare form data
        data = {
            "job_description": job_description,
            "required_role": required_role
        }
        
        # Send batch request
        response = requests.post(
            f"{API_BASE_URL}/batch",
            files=files,
            data=data,
            headers=HEADERS,
            timeout=120  # 2 minutes for batch processing
        )
        response.raise_for_status()
        
        result = response.json()
        print(f"✓ Processed: {result['successful']}/{result['total_processed']}")
        print(f"✗ Failed: {result['failed']}")
        print(f"⏱ Time: {result['processing_time_ms']:.2f}ms")
        
        return result
        
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        if hasattr(e.response, 'text'):
            print(f"Response: {e.response.text}")
        raise
    finally:
        # Always close files
        for f in opened_files:
            f.close()


def filter_and_rank_results(
    results: List[Dict[str, Any]],
    min_role_confidence: float = 0.7,
    min_match_score: float = 0.6
) -> List[Dict[str, Any]]:
    """
    Filter and rank batch results by confidence and match score.
    
    Args:
        results: List of batch processing results
        min_role_confidence: Minimum role prediction confidence (0-1)
        min_match_score: Minimum job match score (0-1)
        
    Returns:
        Filtered and sorted results
    """
    print(f"\n=== Filtering Results ===")
    print(f"Criteria: Role Confidence ≥ {min_role_confidence:.0%}, Match Score ≥ {min_match_score:.0%}")
    
    # Filter successful results only
    successful = [r for r in results if r.get("status") == "success"]
    
    # Apply filters
    filtered = [
        r for r in successful
        if r.get("confidence", 0) >= min_role_confidence
        and r.get("match_score", 0) >= min_match_score
    ]
    
    # Sort by match score (descending), then confidence
    ranked = sorted(
        filtered,
        key=lambda x: (x.get("match_score", 0), x.get("confidence", 0)),
        reverse=True
    )
    
    print(f"Qualified Candidates: {len(ranked)}/{len(successful)}")
    
    return ranked


def generate_screening_report(
    results: List[Dict[str, Any]],
    job_description: str,
    required_role: str,
    output_file: str = "screening_report.txt"
) -> None:
    """
    Generate a text report from batch screening results.
    
    Args:
        results: Batch processing results
        job_description: Job description used
        required_role: Required role
        output_file: Output file path
    """
    print(f"\n=== Generating Report: {output_file} ===")
    
    with open(output_file, "w", encoding="utf-8") as f:
        # Header
        f.write("=" * 80 + "\n")
        f.write("AI RESUME SCREENER - BATCH PROCESSING REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Required Role: {required_role}\n")
        f.write(f"Total Resumes: {len(results)}\n\n")
        
        # Job Description
        f.write("-" * 80 + "\n")
        f.write("JOB DESCRIPTION\n")
        f.write("-" * 80 + "\n")
        f.write(job_description.strip() + "\n\n")
        
        # Results
        f.write("-" * 80 + "\n")
        f.write("SCREENING RESULTS\n")
        f.write("-" * 80 + "\n\n")
        
        for idx, result in enumerate(results, 1):
            f.write(f"{idx}. {result['filename']}\n")
            f.write(f"   Status: {result['status'].upper()}\n")
            
            if result["status"] == "success":
                f.write(f"   Predicted Role: {result['predicted_role']}\n")
                f.write(f"   Role Confidence: {result['confidence']:.2%}\n")
                
                if "match_score" in result:
                    f.write(f"   Match Score: {result['match_score']:.2%}\n")
                    f.write(f"   Match Level: {result.get('match_level', 'N/A')}\n")
                
                if "role_match" in result:
                    match_symbol = "✓" if result["role_match"] else "✗"
                    f.write(f"   Role Match: {match_symbol} {result['role_match']}\n")
            else:
                f.write(f"   Error: {result.get('error', 'Unknown error')}\n")
            
            f.write("\n")
        
        # Summary
        successful = [r for r in results if r.get("status") == "success"]
        role_matches = [r for r in successful if r.get("role_match", False)]
        high_matches = [r for r in successful if r.get("match_score", 0) >= 0.8]
        
        f.write("-" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total Processed: {len(results)}\n")
        f.write(f"Successful: {len(successful)}\n")
        f.write(f"Failed: {len(results) - len(successful)}\n")
        f.write(f"Role Matches: {len(role_matches)}\n")
        f.write(f"High Matches (≥80%): {len(high_matches)}\n")
        
        if successful:
            avg_confidence = sum(r.get("confidence", 0) for r in successful) / len(successful)
            avg_match = sum(r.get("match_score", 0) for r in successful) / len(successful)
            f.write(f"Avg Role Confidence: {avg_confidence:.2%}\n")
            f.write(f"Avg Match Score: {avg_match:.2%}\n")
        
        f.write("\n" + "=" * 80 + "\n")
    
    print(f"✓ Report saved to: {output_file}")


def main():
    """Run batch screening workflow."""
    print("=" * 80)
    print("AI Resume Screener API - Batch Processing Example")
    print("=" * 80)
    
    # Define job requirements
    job_description = """
    Senior Software Engineer - Backend
    
    We are seeking an experienced backend engineer to join our platform team.
    
    Requirements:
    - 5+ years of software development experience
    - Strong proficiency in Python or Java
    - Experience with microservices architecture
    - Knowledge of SQL and NoSQL databases
    - Experience with cloud platforms (AWS, GCP, or Azure)
    - Strong understanding of RESTful API design
    
    Nice to have:
    - Experience with Docker and Kubernetes
    - Knowledge of message queues (Kafka, RabbitMQ)
    - Experience with CI/CD pipelines
    - Team leadership experience
    """
    
    required_role = "ENGINEERING"
    
    # Find sample resumes
    sample_dir = Path("data/raw/ENGINEERING")
    
    if not sample_dir.exists():
        # Try alternative directories
        alternatives = ["data/raw/INFORMATION-TECHNOLOGY", "data/raw"]
        for alt_dir in alternatives:
            alt_path = Path(alt_dir)
            if alt_path.exists():
                sample_dir = alt_path
                print(f"\nUsing alternative directory: {sample_dir}")
                break
    
    if not sample_dir.exists():
        print(f"\nError: Sample directory not found: {sample_dir}")
        print("Please create sample data or update the directory path.")
        sys.exit(1)
    
    # Get PDF files (limit to 10 for demo)
    pdf_files = list(sample_dir.glob("**/*.pdf"))[:10]
    
    if not pdf_files:
        print(f"\nError: No PDF files found in {sample_dir}")
        sys.exit(1)
    
    print(f"\nFound {len(pdf_files)} resume files")
    
    # 1. Process batch
    try:
        result = batch_process_files(
            file_paths=[str(f) for f in pdf_files],
            job_description=job_description,
            required_role=required_role
        )
    except Exception as e:
        print(f"\nBatch processing failed: {e}")
        sys.exit(1)
    
    # 2. Filter and rank results
    if result["results"]:
        ranked = filter_and_rank_results(
            results=result["results"],
            min_role_confidence=0.7,
            min_match_score=0.6
        )
        
        # 3. Display top candidates
        print(f"\n=== Top 5 Candidates ===")
        for idx, candidate in enumerate(ranked[:5], 1):
            print(f"\n{idx}. {candidate['filename']}")
            print(f"   Role: {candidate['predicted_role']} ({candidate['confidence']:.2%})")
            print(f"   Match: {candidate['match_score']:.2%} ({candidate['match_level']})")
            print(f"   Role Match: {'✓' if candidate.get('role_match') else '✗'}")
        
        # 4. Generate report
        generate_screening_report(
            results=result["results"],
            job_description=job_description,
            required_role=required_role,
            output_file="screening_report.txt"
        )
        
        # 5. Save JSON results
        json_output = "screening_results.json"
        with open(json_output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"✓ JSON results saved to: {json_output}")
    
    print("\n" + "=" * 80)
    print("Batch screening completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
