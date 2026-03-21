# API Documentation Guide

Complete guide for integrating with the AI Resume Screener REST API.

---

## Table of Contents

1. [Getting Started](#getting-started)
2. [Authentication](#authentication)
3. [Rate Limiting](#rate-limiting)
4. [Endpoints](#endpoints)
5. [Usage Examples](#usage-examples)
6. [SDKs & Client Libraries](#sdks--client-libraries)
7. [Error Handling](#error-handling)
8. [Best Practices](#best-practices)
9. [Interactive Documentation](#interactive-documentation)

---

## Getting Started

### Base URL

**Local Development**:
```
http://localhost:5000
```

**Production**:
```
https://api.example.com
```

**Staging**:
```
https://staging.example.com
```

### Quick Start

1. **Start the API server**:
```bash
python app/app.py
```

2. **Access interactive documentation**:
```
http://localhost:5000/api/docs
```

3. **Test the health endpoint**:
```bash
curl http://localhost:5000/health
```

### OpenAPI Specification

The complete API specification is available in **OpenAPI 3.0** format:

- **File**: `openapi.yaml`
- **URL**: `http://localhost:5000/api/openapi.yaml`
- **Format**: YAML
- **Version**: 1.0.0

---

## Authentication

All endpoints except `/health` require API key authentication.

### API Key Header

```http
X-API-Key: your-api-key-here
```

### Obtaining an API Key

1. **For Development**: Use any string when `API_KEY_REQUIRED=false`
2. **For Production**: Contact your system administrator

### Configuration

**Disable authentication** (not recommended for production):
```bash
export API_KEY_REQUIRED=false
python app/app.py
```

**Enable authentication** with valid keys:
```bash
export API_KEY_REQUIRED=true
export API_KEYS="key1,key2,key3"
python app/app.py
```

### Example Request

```bash
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-api-key" \
  -F "file=@resume.pdf"
```

---

## Rate Limiting

The API implements rate limiting to prevent abuse and ensure fair usage.

### Default Limits

- **Requests**: 100 per minute
- **Window**: 60 seconds (rolling window)
- **Scope**: Per IP address

### Configuration

**Disable rate limiting**:
```bash
export RATE_LIMIT_ENABLED=false
```

**Custom limits**:
```bash
export RATE_LIMIT_ENABLED=true
export RATE_LIMIT_REQUESTS=200
export RATE_LIMIT_WINDOW=60
```

### Rate Limit Headers

Every API response includes rate limit information:

```http
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1679500800
```

### Handling Rate Limits

When rate limit is exceeded (HTTP 429):

```json
{
  "error": "Rate limit exceeded"
}
```

**Response Headers**:
```http
X-RateLimit-Remaining: 0
Retry-After: 42
```

**Best Practice**:
```python
import time
import requests

def call_api_with_retry(url, **kwargs):
    response = requests.post(url, **kwargs)
    
    if response.status_code == 429:
        retry_after = int(response.headers.get('Retry-After', 60))
        print(f"Rate limited. Retrying after {retry_after} seconds...")
        time.sleep(retry_after)
        return call_api_with_retry(url, **kwargs)
    
    return response
```

---

## Endpoints

### 1. Health Check

**GET** `/health`

Check if API is running and models are loaded.

**Authentication**: None required  
**Rate Limit**: Not applied

**Response**:
```json
{
  "status": "ok",
  "model": "loaded"
}
```

---

### 2. Predict Role

**POST** `/predict`

Classify a resume into one of 24 job categories.

**Authentication**: Required  
**Rate Limit**: Applied

**Input (PDF Upload)**:
```bash
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-key" \
  -F "file=@resume.pdf"
```

**Input (JSON)**:
```bash
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-key" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "John Doe\nSoftware Engineer\nPython, Django, AWS"
  }'
```

**Response** (200 OK):
```json
{
  "predicted_role": "INFORMATION-TECHNOLOGY",
  "confidence": "87.5%",
  "top_3": [
    {"role": "INFORMATION-TECHNOLOGY", "confidence": "87.5%"},
    {"role": "ENGINEERING", "confidence": "6.2%"},
    {"role": "CONSULTANT", "confidence": "2.1%"}
  ]
}
```

---

### 3. Match Resume to Job

**POST** `/match`

Calculate similarity between resume and job description.

**Authentication**: Required  
**Rate Limit**: Applied

**Input (PDF + Form Data)**:
```bash
curl -X POST http://localhost:5000/match \
  -H "X-API-Key: your-key" \
  -F "file=@resume.pdf" \
  -F "job_description=Senior Python Developer with 5+ years experience. Required: Python, Django, PostgreSQL, Docker, AWS."
```

**Input (JSON)**:
```bash
curl -X POST http://localhost:5000/match \
  -H "X-API-Key: your-key" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "John Doe\nPython Developer with 7 years experience",
    "job_description": "Senior Python Developer. Required: Python, Django, PostgreSQL"
  }'
```

**Response** (200 OK):
```json
{
  "score": "78.5%",
  "matching_keywords": ["python", "django", "postgresql", "docker"],
  "missing_keywords": ["kubernetes", "aws"],
  "recommendation": "Strong match! This candidate meets most requirements."
}
```

---

### 4. Batch Process

**POST** `/batch`

Screen multiple resumes against a job description.

**Authentication**: Required  
**Rate Limit**: Applied

**Input (Multiple Files)**:
```bash
curl -X POST http://localhost:5000/batch \
  -H "X-API-Key: your-key" \
  -F "files=@resume1.pdf" \
  -F "files=@resume2.pdf" \
  -F "files=@resume3.pdf" \
  -F "job_description=Senior Python Developer with Django experience"
```

**Input (ZIP File)**:
```bash
curl -X POST http://localhost:5000/batch \
  -H "X-API-Key: your-key" \
  -F "zip_file=@resumes.zip" \
  -F "job_description=Senior Python Developer with Django experience"
```

**Response** (200 OK):
```json
{
  "results": [
    {
      "filename": "john_doe.pdf",
      "predicted_role": "INFORMATION-TECHNOLOGY",
      "match_score": 85.3,
      "status": "Success",
      "error": null
    },
    {
      "filename": "jane_smith.pdf",
      "predicted_role": "INFORMATION-TECHNOLOGY",
      "match_score": 72.1,
      "status": "Success",
      "error": null
    }
  ],
  "sorted_by_score": [
    {
      "filename": "john_doe.pdf",
      "predicted_role": "INFORMATION-TECHNOLOGY",
      "match_score": 85.3,
      "status": "Success",
      "error": null
    },
    {
      "filename": "jane_smith.pdf",
      "predicted_role": "INFORMATION-TECHNOLOGY",
      "match_score": 72.1,
      "status": "Success",
      "error": null
    }
  ],
  "total_processed": 2,
  "successful": 2
}
```

---

## Usage Examples

### Python

#### Using `requests` library

```python
import requests

# Configuration
API_URL = "http://localhost:5000"
API_KEY = "your-api-key"

headers = {
    "X-API-Key": API_KEY
}

# 1. Health check
response = requests.get(f"{API_URL}/health")
print(response.json())
# Output: {"status": "ok", "model": "loaded"}

# 2. Predict role from PDF
with open("resume.pdf", "rb") as f:
    files = {"file": f}
    response = requests.post(
        f"{API_URL}/predict",
        headers=headers,
        files=files
    )
    result = response.json()
    print(f"Predicted Role: {result['predicted_role']}")
    print(f"Confidence: {result['confidence']}")

# 3. Predict role from text
data = {
    "resume_text": """
    John Doe
    Senior Software Engineer
    
    EXPERIENCE:
    Google | Senior Engineer | 2020-Present
    - Built distributed systems using Python and Go
    - Led team of 5 engineers
    
    SKILLS:
    Python, Go, Kubernetes, AWS, PostgreSQL
    """
}
response = requests.post(
    f"{API_URL}/predict",
    headers=headers,
    json=data
)
print(response.json())

# 4. Match resume to job description
job_description = """
Senior Python Developer needed.
Required: Python, Django, PostgreSQL, Docker, AWS
Nice to have: Kubernetes, React, TypeScript
"""

with open("resume.pdf", "rb") as f:
    files = {"file": f}
    data = {"job_description": job_description}
    response = requests.post(
        f"{API_URL}/match",
        headers=headers,
        files=files,
        data=data
    )
    result = response.json()
    print(f"Match Score: {result['score']}")
    print(f"Matching Keywords: {', '.join(result['matching_keywords'])}")
    print(f"Missing Keywords: {', '.join(result['missing_keywords'])}")

# 5. Batch process multiple resumes
files = [
    ("files", ("resume1.pdf", open("resume1.pdf", "rb"), "application/pdf")),
    ("files", ("resume2.pdf", open("resume2.pdf", "rb"), "application/pdf")),
    ("files", ("resume3.pdf", open("resume3.pdf", "rb"), "application/pdf")),
]
data = {"job_description": job_description}

response = requests.post(
    f"{API_URL}/batch",
    headers=headers,
    files=files,
    data=data
)

result = response.json()
print(f"Total Processed: {result['total_processed']}")
print(f"Successful: {result['successful']}")

# Print top 3 candidates
for candidate in result['sorted_by_score'][:3]:
    print(f"\n{candidate['filename']}")
    print(f"  Role: {candidate['predicted_role']}")
    print(f"  Match Score: {candidate['match_score']}%")

# Close file handles
for _, (_, file_obj, _) in files:
    file_obj.close()
```

---

### JavaScript (Node.js)

#### Using `axios` library

```javascript
const axios = require('axios');
const FormData = require('form-data');
const fs = require('fs');

const API_URL = 'http://localhost:5000';
const API_KEY = 'your-api-key';

const headers = {
  'X-API-Key': API_KEY
};

// 1. Health check
async function healthCheck() {
  const response = await axios.get(`${API_URL}/health`);
  console.log(response.data);
}

// 2. Predict role from PDF
async function predictRole(pdfPath) {
  const formData = new FormData();
  formData.append('file', fs.createReadStream(pdfPath));

  const response = await axios.post(
    `${API_URL}/predict`,
    formData,
    {
      headers: {
        ...headers,
        ...formData.getHeaders()
      }
    }
  );

  console.log(`Predicted Role: ${response.data.predicted_role}`);
  console.log(`Confidence: ${response.data.confidence}`);
  return response.data;
}

// 3. Predict role from text
async function predictFromText(resumeText) {
  const response = await axios.post(
    `${API_URL}/predict`,
    { resume_text: resumeText },
    { headers }
  );

  return response.data;
}

// 4. Match resume to job description
async function matchResume(pdfPath, jobDescription) {
  const formData = new FormData();
  formData.append('file', fs.createReadStream(pdfPath));
  formData.append('job_description', jobDescription);

  const response = await axios.post(
    `${API_URL}/match`,
    formData,
    {
      headers: {
        ...headers,
        ...formData.getHeaders()
      }
    }
  );

  console.log(`Match Score: ${response.data.score}`);
  console.log(`Matching: ${response.data.matching_keywords.join(', ')}`);
  console.log(`Missing: ${response.data.missing_keywords.join(', ')}`);
  
  return response.data;
}

// 5. Batch process multiple resumes
async function batchProcess(pdfPaths, jobDescription) {
  const formData = new FormData();

  // Add all PDF files
  pdfPaths.forEach(path => {
    formData.append('files', fs.createReadStream(path));
  });

  formData.append('job_description', jobDescription);

  const response = await axios.post(
    `${API_URL}/batch`,
    formData,
    {
      headers: {
        ...headers,
        ...formData.getHeaders()
      }
    }
  );

  console.log(`Total Processed: ${response.data.total_processed}`);
  console.log(`Successful: ${response.data.successful}`);

  // Print top 3 candidates
  response.data.sorted_by_score.slice(0, 3).forEach(candidate => {
    console.log(`\n${candidate.filename}`);
    console.log(`  Role: ${candidate.predicted_role}`);
    console.log(`  Match Score: ${candidate.match_score}%`);
  });

  return response.data;
}

// Example usage
(async () => {
  try {
    await healthCheck();
    await predictRole('resume.pdf');
    await matchResume('resume.pdf', 'Senior Python Developer with Django experience');
    await batchProcess(
      ['resume1.pdf', 'resume2.pdf', 'resume3.pdf'],
      'Senior Python Developer with Django experience'
    );
  } catch (error) {
    if (error.response) {
      console.error(`Error ${error.response.status}: ${error.response.data.error}`);
    } else {
      console.error(error.message);
    }
  }
})();
```

---

### cURL

#### Complete cURL examples

```bash
# 1. Health check (no auth required)
curl -X GET http://localhost:5000/health

# 2. Predict role from PDF
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-api-key" \
  -F "file=@resume.pdf"

# 3. Predict role from JSON text
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "John Doe\nSoftware Engineer\nPython, Django, AWS"
  }'

# 4. Match resume to job description (PDF)
curl -X POST http://localhost:5000/match \
  -H "X-API-Key: your-api-key" \
  -F "file=@resume.pdf" \
  -F "job_description=Senior Python Developer with 5+ years experience. Required: Python, Django, PostgreSQL, Docker, AWS."

# 5. Match resume to job description (JSON)
curl -X POST http://localhost:5000/match \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "John Doe\nPython Developer with 7 years experience",
    "job_description": "Senior Python Developer. Required: Python, Django, PostgreSQL"
  }'

# 6. Batch process multiple PDFs
curl -X POST http://localhost:5000/batch \
  -H "X-API-Key: your-api-key" \
  -F "files=@resume1.pdf" \
  -F "files=@resume2.pdf" \
  -F "files=@resume3.pdf" \
  -F "job_description=Senior Python Developer with Django experience"

# 7. Batch process from ZIP file
curl -X POST http://localhost:5000/batch \
  -H "X-API-Key: your-api-key" \
  -F "zip_file=@resumes.zip" \
  -F "job_description=Senior Python Developer with Django experience"

# 8. Pretty-print JSON output with jq
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-api-key" \
  -F "file=@resume.pdf" \
  | jq '.'

# 9. Save response to file
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-api-key" \
  -F "file=@resume.pdf" \
  -o result.json

# 10. Show response headers (rate limit info)
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-api-key" \
  -F "file=@resume.pdf" \
  -i
```

---

### Postman Collection

#### Import this collection into Postman

1. Open Postman
2. Click **Import** → **Raw text**
3. Paste the JSON below
4. Update `{{base_url}}` and `{{api_key}}` variables

```json
{
  "info": {
    "name": "AI Resume Screener API",
    "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"
  },
  "item": [
    {
      "name": "Health Check",
      "request": {
        "method": "GET",
        "header": [],
        "url": {
          "raw": "{{base_url}}/health",
          "host": ["{{base_url}}"],
          "path": ["health"]
        }
      }
    },
    {
      "name": "Predict Role (PDF)",
      "request": {
        "method": "POST",
        "header": [
          {
            "key": "X-API-Key",
            "value": "{{api_key}}"
          }
        ],
        "body": {
          "mode": "formdata",
          "formdata": [
            {
              "key": "file",
              "type": "file",
              "src": "/path/to/resume.pdf"
            }
          ]
        },
        "url": {
          "raw": "{{base_url}}/predict",
          "host": ["{{base_url}}"],
          "path": ["predict"]
        }
      }
    },
    {
      "name": "Predict Role (JSON)",
      "request": {
        "method": "POST",
        "header": [
          {
            "key": "X-API-Key",
            "value": "{{api_key}}"
          },
          {
            "key": "Content-Type",
            "value": "application/json"
          }
        ],
        "body": {
          "mode": "raw",
          "raw": "{\n  \"resume_text\": \"John Doe\\nSoftware Engineer\\nPython, Django, AWS\"\n}"
        },
        "url": {
          "raw": "{{base_url}}/predict",
          "host": ["{{base_url}}"],
          "path": ["predict"]
        }
      }
    },
    {
      "name": "Match Resume (PDF)",
      "request": {
        "method": "POST",
        "header": [
          {
            "key": "X-API-Key",
            "value": "{{api_key}}"
          }
        ],
        "body": {
          "mode": "formdata",
          "formdata": [
            {
              "key": "file",
              "type": "file",
              "src": "/path/to/resume.pdf"
            },
            {
              "key": "job_description",
              "value": "Senior Python Developer with 5+ years experience. Required: Python, Django, PostgreSQL, Docker, AWS.",
              "type": "text"
            }
          ]
        },
        "url": {
          "raw": "{{base_url}}/match",
          "host": ["{{base_url}}"],
          "path": ["match"]
        }
      }
    },
    {
      "name": "Batch Process",
      "request": {
        "method": "POST",
        "header": [
          {
            "key": "X-API-Key",
            "value": "{{api_key}}"
          }
        ],
        "body": {
          "mode": "formdata",
          "formdata": [
            {
              "key": "files",
              "type": "file",
              "src": "/path/to/resume1.pdf"
            },
            {
              "key": "files",
              "type": "file",
              "src": "/path/to/resume2.pdf"
            },
            {
              "key": "job_description",
              "value": "Senior Python Developer with Django experience",
              "type": "text"
            }
          ]
        },
        "url": {
          "raw": "{{base_url}}/batch",
          "host": ["{{base_url}}"],
          "path": ["batch"]
        }
      }
    }
  ],
  "variable": [
    {
      "key": "base_url",
      "value": "http://localhost:5000"
    },
    {
      "key": "api_key",
      "value": "your-api-key-here"
    }
  ]
}
```

---

## SDKs & Client Libraries

### Python SDK (Recommended)

Create a reusable Python client:

```python
# resume_screener_client.py

import requests
from typing import List, Dict, Optional, BinaryIO
from pathlib import Path

class ResumeScreenerClient:
    """
    Python client for AI Resume Screener API.
    
    Usage:
        client = ResumeScreenerClient(
            base_url="http://localhost:5000",
            api_key="your-api-key"
        )
        result = client.predict_role("resume.pdf")
    """
    
    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.session = requests.Session()
        if api_key:
            self.session.headers.update({"X-API-Key": api_key})
    
    def health_check(self) -> Dict:
        """Check API health and model status."""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def predict_role(self, 
                     pdf_path: Optional[str] = None,
                     resume_text: Optional[str] = None) -> Dict:
        """
        Predict job category from resume.
        
        Args:
            pdf_path: Path to PDF file
            resume_text: Plain text resume (if no PDF)
        
        Returns:
            Dictionary with predicted_role, confidence, and top_3
        """
        if pdf_path:
            with open(pdf_path, 'rb') as f:
                files = {'file': f}
                response = self.session.post(
                    f"{self.base_url}/predict",
                    files=files
                )
        elif resume_text:
            response = self.session.post(
                f"{self.base_url}/predict",
                json={'resume_text': resume_text}
            )
        else:
            raise ValueError("Provide either pdf_path or resume_text")
        
        response.raise_for_status()
        return response.json()
    
    def match_resume(self,
                     job_description: str,
                     pdf_path: Optional[str] = None,
                     resume_text: Optional[str] = None) -> Dict:
        """
        Calculate match score between resume and job description.
        
        Args:
            job_description: Job description text
            pdf_path: Path to PDF file
            resume_text: Plain text resume (if no PDF)
        
        Returns:
            Dictionary with score, matching_keywords, missing_keywords
        """
        if pdf_path:
            with open(pdf_path, 'rb') as f:
                files = {'file': f}
                data = {'job_description': job_description}
                response = self.session.post(
                    f"{self.base_url}/match",
                    files=files,
                    data=data
                )
        elif resume_text:
            response = self.session.post(
                f"{self.base_url}/match",
                json={
                    'resume_text': resume_text,
                    'job_description': job_description
                }
            )
        else:
            raise ValueError("Provide either pdf_path or resume_text")
        
        response.raise_for_status()
        return response.json()
    
    def batch_process(self,
                      job_description: str,
                      pdf_paths: Optional[List[str]] = None,
                      zip_path: Optional[str] = None) -> Dict:
        """
        Process multiple resumes against a job description.
        
        Args:
            job_description: Job description text
            pdf_paths: List of PDF file paths (max 50)
            zip_path: Path to ZIP file containing PDFs (max 100)
        
        Returns:
            Dictionary with results, sorted_by_score, total_processed, successful
        """
        if pdf_paths:
            files = [
                ('files', (Path(path).name, open(path, 'rb'), 'application/pdf'))
                for path in pdf_paths
            ]
            data = {'job_description': job_description}
            
            response = self.session.post(
                f"{self.base_url}/batch",
                files=files,
                data=data
            )
            
            # Close file handles
            for _, (_, file_obj, _) in files:
                file_obj.close()
                
        elif zip_path:
            with open(zip_path, 'rb') as f:
                files = {'zip_file': f}
                data = {'job_description': job_description}
                response = self.session.post(
                    f"{self.base_url}/batch",
                    files=files,
                    data=data
                )
        else:
            raise ValueError("Provide either pdf_paths or zip_path")
        
        response.raise_for_status()
        return response.json()


# Example usage
if __name__ == "__main__":
    client = ResumeScreenerClient(
        base_url="http://localhost:5000",
        api_key="your-api-key"
    )
    
    # Health check
    print(client.health_check())
    
    # Predict role
    result = client.predict_role(pdf_path="resume.pdf")
    print(f"Role: {result['predicted_role']}, Confidence: {result['confidence']}")
    
    # Match resume
    match = client.match_resume(
        pdf_path="resume.pdf",
        job_description="Senior Python Developer with Django experience"
    )
    print(f"Match Score: {match['score']}")
    
    # Batch process
    batch_result = client.batch_process(
        pdf_paths=["resume1.pdf", "resume2.pdf", "resume3.pdf"],
        job_description="Senior Python Developer with Django experience"
    )
    print(f"Processed: {batch_result['total_processed']}, Successful: {batch_result['successful']}")
```

---

## Error Handling

### Error Response Format

All errors return a JSON object with an `error` field:

```json
{
  "error": "Human-readable error message"
}
```

### HTTP Status Codes

| Code | Meaning | Typical Cause |
|------|---------|---------------|
| 200 | OK | Request successful |
| 400 | Bad Request | Invalid input, missing fields |
| 401 | Unauthorized | Invalid or missing API key |
| 413 | Payload Too Large | File exceeds 10 MB |
| 429 | Too Many Requests | Rate limit exceeded |
| 500 | Internal Server Error | Unexpected server error |
| 503 | Service Unavailable | Models not loaded |

### Common Error Scenarios

#### 1. Missing API Key

**Request**:
```bash
curl -X POST http://localhost:5000/predict -F "file=@resume.pdf"
```

**Response** (401):
```json
{
  "error": "Unauthorized"
}
```

**Solution**: Add `X-API-Key` header

---

#### 2. Invalid PDF File

**Request**:
```bash
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: key" \
  -F "file=@not-a-pdf.txt"
```

**Response** (400):
```json
{
  "error": "Invalid PDF file format"
}
```

**Solution**: Upload valid PDF file

---

#### 3. Rate Limit Exceeded

**Response** (429):
```json
{
  "error": "Rate limit exceeded"
}
```

**Headers**:
```http
X-RateLimit-Remaining: 0
Retry-After: 42
```

**Solution**: Wait for rate limit to reset or implement exponential backoff

---

#### 4. Model Not Loaded

**Response** (503):
```json
{
  "error": "Model not loaded. Run model_training.py to train and save models."
}
```

**Solution**: Train models first:
```bash
python notebooks/model_training.py
```

---

#### 5. File Too Large

**Response** (413):
```json
{
  "error": "File size exceeds maximum limit of 10 MB"
}
```

**Solution**: Compress PDF or split into smaller files

---

### Error Handling Best Practices

#### Python Example

```python
import requests
from requests.exceptions import HTTPError, ConnectionError, Timeout

def safe_api_call(url, **kwargs):
    try:
        response = requests.post(url, **kwargs, timeout=30)
        response.raise_for_status()
        return response.json()
    
    except HTTPError as e:
        status_code = e.response.status_code
        error_msg = e.response.json().get('error', 'Unknown error')
        
        if status_code == 401:
            print(f"Authentication failed: {error_msg}")
        elif status_code == 400:
            print(f"Bad request: {error_msg}")
        elif status_code == 429:
            retry_after = e.response.headers.get('Retry-After', 60)
            print(f"Rate limited. Retry after {retry_after} seconds")
        elif status_code == 503:
            print(f"Service unavailable: {error_msg}")
        else:
            print(f"HTTP error {status_code}: {error_msg}")
        
        return None
    
    except ConnectionError:
        print("Connection error. Is the server running?")
        return None
    
    except Timeout:
        print("Request timed out after 30 seconds")
        return None
    
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        return None


# Usage
result = safe_api_call(
    "http://localhost:5000/predict",
    headers={"X-API-Key": "your-key"},
    files={"file": open("resume.pdf", "rb")}
)

if result:
    print(f"Success: {result['predicted_role']}")
```

---

## Best Practices

### 1. Connection Pooling

Reuse HTTP connections for better performance:

```python
import requests

# Create a session for connection pooling
session = requests.Session()
session.headers.update({"X-API-Key": "your-key"})

# Make multiple requests
for resume_path in resume_paths:
    with open(resume_path, 'rb') as f:
        files = {'file': f}
        response = session.post(f"{API_URL}/predict", files=files)
        print(response.json())
```

### 2. Batch Processing

Use `/batch` endpoint for multiple resumes instead of calling `/predict` multiple times:

```python
# ❌ Bad: Multiple individual requests
for resume in resumes:
    result = client.predict_role(resume)

# ✅ Good: Single batch request
result = client.batch_process(
    pdf_paths=resumes,
    job_description=job_desc
)
```

### 3. Asynchronous Requests

Use `asyncio` and `aiohttp` for concurrent requests:

```python
import aiohttp
import asyncio

async def predict_async(session, pdf_path):
    with open(pdf_path, 'rb') as f:
        data = aiohttp.FormData()
        data.add_field('file', f, filename=pdf_path)
        
        async with session.post(
            f"{API_URL}/predict",
            headers={"X-API-Key": "your-key"},
            data=data
        ) as response:
            return await response.json()

async def main():
    async with aiohttp.ClientSession() as session:
        tasks = [predict_async(session, path) for path in pdf_paths]
        results = await asyncio.gather(*tasks)
        return results

results = asyncio.run(main())
```

### 4. Caching Results

Cache predictions to avoid redundant API calls:

```python
import hashlib
import json
from functools import lru_cache

def hash_file(file_path):
    """Generate SHA256 hash of file content."""
    with open(file_path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()

@lru_cache(maxsize=1000)
def predict_with_cache(file_hash):
    """Cache predictions by file hash."""
    # Load from persistent cache (Redis, file, etc.)
    # If not found, call API and store result
    pass
```

### 5. Monitoring and Logging

Log API calls for debugging and monitoring:

```python
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def logged_api_call(func):
    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        logger.info(f"API call started: {func.__name__}")
        
        try:
            result = func(*args, **kwargs)
            duration = (datetime.now() - start_time).total_seconds()
            logger.info(f"API call succeeded: {func.__name__} ({duration:.2f}s)")
            return result
        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds()
            logger.error(f"API call failed: {func.__name__} ({duration:.2f}s) - {str(e)}")
            raise
    
    return wrapper

@logged_api_call
def predict_role(pdf_path):
    return client.predict_role(pdf_path)
```

### 6. Respecting Rate Limits

Implement automatic rate limit handling:

```python
import time
from functools import wraps

def with_rate_limit_retry(max_retries=3):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    response = func(*args, **kwargs)
                    
                    # Check rate limit headers
                    remaining = int(response.headers.get('X-RateLimit-Remaining', 999))
                    if remaining < 5:
                        logger.warning(f"Rate limit low: {remaining} requests remaining")
                    
                    return response
                
                except HTTPError as e:
                    if e.response.status_code == 429:
                        retry_after = int(e.response.headers.get('Retry-After', 60))
                        logger.warning(f"Rate limited. Retrying after {retry_after}s (attempt {attempt + 1}/{max_retries})")
                        time.sleep(retry_after)
                    else:
                        raise
            
            raise Exception(f"Max retries ({max_retries}) exceeded")
        
        return wrapper
    return decorator

@with_rate_limit_retry(max_retries=3)
def make_api_request(url, **kwargs):
    return requests.post(url, **kwargs)
```

---

## Interactive Documentation

### Swagger UI

Access interactive API documentation at:

```
http://localhost:5000/api/docs
```

**Features**:
- Browse all endpoints
- View request/response schemas
- Try API calls directly in browser
- Download OpenAPI specification

### ReDoc

For alternative documentation rendering, you can use ReDoc:

```bash
npm install -g redoc-cli
redoc-cli serve openapi.yaml
```

Then visit: `http://localhost:8080`

---

## Additional Resources

- **OpenAPI Specification**: `openapi.yaml`
- **GitHub Repository**: https://github.com/Adityaladi/ai-resume-screener
- **Issues & Support**: https://github.com/Adityaladi/ai-resume-screener/issues
- **Deployment Guide**: `docs/DOCKER_DEPLOYMENT.md`
- **CI/CD Setup**: `docs/CICD_SETUP.md`

---

## Support

For API issues, questions, or feature requests:

1. Check this documentation
2. Browse Swagger UI for endpoint details
3. Review error messages and HTTP status codes
4. Open an issue on GitHub

---

**Document Version**: 1.0  
**Last Updated**: 2026-03-20  
**API Version**: 1.0.0
