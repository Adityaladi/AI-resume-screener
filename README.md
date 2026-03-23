---
title: AI Resume Screener
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: streamlit
sdk_version: "1.32.0"
app_file: app/streamlit_app.py
pinned: false
---

# AI Resume Screener 🎯

[![Tests](https://github.com/Adityaladi/AI-resume-screener/workflows/Tests/badge.svg)](https://github.com/Adityaladi/AI-resume-screener/actions)
[![Security](https://github.com/Adityaladi/AI-resume-screener/workflows/Security/badge.svg)](https://github.com/Adityaladi/AI-resume-screener/actions)
[![Coverage](https://img.shields.io/badge/coverage-93.67%25-brightgreen)](tests/)
[![Production Ready](https://img.shields.io/badge/production%20ready-96.6%25-success)](docs/DAY10_PRODUCTION_READINESS.md)

An end-to-end, production-ready AI-powered resume screening tool that classifies job roles, scores resume-job matches, and identifies skill gaps. Features comprehensive testing, security hardening, Docker deployment, and enterprise-grade CI/CD pipelines.

---

## Features

### Core Functionality
- 📂 **Role Classification** — Predicts the job category from a resume (24 categories: Data Science, Java Developer, HR, etc.)
- 📊 **Match Scoring** — Computes semantic similarity between your resume and a job description (0–100%)
- 🔍 **Keyword Gap Analysis** — Shows which keywords are present and which are missing
- 📄 **PDF Support** — Upload real-world resume PDFs
- 📦 **Batch Resume Screening** — Upload a ZIP of multiple resumes and rank them against a job description

### Production Features
- 🐳 **Docker Deployment** — Production-ready containerized deployment
- 🔐 **Security Hardening** — API key authentication, rate limiting, input validation
- 🧪 **Comprehensive Testing** — 93.67% test coverage with 231/236 tests passing
- 🚀 **CI/CD Pipelines** — Automated testing, security scanning, and deployment
- 📚 **API Documentation** — OpenAPI 3.0 spec + Postman collection
- ⚡ **Load Tested** — Handles 28.5 req/s with 0% error rate
- 🌐 **REST API** — Flask API with health checks and monitoring endpoints
- 💻 **Streamlit UI** — Clean web interface with three tabs

### MLOps Features
- 📊 **MLflow Integration** — Experiment tracking and model versioning
- 📉 **Drift Monitoring** — PSI-based drift detection with alerts
- 🔧 **CLI Tools** — Command-line drift checker for CI/CD integration

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML Models | HistGradientBoosting (83.29% accuracy) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| NLP | NLTK + spaCy (`en_core_web_sm`) |
| PDF Parser | pdfplumber |
| API | Flask + Flask-CORS |
| Security | API key auth, rate limiting, input validation |
| Testing | pytest (93.67% coverage) |
| Containerization | Docker + docker-compose |
| CI/CD | GitHub Actions |
| Frontend | Streamlit |
| Load Testing | Locust + k6 |
| Documentation | OpenAPI 3.0 + Postman |

---

## Project Structure

```
AI-resume-screener/
│
├── app/
│   ├── app.py                   ← Flask REST API with security middleware
│   ├── security.py              ← API key auth, rate limiting
│   └── streamlit_app.py         ← Streamlit frontend
├── data/
│   └── resumes.csv              ← Training dataset (download from Kaggle)
├── models/
│   ├── classifier.pkl           ← Trained HistGradientBoosting model
│   ├── label_encoder.pkl        ← Category label encoder
│   └── cache/                   ← Embeddings cache
├── utils/
│   ├── preprocessor.py          ← Text cleaning & lemmatization
│   ├── parser.py                ← PDF text extraction
│   └── screener.py              ← Core prediction & matching logic
├── tests/
│   ├── test_app.py              ← API endpoint tests
│   ├── test_screener.py         ← ML logic tests
│   ├── test_security.py         ← Security tests
│   └── conftest.py              ← Test fixtures
├── docs/
│   ├── API_DOCUMENTATION.md     ← Full API reference
│   ├── DOCKER_DEPLOYMENT.md     ← Docker setup guide
│   ├── CICD_SETUP.md            ← CI/CD pipeline docs
│   ├── LOAD_TESTING.md          ← Load test results
│   └── DAY10_PRODUCTION_READINESS.md  ← Production checklist
├── load_tests/
│   ├── locustfile.py            ← Locust load test scenarios
│   ├── k6_smoke.js              ← k6 smoke tests
│   └── k6_stress.js             ← k6 stress tests
├── .github/workflows/
│   ├── test.yml                 ← Test automation
│   ├── security.yml             ← Security scanning
│   ├── docker-build.yml         ← Docker build automation
│   └── deploy.yml               ← Deployment workflow
├── examples/api/                ← Python SDK examples
├── postman/                     ← Postman collection
├── docker-compose.yml           ← Docker orchestration
├── Dockerfile                   ← Production container
├── openapi.yaml                 ← OpenAPI 3.0 spec
├── pyproject.toml               ← Project configuration
└── requirements.txt             ← Python dependencies
```

---

## Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/Adityaladi/AI-resume-screener.git
cd AI-resume-screener

# Start with Docker Compose
docker-compose up

# API available at http://localhost:5000
# Health check: curl http://localhost:5000/health
```

### Option 2: Local Development

```bash
# Clone and create virtual environment
git clone https://github.com/Adityaladi/AI-resume-screener.git
cd AI-resume-screener
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Download training data (optional, only if retraining)
# https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset
# Save as data/resumes.csv

# Train models (optional, pre-trained models included)
python notebooks/model_training.py

# Start the API
python app/app.py

# In a new terminal, start Streamlit (optional)
streamlit run app/streamlit_app.py
```

### Option 3: Run Tests

```bash
# Run all tests with coverage
pytest --cov=. --cov-report=html

# Run specific test suites
pytest tests/test_app.py -v
pytest tests/test_security.py -v

# Run load tests
python scripts/run_load_tests.py --mode local --test smoke
```

See [Docker Deployment Guide](docs/DOCKER_DEPLOYMENT.md) for production deployment.

---

## API Documentation

Full API reference available in [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md)

### Authentication

All endpoints (except `/health`) require API key authentication:

```bash
# Set API key in environment or .env file
API_KEY=your-secret-key-here

# Include in requests
curl -H "X-API-Key: your-secret-key-here" http://localhost:5000/predict
```

### Endpoints

#### `GET /health`

Health check — no authentication required.

```bash
curl http://localhost:5000/health
```

**Response:**
```json
{"status": "healthy", "model_loaded": true, "embedder_loaded": true}
```

### `POST /predict`

Predict the job category from a resume PDF.

```bash
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: your-secret-key-here" \
  -F "file=@my_resume.pdf"
```

**Response:**
```json
{
  "predicted_role": "Data Science",
  "confidence": 87.5
}
```

### `POST /match`

Match a resume PDF against a job description using semantic similarity.

```bash
curl -X POST http://localhost:5000/match \
  -H "X-API-Key: your-secret-key-here" \
  -F "file=@my_resume.pdf" \
  -F "job_description=We are looking for a Python developer with experience in machine learning..."
```

**Response:**
```json
{
  "match_score": 78.5,
  "matching_keywords": ["python", "machine learning", "sql"],
  "missing_keywords": ["docker", "kubernetes", "aws"]
}
```

### `POST /batch`

Process multiple resumes from a ZIP file against a job description.

```bash
curl -X POST http://localhost:5000/batch \
  -H "X-API-Key: your-secret-key-here" \
  -F "zip_file=@resumes.zip" \
  -F "job_description=We are looking for a Python developer..."
```

**Response:** See [API Documentation](docs/API_DOCUMENTATION.md) for full response format.

### Python SDK Examples

```python
from examples.api.python_sdk_example import ResumeScreenerClient

client = ResumeScreenerClient(
    base_url="http://localhost:5000",
    api_key="your-secret-key-here"
)

# Predict role
result = client.predict("resume.pdf")
print(f"Role: {result['predicted_role']}, Confidence: {result['confidence']}%")

# Match score
match = client.match("resume.pdf", "job description text...")
print(f"Match Score: {match['match_score']}%")
```

See [examples/api/](examples/api/) for more examples.

## Screenshots

> _Upload screenshots here after running the app_

| Predict Tab | Match Tab | Batch Screening Tab |
|-------------|-----------|---------------------|
| ![Predict](docs/screenshot_predict.png) | ![Match](docs/screenshot_match.png) | ![Batch](docs/screenshot_batch.png) |

---

## Production Deployment

### Docker Deployment

See [docs/DOCKER_DEPLOYMENT.md](docs/DOCKER_DEPLOYMENT.md) for comprehensive Docker setup.

```bash
# Build and run
docker-compose up -d

# Check logs
docker-compose logs -f

# Scale API workers
docker-compose up -d --scale api=3
```

### CI/CD Pipelines

GitHub Actions workflows are configured for:
- **Automated Testing**: Runs on every push/PR
- **Security Scanning**: Bandit, Safety, dependency audits
- **Docker Build**: Automated container builds
- **Deployment**: Blue-green deployment strategy

See [docs/CICD_SETUP.md](docs/CICD_SETUP.md) for setup instructions.

### Environment Variables

```bash
# Required
API_KEY=your-secret-key-here
FLASK_ENV=production

# Optional
RATE_LIMIT_PER_MINUTE=100
MAX_UPLOAD_SIZE_MB=10
ENABLE_CORS=true
LOG_LEVEL=INFO
```

Copy `.env.example` to `.env` and configure.

---

## Model Performance

| Metric | Value |
|--------|-------|
| **Model** | HistGradientBoostingClassifier |
| **Accuracy** | **83.29%** |
| **Test Coverage** | 93.67% |
| **Job Categories** | 24 |
| **Training Dataset** | 2,484 resumes |

### Load Test Results

| Test Type | Users | Duration | Requests | Error Rate | p95 Latency | Throughput |
|-----------|-------|----------|----------|------------|-------------|------------|
| Smoke | 5 | 30s | 206 | 0% | 110ms | 7 req/s |
| Stress | 20 | 60s | 1704 | 0% | 150ms | 28.5 req/s |

See [docs/LOAD_TESTING.md](docs/LOAD_TESTING.md) for detailed results.

---

## Model Evaluation

Full classification report for the HistGradientBoosting model (83.29% accuracy):

**Top Performing Categories:**
- **INFORMATION-TECHNOLOGY**: 96% precision, 100% recall
- **HR**: 95% precision, 91% recall  
- **DESIGNER**: 89% precision, 81% recall
- **FINANCE**: 86% precision, 75% recall

**Overall Metrics:**
- Macro Average: Precision 0.68, Recall 0.67, F1-Score 0.66
- Weighted Average: Precision 0.83, Recall 0.83, F1-Score 0.83

See [reports/FINAL_AUDIT_RECOMMENDATION.md](reports/FINAL_AUDIT_RECOMMENDATION.md) for detailed analysis.

---

## Documentation

- [API Documentation](docs/API_DOCUMENTATION.md) - Full REST API reference
- [Docker Deployment](docs/DOCKER_DEPLOYMENT.md) - Container setup and deployment
- [CI/CD Setup](docs/CICD_SETUP.md) - GitHub Actions configuration
- [Load Testing](docs/LOAD_TESTING.md) - Performance benchmarks and testing
- [Production Readiness](docs/DAY10_PRODUCTION_READINESS.md) - Deployment checklist

---

## Dataset

- **Source**: [Kaggle Resume Dataset](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset)
- **Size**: 2400+ resumes across 25 job categories
- **Categories**: Data Science, HR, Advocate, Arts, Web Designing, Mechanical Engineer, Sales, Health and Fitness, Civil Engineer, Java Developer, Business Analyst, SAP Developer, Automation Testing, Electrical Engineering, Operations Manager, Python Developer, DevOps Engineer, Network Security Engineer, PMO, Database, Hadoop, ETL Developer, DotNet Developer, Blockchain, Testing

---

## Limitations

- **Classification may struggle with cross-functional or hybrid roles.** The model is trained on single-category labels and may not accurately represent candidates with blended skill sets across multiple domains.

- **Match scoring uses semantic similarity and may not reflect exact recruiter keyword matching behaviour.** While sentence-transformers capture semantic meaning, actual recruiters may look for specific exact-match keywords or certifications that the semantic model might weight differently.

- **Model is trained on a single Kaggle dataset and may not generalise to all resume formats or industries.** The training data represents a specific set of 25 job categories and may not perform well on specialized industries or non-standard resume structures.

- **PDF parsing quality depends on the resume formatting; scanned image-based PDFs are not supported.** The tool uses pdfplumber for text extraction, which requires text-based PDFs. Scanned documents or image-based PDFs will not be processed correctly.

---

## License

MIT License — free to use for personal and commercial projects.

---

## Author

Built as a portfolio project to demonstrate end-to-end ML application development.

- GitHub: (https://github.com/Adityaladi)
- LinkedIn: (https://linkedin.com/in/adityaladi)
