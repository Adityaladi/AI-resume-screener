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

An end-to-end AI-powered resume screening tool that classifies job roles, scores resume-job matches, and identifies skill gaps — served via a Flask API and Streamlit UI.

---

## Features

- 📂 **Role Classification** — Predicts the job category from a resume (25 categories: Data Science, Java Developer, HR, etc.)
- 📊 **Match Scoring** — Computes semantic similarity between your resume and a job description (0–100%)
- 🔍 **Keyword Gap Analysis** — Shows which keywords are present and which are missing
- 📄 **PDF Support** — Upload real-world resume PDFs
- 🌐 **REST API** — Flask API for programmatic access
- 💻 **Streamlit UI** — Clean web interface with three tabs
- 🧠 **Semantic Match Scoring** — Uses sentence-transformers for accurate resume-job matching
- 📦 **Batch Resume Screening** — Upload a ZIP of multiple resumes and rank them against a job description

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML Models | scikit-learn (MultinomialNB, KNN, SVC) |
| Vectoriser | TF-IDF (max 5000 features) |
| Semantic Matching | sentence-transformers (all-MiniLM-L6-v2) |
| NLP | NLTK + spaCy (`en_core_web_sm`) |
| PDF Parser | pdfplumber |
| API | Flask + Flask-CORS |
| Frontend | Streamlit |
| Deployment | Hugging Face Spaces |
| Batch Upload | ZIP file support |

---

## Project Structure

```
resume-screener/
│
├── data/
│   └── resumes.csv              ← Kaggle dataset (you download this)
├── models/
│   ├── classifier.pkl           ← Trained best model
│   ├── vectorizer.pkl           ← Fitted TF-IDF vectorizer
│   └── label_encoder.pkl        ← Category label encoder
├── app/
│   ├── app.py                   ← Flask REST API
│   └── streamlit_app.py         ← Streamlit frontend
├── utils/
│   ├── preprocessor.py          ← Text cleaning & lemmatization
│   ├── parser.py                ← PDF text extraction
│   └── screener.py              ← Core prediction & matching logic
├── notebooks/
│   └── model_training.py        ← Training script
├── requirements.txt
└── README.md
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Adityaladi/ai-resume-screener.git
cd ai-resume-screener
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 4. Download the dataset

Download the **Resume Dataset** from Kaggle:
👉 https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset

Save the CSV as:
```
data/resumes.csv
```

### 5. Train the models

```bash
python notebooks/model_training.py
```

This will:
- Train MultinomialNB, KNN, and SVC classifiers
- Print accuracy and classification reports for each
- Save the best model to `models/`

Expected accuracy: **85%+** (SVC typically wins)

### 6. Start the Flask API

```bash
python app/app.py
```

API will run on: `http://localhost:5000`

### 7. Start the Streamlit frontend

In a **new terminal**:

```bash
streamlit run app/streamlit_app.py
```

Frontend will open at: `http://localhost:8501`

---

## API Documentation

### `GET /health`

Health check — confirms API is running and models are loaded.

```bash
curl http://localhost:5000/health
```

**Response:**
```json
{"status": "ok", "model": "loaded"}
```

---

### `POST /predict`

Predict the job category from a resume PDF.

```bash
curl -X POST http://localhost:5000/predict \
  -F "file=@my_resume.pdf"
```

**Response:**
```json
{
  "predicted_role": "Data Science",
  "confidence": "87.0%"
}
```

---

### `POST /match`

Match a resume PDF against a job description using semantic similarity.

```bash
curl -X POST http://localhost:5000/match \
  -F "file=@my_resume.pdf" \
  -F "job_description=We are looking for a Python developer with experience in machine learning..."
```

**Response:**
```json
{
  "score": "78.5%",
  "matching_keywords": ["python", "machine learning", "sql"],
  "missing_keywords": ["docker", "kubernetes", "aws"]
}
```

---

### `POST /batch`

Process multiple resumes from a ZIP file against a job description.

```bash
curl -X POST http://localhost:5000/batch \
  -F "zip_file=@resumes.zip" \
  -F "job_description=We are looking for a Python developer with experience in machine learning..."
```

**Response:**
```json
{
  "results": [
    {
      "filename": "resume1.pdf",
      "predicted_role": "Data Science",
      "match_score": 85.5,
      "status": "Success"
    },
    {
      "filename": "resume2.pdf",
      "predicted_role": "Python Developer",
      "match_score": 72.3,
      "status": "Success"
    }
  ],
  "sorted_by_score": [
    {
      "filename": "resume1.pdf",
      "predicted_role": "Data Science",
      "match_score": 85.5,
      "status": "Success"
    },
    {
      "filename": "resume2.pdf",
      "predicted_role": "Python Developer",
      "match_score": 72.3,
      "status": "Success"
    }
  ]
}
```

---

## Screenshots

> _Upload screenshots here after running the app_

| Predict Tab | Match Tab | Batch Screening Tab |
|-------------|-----------|---------------------|
| ![Predict](docs/screenshot_predict.png) | ![Match](docs/screenshot_match.png) | ![Batch](docs/screenshot_batch.png) |

---

## Deploying on Hugging Face Spaces

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces)
2. Choose **Streamlit** as the SDK
3. Push your code:

<!-- TODO: Replace YOUR_NAME with your actual Hugging Face username -->

```bash
git remote add space https://huggingface.co/spaces/YOUR_NAME/ai-resume-screener
git push space main
```

4. Add a `requirements.txt` — Spaces will install it automatically.

> **Note:** For HF Spaces, the Streamlit app connects directly to the screener logic (no separate Flask server). Modify `streamlit_app.py` to import `predict_role` and `match_score` directly instead of calling the API.

---

## Model Performance

| Model | Accuracy |
|-------|----------|
| MultinomialNB | 57.75% |
| KNeighborsClassifier | 58.75% |
| **SVC (Linear)** | **67.00%** ✅ |

Target: **85%+** classification accuracy on 24 resume categories.

---

## Model Evaluation

The following table shows the classification report for the best-performing model (SVC) on the test set:

| Category | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| ACCOUNTANT | 0.71 | 0.83 | 0.77 | 24 |
| ADVOCATE | 0.50 | 0.62 | 0.56 | 24 |
| AGRICULTURE | 0.75 | 0.46 | 0.57 | 13 |
| APPAREL | 0.50 | 0.32 | 0.39 | 19 |
| ARTS | 0.38 | 0.38 | 0.38 | 21 |
| AUTOMOBILE | 1.00 | 0.14 | 0.25 | 7 |
| AVIATION | 0.89 | 0.71 | 0.79 | 24 |
| BANKING | 0.70 | 0.70 | 0.70 | 23 |
| BPO | 0.00 | 0.00 | 0.00 | 4 |
| BUSINESS-DEVELOPMENT | 0.62 | 0.83 | 0.71 | 24 |
| CHEF | 0.84 | 0.67 | 0.74 | 24 |
| CONSTRUCTION | 0.68 | 0.68 | 0.68 | 22 |
| CONSULTANT | 0.50 | 0.43 | 0.47 | 23 |
| DESIGNER | 0.89 | 0.81 | 0.85 | 21 |
| DIGITAL-MEDIA | 0.71 | 0.53 | 0.61 | 19 |
| ENGINEERING | 0.77 | 0.71 | 0.74 | 24 |
| FINANCE | 0.86 | 0.75 | 0.80 | 24 |
| FITNESS | 0.75 | 0.65 | 0.70 | 23 |
| HEALTHCARE | 0.59 | 0.70 | 0.64 | 23 |
| HR | 0.84 | 0.95 | 0.89 | 22 |
| INFORMATION-TECHNOLOGY | 0.77 | 0.96 | 0.85 | 24 |
| PUBLIC-RELATIONS | 0.61 | 0.77 | 0.68 | 22 |
| SALES | 0.42 | 0.57 | 0.48 | 23 |
| TEACHER | 0.64 | 0.80 | 0.71 | 20 |
| **Overall** | **0.68** | **0.67** | **0.66** | **497** |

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
