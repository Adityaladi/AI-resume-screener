# AI Resume Screener 🎯

An end-to-end AI-powered resume screening tool that classifies job roles, scores resume-job matches, and identifies skill gaps — served via a Flask API and Streamlit UI.

---

## Features

- 📂 **Role Classification** — Predicts the job category from a resume (25 categories: Data Science, Java Developer, HR, etc.)
- 📊 **Match Scoring** — Computes cosine similarity between your resume and a job description (0–100%)
- 🔍 **Keyword Gap Analysis** — Shows which keywords are present and which are missing
- 📄 **PDF Support** — Upload real-world resume PDFs
- 🌐 **REST API** — Flask API for programmatic access
- 💻 **Streamlit UI** — Clean web interface with two tabs

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML Models | scikit-learn (MultinomialNB, KNN, SVC) |
| Vectoriser | TF-IDF (max 1500 features) |
| NLP | NLTK + spaCy (`en_core_web_sm`) |
| PDF Parser | pdfplumber |
| API | Flask + Flask-CORS |
| Frontend | Streamlit |
| Deployment | Hugging Face Spaces |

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
git clone https://github.com/YOUR_USERNAME/ai-resume-screener.git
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

Match a resume PDF against a job description.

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

## Screenshots

> _Upload screenshots here after running the app_

| Predict Tab | Match Tab |
|-------------|-----------|
| ![Predict](docs/screenshot_predict.png) | ![Match](docs/screenshot_match.png) |

---

## Deploying on Hugging Face Spaces

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces)
2. Choose **Streamlit** as the SDK
3. Push your code:

```bash
git remote add space https://huggingface.co/spaces/YOUR_NAME/ai-resume-screener
git push space main
```

4. Add a `requirements.txt` — Spaces will install it automatically.

> **Note:** For HF Spaces, the Streamlit app connects directly to the screener logic (no separate Flask server). Modify `streamlit_app.py` to import `predict_role` and `match_score` directly instead of calling the API.

---

## Model Performance

| Model | Typical Accuracy |
|-------|-----------------|
| MultinomialNB | ~65–70% |
| KNeighborsClassifier | ~65–72% |
| **SVC (Linear)** | **~88–92%** ✅ |

Target: **85%+** classification accuracy on 25 resume categories.

---

## Dataset

- **Source**: [Kaggle Resume Dataset](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset)
- **Size**: 2400+ resumes across 25 job categories
- **Categories**: Data Science, HR, Advocate, Arts, Web Designing, Mechanical Engineer, Sales, Health and Fitness, Civil Engineer, Java Developer, Business Analyst, SAP Developer, Automation Testing, Electrical Engineering, Operations Manager, Python Developer, DevOps Engineer, Network Security Engineer, PMO, Database, Hadoop, ETL Developer, DotNet Developer, Blockchain, Testing

---

## License

MIT License — free to use for personal and commercial projects.

---

## Author

Built as a portfolio project to demonstrate end-to-end ML application development.
