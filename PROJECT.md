You are an expert Python developer and ML engineer. I want you to build 
me a complete, production-ready AI Resume Screener project from scratch. 
Here are all the details:

---

## PROJECT OVERVIEW
Build an end-to-end AI Resume Screener that:
1. Classifies a resume into a job category (e.g., Data Science, Java Developer, etc.)
2. Scores how well a resume matches a given job description (0-100%)
3. Gives keyword gap feedback — what keywords are missing from the resume
4. Serves everything via a Flask REST API
5. Has a Streamlit frontend UI
6. Is deployable on Hugging Face Spaces

---

## TECH STACK
- Language: Python 3.10+
- ML: Scikit-learn (TF-IDF + MultinomialNB / KNN / SVC — compare all three)
- NLP: NLTK + spaCy (en_core_web_sm)
- PDF Parsing: pdfplumber
- API: Flask
- Frontend: Streamlit
- Deployment: Hugging Face Spaces
- Dataset: Kaggle Resume Dataset (2400+ resumes, 25 categories)

---

## PROJECT STRUCTURE
Build exactly this folder structure:
resume-screener/
│
├── data/
│   └── resumes.csv
├── models/
│   ├── classifier.pkl
│   └── vectorizer.pkl
├── app/
│   ├── app.py              ← Flask API
│   └── streamlit_app.py    ← Streamlit frontend
├── utils/
│   └── parser.py           ← PDF text extractor
├── notebooks/
│   └── model_training.ipynb
├── requirements.txt
└── README.md

---

## DETAILED REQUIREMENTS

### 1. Data Preprocessing (utils/preprocessor.py)
- Remove URLs, special characters, numbers
- Lowercase everything
- Remove stopwords using NLTK
- Lemmatize using spaCy
- Function signature: clean_text(text: str) -> str

### 2. Model Training (notebooks/model_training.ipynb)
- Load resumes.csv
- Clean all resume text using clean_text()
- Vectorize using TF-IDF (max_features=1500)
- Train THREE models: MultinomialNB, KNeighborsClassifier, SVC
- Print accuracy, classification report for each
- Save the BEST performing model as classifier.pkl
- Save vectorizer as vectorizer.pkl
- Label encode the categories and save encoder too

### 3. Core Features (utils/screener.py)
Build two functions:

Function 1 — predict_role(resume_text: str) -> str
- Clean the text
- Vectorize using saved vectorizer
- Predict job category using saved model
- Return predicted category name

Function 2 — match_score(resume_text: str, job_description: str) -> dict
- Clean both texts
- Vectorize both using saved vectorizer
- Compute cosine similarity
- Extract top keywords from JD using TF-IDF
- Find which keywords are MISSING from resume
- Return: {
    "score": 78.5,
    "matching_keywords": ["python", "machine learning"],
    "missing_keywords": ["docker", "kubernetes", "aws"]
  }

### 4. PDF Parser (utils/parser.py)
- Accept both file path and file object as input
- Extract clean text from PDF using pdfplumber
- Handle errors gracefully (corrupt PDF, empty pages)
- Function signature: extract_text(pdf_input) -> str

### 5. Flask API (app/app.py)
Build these 3 endpoints:

POST /predict
- Input: multipart form with PDF file
- Output: {"predicted_role": "Data Science", "confidence": "87%"}

POST /match
- Input: JSON with {resume_text, job_description} OR multipart with PDF + JD text
- Output: {"score": "78.5%", "matching_keywords": [...], "missing_keywords": [...]}

GET /health
- Output: {"status": "ok", "model": "loaded"}

Add proper error handling for all endpoints.

### 6. Streamlit Frontend (app/streamlit_app.py)
Build a clean UI with:
- App title: "AI Resume Screener"
- Two tabs: "Analyze Resume" and "Match with Job"

Tab 1 — Analyze Resume:
- PDF upload widget
- Button: "Predict Role"
- Show predicted role in a success box
- Show confidence score

Tab 2 — Match with Job:
- PDF upload widget
- Text area for job description
- Button: "Check Match"
- Show match score as a progress bar
- Show matching keywords as green badges
- Show missing keywords as red badges

### 7. README.md
Write a professional README with:
- Project description
- Features list
- Tech stack
- How to run locally (step by step)
- API documentation
- Screenshots section (placeholder)
- How to deploy on Hugging Face Spaces

### 8. requirements.txt
Include all necessary packages with version numbers.

---

## IMPORTANT CONSTRAINTS
- All code must be production-ready with proper error handling
- Add comments to all functions
- No hardcoded file paths — use os.path
- Model files must be loaded once at startup, not per request
- All functions must have proper type hints
- Code must run on both Windows and Linux

---

## OUTPUT FORMAT
Build this project FILE BY FILE in this exact order:
1. requirements.txt
2. utils/preprocessor.py
3. utils/parser.py
4. utils/screener.py
5. notebooks/model_training.ipynb (as Python script instead)
6. app/app.py
7. app/streamlit_app.py
8. README.md


---

## ADDITIONAL CONTEXT
- I am a student with intermediate Python knowledge
- I have basic understanding of ML concepts
- I will deploy this on Hugging Face Spaces for free
- This will be showcased on my resume as a portfolio project
- Target metric: 85%+ classification accuracy