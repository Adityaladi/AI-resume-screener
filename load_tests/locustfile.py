"""
Locust load testing suite for AI Resume Screener API.

Targets:
- /health (readiness and liveness)
- /predict (JSON resume_text mode)
- /match (resume_text + job_description)

Usage:
    locust -f load_tests/locustfile.py --host http://localhost:5000

Environment variables:
    API_KEY                API key for protected endpoints
    LOAD_TEST_DATA_FILE    Optional JSON file for custom payloads
"""

import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, events, task


DEFAULT_JOB_DESCRIPTIONS = [
    (
        "Senior Backend Engineer role requiring Python, FastAPI, PostgreSQL, "
        "Docker, and cloud infrastructure experience."
    ),
    (
        "Data Scientist position requiring machine learning, pandas, scikit-learn, "
        "A/B testing, and statistical modeling."
    ),
    (
        "HR Manager role requiring talent acquisition, employee relations, HRIS, "
        "and organizational development experience."
    ),
]


DEFAULT_RESUMES = [
    (
        "Experienced software engineer with 6 years in Python backend development, "
        "REST APIs, PostgreSQL optimization, Docker, and AWS deployment."
    ),
    (
        "Data scientist with 5 years of experience in machine learning, feature "
        "engineering, scikit-learn, and analytics dashboarding."
    ),
    (
        "Human resources specialist with expertise in recruitment, onboarding, "
        "performance reviews, and policy compliance."
    ),
    (
        "Sales professional experienced in enterprise account management, pipeline "
        "forecasting, CRM tools, and customer retention."
    ),
]


def _load_payload_data():
    data_file = os.getenv("LOAD_TEST_DATA_FILE", "").strip()
    if not data_file:
        return DEFAULT_RESUMES, DEFAULT_JOB_DESCRIPTIONS

    path = Path(data_file)
    if not path.exists():
        print(f"[locust] LOAD_TEST_DATA_FILE not found: {path}")
        return DEFAULT_RESUMES, DEFAULT_JOB_DESCRIPTIONS

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        resumes = payload.get("resumes") or DEFAULT_RESUMES
        jobs = payload.get("job_descriptions") or DEFAULT_JOB_DESCRIPTIONS
        if not isinstance(resumes, list) or not isinstance(jobs, list):
            raise ValueError("resumes/job_descriptions must be lists")
        return resumes, jobs
    except Exception as exc:
        print(f"[locust] Failed to read payload data ({exc}); using defaults")
        return DEFAULT_RESUMES, DEFAULT_JOB_DESCRIPTIONS


RESUME_SAMPLES, JOB_DESC_SAMPLES = _load_payload_data()


@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    print("[locust] Load test starting")
    print(f"[locust] Host: {environment.host}")
    print(f"[locust] Resume samples: {len(RESUME_SAMPLES)}")
    print(f"[locust] Job samples: {len(JOB_DESC_SAMPLES)}")


class ResumeApiUser(HttpUser):
    wait_time = between(0.2, 1.0)

    def on_start(self):
        api_key = os.getenv("API_KEY", "")
        self.auth_headers = {"X-API-Key": api_key} if api_key else {}

    @task(2)
    def health_check(self):
        self.client.get("/health", name="GET /health")

    @task(4)
    def predict_from_text(self):
        payload = {"resume_text": random.choice(RESUME_SAMPLES)}
        with self.client.post(
            "/predict",
            name="POST /predict (json)",
            json=payload,
            headers=self.auth_headers,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected status: {response.status_code}")

    @task(3)
    def match_resume(self):
        payload = {
            "resume_text": random.choice(RESUME_SAMPLES),
            "job_description": random.choice(JOB_DESC_SAMPLES),
        }
        with self.client.post(
            "/match",
            name="POST /match (json)",
            json=payload,
            headers=self.auth_headers,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected status: {response.status_code}")
