import http from "k6/http";
import { check, sleep } from "k6";

export const options = {
  vus: 5,
  duration: "30s",
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(95)<1200", "p(99)<2500"],
  },
};

const BASE_URL = __ENV.BASE_URL || "http://localhost:5000";
const API_KEY = __ENV.API_KEY || "";

const RESUME_TEXT =
  "Software engineer with Python, Flask, Docker, PostgreSQL, and AWS experience.";
const JOB_DESCRIPTION =
  "Looking for backend engineer with Python, REST APIs, cloud, and SQL skills.";

function authHeaders() {
  if (!API_KEY) {
    return { "Content-Type": "application/json" };
  }
  return {
    "Content-Type": "application/json",
    "X-API-Key": API_KEY,
  };
}

export default function () {
  const health = http.get(`${BASE_URL}/health`);
  check(health, {
    "health is 200": (r) => r.status === 200,
  });

  const predict = http.post(
    `${BASE_URL}/predict`,
    JSON.stringify({ resume_text: RESUME_TEXT }),
    { headers: authHeaders() }
  );
  check(predict, {
    "predict is 200": (r) => r.status === 200,
    "predict has role": (r) => {
      try {
        return Boolean(JSON.parse(r.body).predicted_role);
      } catch (e) {
        return false;
      }
    },
  });

  const match = http.post(
    `${BASE_URL}/match`,
    JSON.stringify({ resume_text: RESUME_TEXT, job_description: JOB_DESCRIPTION }),
    { headers: authHeaders() }
  );
  check(match, {
    "match is 200": (r) => r.status === 200,
    "match has score": (r) => {
      try {
        return Boolean(JSON.parse(r.body).score);
      } catch (e) {
        return false;
      }
    },
  });

  sleep(1);
}
