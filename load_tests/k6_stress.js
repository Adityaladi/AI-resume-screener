import http from "k6/http";
import { check, sleep } from "k6";

export const options = {
  stages: [
    { duration: "1m", target: 20 },
    { duration: "2m", target: 50 },
    { duration: "2m", target: 80 },
    { duration: "1m", target: 0 },
  ],
  thresholds: {
    http_req_failed: ["rate<0.03"],
    http_req_duration: ["p(95)<2000", "p(99)<4000"],
  },
};

const BASE_URL = __ENV.BASE_URL || "http://localhost:5000";
const API_KEY = __ENV.API_KEY || "";

const RESUMES = [
  "Software engineer with Python and API architecture experience.",
  "Data scientist with ML pipelines, statistics, and model deployment skills.",
  "HR manager focused on recruitment, onboarding, and employee relations.",
  "Sales manager skilled in enterprise pipeline generation and account growth.",
];

const JOBS = [
  "Hiring backend engineer with Python, SQL, Docker, and cloud ops skills.",
  "Seeking data scientist with experimentation and production ML experience.",
  "Need HR lead with people operations and compliance expertise.",
  "Looking for sales lead to drive enterprise revenue.",
];

function headers() {
  if (!API_KEY) {
    return { "Content-Type": "application/json" };
  }
  return {
    "Content-Type": "application/json",
    "X-API-Key": API_KEY,
  };
}

function pick(arr) {
  return arr[Math.floor(Math.random() * arr.length)];
}

export default function () {
  const roll = Math.random();

  if (roll < 0.2) {
    const r = http.get(`${BASE_URL}/health`);
    check(r, { "health 200": (resp) => resp.status === 200 });
  } else if (roll < 0.65) {
    const r = http.post(
      `${BASE_URL}/predict`,
      JSON.stringify({ resume_text: pick(RESUMES) }),
      { headers: headers() }
    );
    check(r, { "predict 200": (resp) => resp.status === 200 });
  } else {
    const r = http.post(
      `${BASE_URL}/match`,
      JSON.stringify({ resume_text: pick(RESUMES), job_description: pick(JOBS) }),
      { headers: headers() }
    );
    check(r, { "match 200": (resp) => resp.status === 200 });
  }

  sleep(0.2);
}
