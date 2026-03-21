# Load Testing Guide

This document covers Day 9 of production hardening: performance validation under concurrent API traffic.

## Scope

Endpoints under test:

- `GET /health`
- `POST /predict` (JSON mode)
- `POST /match` (JSON mode)

Security constraints are respected during tests:

- API key via `X-API-Key`
- Existing rate limiting behavior

## Prerequisites

### Docker-first (recommended)

1. Install Docker Desktop / Docker Engine with Compose plugin.
2. Ensure Docker daemon is running.
3. Ensure `.env` contains a valid API key configuration:

```bash
API_KEY_REQUIRED=true
API_KEYS=your-api-key
```

4. Optional but recommended for faster rebuilds on Docker Desktop:

- Increase Docker memory to at least 8GB.
- Keep project on SSD-backed storage.
- Avoid antivirus scanning Docker data directories during build.

### Local mode (optional)

1. API server running locally:

```bash
python app/app.py
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Optional (for k6): install k6 CLI and ensure it is in `PATH`.

## Test Assets

- `load_tests/locustfile.py` - Locust user behavior model
- `load_tests/k6_smoke.js` - Quick smoke and latency check
- `load_tests/k6_stress.js` - Staged stress scenario
- `load_tests/payloads.json` - Resume/JD sample payloads
- `scripts/run_load_tests.py` - Unified test runner

## Running Tests

### Option A: Unified Runner (Docker mode - recommended)

Run full Docker-first suite:

```bash
python scripts/run_load_tests.py --mode docker --base-url http://127.0.0.1:5000 --api-key your-api-key --startup-timeout 120
```

Run Docker suite without stress phase:

```bash
python scripts/run_load_tests.py --mode docker --base-url http://127.0.0.1:5000 --api-key your-api-key --skip-k6-stress
```

Run and tear down containers automatically:

```bash
python scripts/run_load_tests.py --mode docker --base-url http://127.0.0.1:5000 --api-key your-api-key --auto-down
```

### Option B: Unified Runner (Local mode)

Run all scenarios (Locust + k6 smoke + k6 stress):

```bash
python scripts/run_load_tests.py --mode local --base-url http://127.0.0.1:5000 --api-key your-api-key
```

Run Locust + k6 smoke only:

```bash
python scripts/run_load_tests.py --mode local --base-url http://127.0.0.1:5000 --api-key your-api-key --skip-k6-stress
```

The runner performs a pre-flight health check before starting load generation.
If startup is slow, increase timeout:

```bash
python scripts/run_load_tests.py --mode local --base-url http://127.0.0.1:5000 --api-key your-api-key --startup-timeout 90
```

In Docker mode, build output is written to `logs/load-tests/docker-build-*.log`
for easier diagnosis when console output appears stalled.

### Option C: Run Locust directly

Headless run:

```bash
set API_KEY=your-api-key
set LOAD_TEST_DATA_FILE=load_tests/payloads.json
locust -f load_tests/locustfile.py --host http://127.0.0.1:5000 --headless -u 40 -r 10 --run-time 2m
```

Interactive UI:

```bash
set API_KEY=your-api-key
locust -f load_tests/locustfile.py --host http://127.0.0.1:5000
```

Then open `http://localhost:8089`.

### Option D: Run k6 directly

Smoke:

```bash
k6 run load_tests/k6_smoke.js -e BASE_URL=http://127.0.0.1:5000 -e API_KEY=your-api-key
```

Stress:

```bash
k6 run load_tests/k6_stress.js -e BASE_URL=http://127.0.0.1:5000 -e API_KEY=your-api-key
```

## Suggested SLO Thresholds

Use these baseline targets for staging:

- Error rate: `< 1%` for smoke, `< 3%` for stress
- P95 latency: `< 1.2s` for smoke, `< 2.0s` for stress
- P99 latency: `< 2.5s` for smoke, `< 4.0s` for stress

Adjust based on hardware profile and model complexity.

## Benchmark Template

Capture results in this format for release sign-off:

```text
Environment: [local/staging]
API Key Auth: [enabled/disabled]
Rate Limiting: [enabled/disabled]

Scenario: Locust headless (u=40, r=10, 2m)
- Total requests:
- Failures:
- RPS:
- p50 / p95 / p99:

Scenario: k6 smoke (5 VUs, 30s)
- checks pass %:
- http_req_failed:
- http_req_duration p95/p99:

Scenario: k6 stress (20->80 VUs)
- checks pass %:
- http_req_failed:
- http_req_duration p95/p99:
```

## Notes

- `POST /predict` and `POST /match` use JSON payload mode to avoid PDF I/O noise when measuring API/model path performance.
- Keep rate limits realistic during tests. If needed for throughput profiling, tune limits via env config in controlled staging only.
- For reproducibility, keep payload corpus in `load_tests/payloads.json` versioned.
- If you see `ConnectionRefusedError(10061)` at 100% failure, verify the API is running and use `127.0.0.1` instead of `localhost` to avoid local hostname/IPv6 binding issues on Windows.
- Docker load services are available under `docker-compose.yml` profile `load-test` (`load-locust`, `load-k6-smoke`, `load-k6-stress`).

### Docker Build Fix for spaCy 404

If Docker build fails around `python -m spacy download en_core_web_sm` with a 404, use the current setup in this repo:

- `requirements.txt` installs `en-core-web-sm` from a pinned wheel URL.
- `Dockerfile` does **not** run `spacy download` during build.
- `Dockerfile` verifies model availability with `spacy.load('en_core_web_sm')`.

This avoids flaky runtime URL resolution in `spacy download` during container builds.

### Docker Build Performance Note

The build used to spend a long time on cross-stage copying of `site-packages`.
Current Dockerfile now inherits from the dependencies stage directly for the
application stage, which avoids that large copy and significantly improves build
time stability on Windows hosts.

If commands hang for 10+ minutes with no output, verify Docker daemon health:

```bash
docker info --format "{{.ServerVersion}}"
```

If this command times out, Docker Desktop engine is not ready. Restart Docker Desktop
and wait until the engine reports as running, then retry.

---

## Day 9 Results (2026-03-21)

Load testing was executed successfully in LOCAL mode. Key findings:

### Smoke Test Results (5 users, 30s)
| Metric | Target | Actual | Status |
|--------|--------|--------|--------|
| Total Requests | - | 206 | - |
| Error Rate | < 1% | 0.00% | PASS |
| p95 Latency | < 1.2s | 110ms | PASS |
| p99 Latency | < 2.5s | 190ms | PASS |
| Throughput | - | 7.0 req/s | - |

### Stress Test Results (20 users, 60s)
| Metric | Target | Actual | Status |
|--------|--------|--------|--------|
| Total Requests | - | 1704 | - |
| Error Rate | < 3% | 0.00% | PASS |
| p95 Latency | < 2.0s | 150ms | PASS |
| p99 Latency | < 4.0s | 190ms | PASS |
| Throughput | - | 28.5 req/s | - |

### Per-Endpoint Performance (Stress Test)
| Endpoint | p50 | p95 | p99 |
|----------|-----|-----|-----|
| GET /health | 4ms | 8ms | 11ms |
| POST /predict | 59ms | 150ms | 200ms |
| POST /match | 55ms | 160ms | 200ms |

### Recommendations
1. **Production deployment**: Use Gunicorn with 4+ workers for improved throughput
2. **Model warm-up**: Allow 15-20s after container start before load testing
3. **Docker testing**: Resolve Docker Desktop daemon issues for containerized load tests
4. **HTML reports**: See `logs/locust_smoke_report.html` and `logs/locust_stress_report.html`
