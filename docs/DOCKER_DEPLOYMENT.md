# Docker Deployment Guide

## Table of Contents
- [Quick Start](#quick-start)
- [Build Configurations](#build-configurations)
- [Environment Variables](#environment-variables)
- [Running Services](#running-services)
- [Load Testing in Docker (Day 9)](#load-testing-in-docker-day-9)
- [Security Configuration](#security-configuration)
- [Production Deployment](#production-deployment)
- [Troubleshooting](#troubleshooting)

---

## Quick Start

### Prerequisites
- Docker 20.10+ and Docker Compose 2.0+
- 4GB+ RAM available
- 10GB+ disk space

### 1. Clone & Configure

```bash
git clone <repository-url>
cd AI-Resume-Screener

# Copy environment template
cp .env.example .env

# Edit .env with your API keys
nano .env
```

### 2. Run Production Service

```bash
# Build and start
docker-compose up -d app

# Check status
docker-compose ps
docker-compose logs -f app

# Test the API
curl http://localhost:5000/health
```

---

## Build Configurations

The Dockerfile uses **multi-stage builds** for optimization:

### Available Build Targets

| Target | Purpose | Size | Use Case |
|--------|---------|------|----------|
| `application` | Production-ready | ~2.5GB | Production deployment |
| `development` | Dev with hot-reload | ~2.8GB | Local development |
| `testing` | Includes test dependencies | ~2.9GB | CI/CD testing |

### Build Commands

```bash
# Production build
docker build -t ai-resume-screener:latest --target application .

# Development build
docker build -t ai-resume-screener:dev --target development .

# Testing build
docker build -t ai-resume-screener:test --target testing .
```

---

## Environment Variables

### Security Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY_REQUIRED` | `true` | Enable API key authentication |
| `API_KEYS` | - | Comma-separated valid API keys |
| `RATE_LIMIT_ENABLED` | `true` | Enable rate limiting |
| `RATE_LIMIT_REQUESTS` | `100` | Max requests per window |
| `RATE_LIMIT_WINDOW` | `60` | Window in seconds |

### Application Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `5000` | Server port |
| `FLASK_DEBUG` | `false` | Enable debug mode |
| `WORKERS` | `4` | Gunicorn worker processes |
| `TIMEOUT` | `120` | Request timeout (seconds) |

### Example `.env` File

```bash
# Security
API_KEY_REQUIRED=true
API_KEYS=your-secret-key-1,your-secret-key-2
RATE_LIMIT_ENABLED=true
RATE_LIMIT_REQUESTS=100
RATE_LIMIT_WINDOW=60

# Application
PORT=5000
FLASK_DEBUG=false
WORKERS=4
TIMEOUT=120
```

---

## Running Services

### Production Service

```bash
# Start production service
docker-compose up -d app

# View logs
docker-compose logs -f app

# Stop service
docker-compose down
```

**Endpoints:**
- Health Check: `http://localhost:5000/health`
- Predict Role: `POST http://localhost:5000/predict`
- Match Score: `POST http://localhost:5000/match`
- Batch Processing: `POST http://localhost:5000/batch`

### Development Service

```bash
# Start with hot-reload
docker-compose up app-dev

# Code changes automatically reload
```

**Features:**
- Hot code reload
- Debug mode enabled
- Security disabled for testing
- Port: `5001` (configurable via `DEV_PORT`)

### Testing Service

```bash
# Run tests in container
docker-compose run --rm test

# Run specific test file
docker-compose run --rm test pytest tests/test_security.py -v

# Generate coverage report
docker-compose run --rm test pytest tests/ --cov=app --cov=utils --cov-report=html
```

### Streamlit UI (Optional)

```bash
# Start UI service
docker-compose up streamlit

# Access at http://localhost:8501
```

### Load Testing in Docker (Day 9)

Run load-testing services using the `load-test` compose profile.

Prerequisite: set `LOAD_TEST_API_KEY` in your shell or `.env`.

```bash
# Run locust + k6 smoke + k6 stress via script
python scripts/run_load_tests.py --mode docker --base-url http://127.0.0.1:5000 --api-key your-api-key --startup-timeout 120

# Run only Locust and k6 smoke
python scripts/run_load_tests.py --mode docker --base-url http://127.0.0.1:5000 --api-key your-api-key --skip-k6-stress
```

Manual compose commands:

```bash
# Start API
docker compose --profile load-test up -d app

# Run load generators one by one
docker compose --profile load-test run --rm load-locust
docker compose --profile load-test run --rm load-k6-smoke
docker compose --profile load-test run --rm load-k6-stress

# Cleanup
docker compose --profile load-test down
```

See `docs/LOAD_TESTING.md` and `docs/DAY9_DOCKER_LOAD_TEST_PLAN.md` for full runbook and benchmark template.

---

## Security Configuration

### 1. Generate API Keys

```bash
# Generate secure API keys
docker-compose run --rm app python -c "
from app.security import generate_api_key
print('API Key 1:', generate_api_key())
print('API Key 2:', generate_api_key())
"
```

### 2. Configure API Keys

Add generated keys to `.env`:

```bash
API_KEYS=resumescr_abc123xyz,resumescr_def456uvw
```

### 3. Test Authentication

```bash
# Without API key (should fail)
curl http://localhost:5000/health

# With valid API key (should succeed)
curl -H "X-API-Key: resumescr_abc123xyz" http://localhost:5000/health
```

### 4. Rate Limiting

Rate limits are applied per IP address. Configure in `.env`:

```bash
RATE_LIMIT_REQUESTS=100  # Max 100 requests
RATE_LIMIT_WINDOW=60     # Per 60 seconds
```

**Rate limit headers in response:**
- `X-RateLimit-Limit`: Maximum requests allowed
- `X-RateLimit-Remaining`: Requests remaining
- `X-RateLimit-Reset`: Time until rate limit resets (epoch)

---

## Production Deployment

### 1. AWS/GCP/Azure VM Deployment

```bash
# On your VM
git clone <repository-url>
cd AI-Resume-Screener

# Configure environment
cp .env.example .env
nano .env  # Set production API keys

# Start production service
docker-compose up -d app

# Enable auto-restart
docker update --restart=unless-stopped ai-resume-screener
```

### 2. Kubernetes Deployment

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ai-resume-screener
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ai-resume-screener
  template:
    metadata:
      labels:
        app: ai-resume-screener
    spec:
      containers:
      - name: app
        image: ai-resume-screener:latest
        ports:
        - containerPort: 5000
        env:
        - name: API_KEY_REQUIRED
          value: "true"
        - name: API_KEYS
          valueFrom:
            secretKeyRef:
              name: api-keys
              key: keys
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 5000
          initialDelaySeconds: 40
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 5000
          initialDelaySeconds: 20
          periodSeconds: 10
---
apiVersion: v1
kind: Service
metadata:
  name: ai-resume-screener
spec:
  type: LoadBalancer
  ports:
  - port: 80
    targetPort: 5000
  selector:
    app: ai-resume-screener
```

Deploy:
```bash
kubectl apply -f deployment.yaml
```

### 3. Docker Swarm Deployment

```bash
# Initialize swarm
docker swarm init

# Deploy stack
docker stack deploy -c docker-compose.yml resume-screener

# Scale service
docker service scale resume-screener_app=5

# Check status
docker service ls
docker service logs resume-screener_app
```

### 4. Reverse Proxy (Nginx)

```nginx
# /etc/nginx/sites-available/resume-screener
upstream resume_screener {
    server 127.0.0.1:5000;
}

server {
    listen 80;
    server_name api.yourcompany.com;

    # Redirect to HTTPS
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name api.yourcompany.com;

    ssl_certificate /etc/letsencrypt/live/api.yourcompany.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/api.yourcompany.com/privkey.pem;

    # Security headers
    add_header X-Frame-Options "SAMEORIGIN" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header X-XSS-Protection "1; mode=block" always;

    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api_limit:10m rate=10r/s;
    limit_req zone=api_limit burst=20 nodelay;

    location / {
        proxy_pass http://resume_screener;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_cache_bypass $http_upgrade;

        # Timeouts
        proxy_connect_timeout 120s;
        proxy_send_timeout 120s;
        proxy_read_timeout 120s;
    }

    # File upload limits
    client_max_body_size 10M;
}
```

Enable and restart:
```bash
sudo ln -s /etc/nginx/sites-available/resume-screener /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

---

## Monitoring & Maintenance

### Health Checks

```bash
# Check container health
docker inspect --format='{{.State.Health.Status}}' ai-resume-screener

# View health check logs
docker inspect --format='{{range .State.Health.Log}}{{.Output}}{{end}}' ai-resume-screener
```

### Logs

```bash
# View real-time logs
docker-compose logs -f app

# View last 100 lines
docker-compose logs --tail=100 app

# Export logs to file
docker-compose logs app > logs/production-$(date +%Y%m%d).log
```

### Resource Usage

```bash
# Monitor resource usage
docker stats ai-resume-screener

# Set resource limits in docker-compose.yml
services:
  app:
    deploy:
      resources:
        limits:
          cpus: '2'
          memory: 4G
        reservations:
          cpus: '1'
          memory: 2G
```

### Backup Models

```bash
# Backup models directory
docker cp ai-resume-screener:/app/models ./backup/models-$(date +%Y%m%d)

# Restore models
docker cp ./backup/models-20260320 ai-resume-screener:/app/models
docker-compose restart app
```

---

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker-compose logs app

# Common issues:
# 1. Port already in use
sudo lsof -i :5000
# Kill process or change PORT in .env

# 2. Models not found
ls -la models/
# Ensure models/ directory contains:
# - job_category_classifier.pkl
# - label_encoder.pkl
```

### Out of Memory

```bash
# Increase Docker memory limit
# Docker Desktop > Settings > Resources > Memory: 8GB+

# Reduce workers in .env
WORKERS=2
```

### Slow Performance

```bash
# Check CPU usage
docker stats

# Optimize workers (rule of thumb: 2-4 x CPU cores)
WORKERS=4

# Enable CPU-only PyTorch (already default)
# PyTorch CPU mode is faster than GPU overhead for small batches
```

### Build Appears Stuck at site-packages COPY

If build output appears stalled at a step copying Python packages between stages,
use the current Dockerfile optimization in this repo (application stage inherits
from dependencies stage) to avoid heavy cross-stage package copy.

Host tuning recommendations:

- Docker Desktop memory: 8GB+
- CPU allocation: 4+ cores
- Prefer SSD-backed workspace
- Exclude Docker data directories from antivirus real-time scanning if allowed

### API Key Issues

```bash
# Disable authentication for debugging
API_KEY_REQUIRED=false
docker-compose restart app

# Generate new API keys
docker-compose run --rm app python -c "
from app.security import generate_api_key
print(generate_api_key())
"
```

### Rate Limit Issues

```bash
# Disable rate limiting for testing
RATE_LIMIT_ENABLED=false
docker-compose restart app

# Increase rate limits
RATE_LIMIT_REQUESTS=1000
RATE_LIMIT_WINDOW=60
docker-compose restart app
```

---

## Cleanup

### Remove Containers

```bash
# Stop and remove containers
docker-compose down

# Remove with volumes
docker-compose down -v

# Remove images
docker rmi ai-resume-screener:latest
```

### Clean Build Cache

```bash
# Remove build cache
docker builder prune

# Remove all unused data
docker system prune -a
```

---

## Additional Resources

- **API Documentation**: See `docs/API.md` (Day 8)
- **Architecture**: See `docs/ARCHITECTURE.md`
- **Security Guide**: See `reports/SECURITY_AUDIT.md`
- **Performance Testing**: See `docs/LOAD_TESTING.md` (Day 9)

---

## Support

For issues or questions:
1. Check logs: `docker-compose logs -f app`
2. Review health status: `curl http://localhost:5000/health`
3. Report issues with logs attached
