# CI/CD Pipeline Setup Guide

Complete guide for understanding, configuring, and maintaining the GitHub Actions CI/CD pipeline for AI Resume Screener.

---

## Table of Contents

1. [Overview](#overview)
2. [Workflow Architecture](#workflow-architecture)
3. [Required Secrets Configuration](#required-secrets-configuration)
4. [Workflow Details](#workflow-details)
5. [Status Badges](#status-badges)
6. [Local Testing with Act](#local-testing-with-act)
7. [Deployment Procedures](#deployment-procedures)
8. [Troubleshooting](#troubleshooting)
9. [Best Practices](#best-practices)

---

## Overview

The AI Resume Screener project uses **GitHub Actions** for comprehensive CI/CD automation:

- **Automated Testing**: Run tests on every push and pull request
- **Code Quality**: Enforce formatting, linting, and security standards
- **Docker Builds**: Multi-platform container images with vulnerability scanning
- **Security Scanning**: SAST, dependency scanning, secret detection
- **Automated Deployment**: Staging and production deployment with rollback capabilities

### Workflow Triggers

| Workflow | Push | PR | Manual | Schedule |
|----------|------|----|--------|----------|
| Test | ✅ | ✅ | ✅ | - |
| Docker Build | ✅ (main/develop) | ✅ | ✅ | - |
| Security | ✅ (main/develop) | ✅ | ✅ | ✅ (weekly) |
| Deploy | ✅ (main only) | - | ✅ | - |

---

## Workflow Architecture

### 1. Test Workflow (`.github/workflows/test.yml`)

**Purpose**: Validate code quality and functionality across multiple Python versions and platforms.

**Triggers**:
- Push to any branch
- Pull requests to `main` or `develop`
- Manual workflow dispatch

**Jobs**:
```yaml
lint → test-matrix → coverage → docker-build-test
```

**Key Features**:
- **Code Quality Checks**: Black, isort, flake8
- **Matrix Testing**: Python 3.10, 3.11, 3.12 on Ubuntu & Windows
- **Coverage Reporting**: Codecov integration (85%+ target)
- **Docker Verification**: Ensures Dockerfile builds successfully

**Artifacts**:
- Test results (JUnit XML)
- Coverage reports (HTML & XML)
- Docker build logs

---

### 2. Docker Build Workflow (`.github/workflows/docker-build.yml`)

**Purpose**: Build, test, and publish multi-platform Docker images to GitHub Container Registry.

**Triggers**:
- Push to `main` or `develop` branches
- Pull requests (build only, no push)
- Manual workflow dispatch
- Release tags (`v*.*.*`)

**Jobs**:
```yaml
build → test-image → scan → sbom → push → cleanup
```

**Key Features**:
- **Multi-platform Builds**: linux/amd64, linux/arm64
- **SBOM Generation**: Software Bill of Materials for compliance
- **Vulnerability Scanning**: Trivy scans with severity filtering
- **Image Testing**: Automated smoke tests on built images
- **Smart Tagging**: 
  - `latest` (main branch)
  - `develop` (develop branch)
  - `pr-123` (pull requests)
  - `v1.2.3` (semver tags)
  - `sha-abc123` (commit SHA)

**Registry**: `ghcr.io/your-org/ai-resume-screener`

**Image Variants**:
- `latest` - Production-ready image
- `develop` - Development branch
- `testing` - Testing target with all test dependencies

---

### 3. Security Workflow (`.github/workflows/security.yml`)

**Purpose**: Comprehensive security scanning across multiple dimensions.

**Triggers**:
- Push to `main` or `develop`
- Pull requests
- Manual workflow dispatch
- Scheduled: Weekly on Sunday at 2 AM UTC

**Jobs**:
```yaml
dependency-scan → codeql → bandit → secrets → docker-scan → license-check
```

**Security Layers**:

#### a) Dependency Scanning
- **Safety**: Python package vulnerability database
- **pip-audit**: PyPI advisory database
- **Severity Threshold**: HIGH and CRITICAL only

#### b) Static Analysis (SAST)
- **CodeQL**: GitHub's semantic code analysis
- **Bandit**: Python-specific security linter
- **Supported Languages**: Python, JavaScript (frontend)

#### c) Secret Detection
- **TruffleHog**: Entropy-based secret scanning
- **Gitleaks**: Git history secret detection
- **Scans**: Full repository history

#### d) Container Security
- **Trivy**: Container image vulnerability scanner
- **Grype**: Alternative vulnerability scanner
- **Scan Targets**: OS packages, application dependencies

#### e) License Compliance
- **pip-licenses**: License compatibility checking
- **Allowlist**: MIT, Apache-2.0, BSD-3-Clause, ISC

**Automated Actions**:
- Critical findings create GitHub Issues automatically
- SARIF uploads to GitHub Security tab
- Fail builds on CRITICAL vulnerabilities

---

### 4. Deploy Workflow (`.github/workflows/deploy.yml`)

**Purpose**: Automated deployment to staging and production environments with health checks.

**Triggers**:
- Push to `main` (auto-deploy to staging)
- Manual workflow dispatch (staging or production)
- Release creation (production deployment)

**Jobs**:
```yaml
pre-deploy-checks → build-deploy-image → deploy-staging → smoke-tests → deploy-production → post-deploy
```

**Environments**:
- **Staging**: `https://staging.example.com`
- **Production**: `https://api.example.com`

**Deployment Targets** (configurable):
1. **Docker Compose** (default, enabled)
2. **AWS ECS** (template provided, disabled)
3. **Kubernetes** (template provided, disabled)

**Safety Features**:
- Pre-deployment security checks
- Health check validation (30s timeout, 3 retries)
- Smoke tests on deployed endpoints
- Automatic rollback on failure
- Manual approval for production
- Deployment notifications (Slack/Discord ready)

**Health Checks**:
```bash
GET /health          → 200 OK
GET /api/categories  → Valid JSON response
```

---

## Required Secrets Configuration

Configure these secrets in **GitHub Repository Settings → Secrets and variables → Actions**.

### Core Secrets (Required)

| Secret Name | Description | Example | Required For |
|-------------|-------------|---------|--------------|
| `CODECOV_TOKEN` | Codecov upload token | `abc123...` | Test workflow |
| `GHCR_TOKEN` | GitHub Container Registry PAT | `ghp_...` | Docker build/push |

### AWS Deployment (Optional - ECS)

| Secret Name | Description | Example | Required For |
|-------------|-------------|---------|--------------|
| `AWS_ACCESS_KEY_ID` | AWS IAM access key | `AKIAIOSFODNN7EXAMPLE` | AWS ECS deploy |
| `AWS_SECRET_ACCESS_KEY` | AWS IAM secret key | `wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY` | AWS ECS deploy |
| `AWS_REGION` | AWS region | `us-east-1` | AWS ECS deploy |
| `ECS_CLUSTER` | ECS cluster name | `ai-resume-cluster` | AWS ECS deploy |
| `ECS_SERVICE` | ECS service name | `ai-resume-service` | AWS ECS deploy |
| `ECS_TASK_DEFINITION` | Task definition family | `ai-resume-task` | AWS ECS deploy |

### Kubernetes Deployment (Optional)

| Secret Name | Description | Example | Required For |
|-------------|-------------|---------|--------------|
| `KUBE_CONFIG` | Base64-encoded kubeconfig | `apiVersion: v1...` | K8s deploy |
| `K8S_NAMESPACE` | Kubernetes namespace | `ai-resume-screener` | K8s deploy |

### Notification Integrations (Optional)

| Secret Name | Description | Example | Required For |
|-------------|-------------|---------|--------------|
| `SLACK_WEBHOOK_URL` | Slack incoming webhook | `https://hooks.slack.com/...` | Notifications |
| `DISCORD_WEBHOOK_URL` | Discord webhook | `https://discord.com/api/webhooks/...` | Notifications |

### Docker Registry (Alternative to GHCR)

| Secret Name | Description | Example | Required For |
|-------------|-------------|---------|--------------|
| `DOCKER_USERNAME` | Docker Hub username | `myusername` | Docker Hub push |
| `DOCKER_PASSWORD` | Docker Hub PAT | `dckr_pat_...` | Docker Hub push |

---

## Workflow Details

### Test Workflow Configuration

**File**: `.github/workflows/test.yml`

**Matrix Strategy**:
```yaml
strategy:
  matrix:
    python-version: ['3.10', '3.11', '3.12']
    os: [ubuntu-latest, windows-latest]
```

**Coverage Requirements**:
- **Minimum**: 80%
- **Target**: 85%+
- **Current**: ~90%

**Lint Configuration**:
```bash
black --check .                    # Code formatting
isort --check-only --profile black  # Import sorting
flake8 --max-line-length=88        # Style guide enforcement
```

**Test Execution**:
```bash
pytest tests/ \
  --cov=app \
  --cov=utils \
  --cov-report=html \
  --cov-report=xml \
  --junitxml=test-results.xml \
  --verbose
```

---

### Docker Build Configuration

**File**: `.github/workflows/docker-build.yml`

**Build Arguments**:
```dockerfile
--build-arg BUILD_DATE=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
--build-arg VCS_REF=${{ github.sha }}
--build-arg VERSION=${{ github.ref_name }}
```

**Image Labels** (OCI compliant):
```yaml
org.opencontainers.image.source: ${{ github.event.repository.html_url }}
org.opencontainers.image.revision: ${{ github.sha }}
org.opencontainers.image.created: ${{ github.event.head_commit.timestamp }}
```

**Trivy Scan Configuration**:
```yaml
severity: 'CRITICAL,HIGH'
exit-code: '1'           # Fail on vulnerabilities
format: 'sarif'          # Upload to GitHub Security
```

---

### Security Workflow Configuration

**File**: `.github/workflows/security.yml`

**CodeQL Languages**:
```yaml
language: ['python']
queries: security-and-quality
```

**Bandit Configuration**:
```bash
bandit -r app/ utils/ \
  -f json \
  -o bandit-report.json \
  -ll                    # Low confidence, low severity
```

**Secret Scanning Patterns**:
- AWS keys
- API tokens
- Private keys
- Database credentials
- OAuth tokens
- Generic high-entropy strings (>4.5 Shannon entropy)

---

### Deploy Workflow Configuration

**File**: `.github/workflows/deploy.yml`

**Environment Variables**:
```yaml
STAGING_URL: https://staging.example.com
PRODUCTION_URL: https://api.example.com
HEALTH_CHECK_TIMEOUT: 30
HEALTH_CHECK_RETRIES: 3
```

**Deployment Strategies**:

1. **Docker Compose** (Default):
```bash
docker-compose pull
docker-compose up -d
docker-compose ps
```

2. **AWS ECS**:
```bash
aws ecs update-service \
  --cluster $ECS_CLUSTER \
  --service $ECS_SERVICE \
  --force-new-deployment
```

3. **Kubernetes**:
```bash
kubectl set image deployment/ai-resume-screener \
  app=ghcr.io/your-org/ai-resume-screener:$TAG
kubectl rollout status deployment/ai-resume-screener
```

---

## Status Badges

Add these badges to your `README.md` to display workflow status:

### Test Workflow
```markdown
[![Tests](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/test.yml/badge.svg)](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/test.yml)
```

### Docker Build
```markdown
[![Docker Build](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/docker-build.yml/badge.svg)](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/docker-build.yml)
```

### Security Scan
```markdown
[![Security Scan](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/security.yml/badge.svg)](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/security.yml)
```

### Code Coverage (Codecov)
```markdown
[![codecov](https://codecov.io/gh/YOUR_ORG/AI-Resume-screener/branch/main/graph/badge.svg)](https://codecov.io/gh/YOUR_ORG/AI-Resume-screener)
```

### Docker Image
```markdown
[![Docker Image](https://ghcr-badge.deta.dev/YOUR_ORG/ai-resume-screener/latest_tag?trim=major&label=latest)](https://github.com/YOUR_ORG/AI-Resume-screener/pkgs/container/ai-resume-screener)
```

### Combined Badge Section
```markdown
## Status

[![Tests](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/test.yml/badge.svg)](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/test.yml)
[![Docker Build](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/docker-build.yml/badge.svg)](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/docker-build.yml)
[![Security](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/security.yml/badge.svg)](https://github.com/YOUR_ORG/AI-Resume-screener/actions/workflows/security.yml)
[![codecov](https://codecov.io/gh/YOUR_ORG/AI-Resume-screener/branch/main/graph/badge.svg)](https://codecov.io/gh/YOUR_ORG/AI-Resume-screener)
```

**Replace** `YOUR_ORG` with your GitHub organization or username.

---

## Local Testing with Act

**Act** allows you to test GitHub Actions workflows locally using Docker.

### Installation

**macOS**:
```bash
brew install act
```

**Linux**:
```bash
curl https://raw.githubusercontent.com/nektos/act/master/install.sh | sudo bash
```

**Windows**:
```bash
choco install act-cli
```

### Basic Usage

**List available workflows**:
```bash
act -l
```

**Run test workflow**:
```bash
act push -W .github/workflows/test.yml
```

**Run specific job**:
```bash
act -j lint
act -j test-matrix
```

**Use specific platform**:
```bash
act -P ubuntu-latest=catthehacker/ubuntu:act-latest
```

### Secrets for Local Testing

Create `.secrets` file:
```env
CODECOV_TOKEN=test-token
GHCR_TOKEN=test-token
AWS_ACCESS_KEY_ID=test-key
```

Run with secrets:
```bash
act --secret-file .secrets
```

### Common Act Commands

```bash
# Dry run (show what would run)
act -n

# Run with verbose output
act -v

# Run pull_request event
act pull_request

# Run workflow_dispatch event
act workflow_dispatch -W .github/workflows/test.yml

# Use specific Docker image
act -P ubuntu-latest=ubuntu:22.04

# Skip specific steps
act --skip-checkout
```

### Limitations

- **Docker-in-Docker**: Some Docker operations may not work
- **GitHub-specific actions**: Some actions require GitHub context
- **Secrets**: Sensitive operations should be tested in GitHub
- **Matrix builds**: May be slow locally

---

## Deployment Procedures

### Manual Deployment to Staging

1. **Navigate to Actions tab** in GitHub
2. **Select "Deploy to Staging/Production"** workflow
3. **Click "Run workflow"**
4. **Select**:
   - Branch: `main` or `develop`
   - Environment: `staging`
5. **Click "Run workflow"**

**Expected Duration**: 3-5 minutes

---

### Manual Deployment to Production

1. **Navigate to Actions tab**
2. **Select "Deploy to Staging/Production"** workflow
3. **Click "Run workflow"**
4. **Select**:
   - Branch: `main` (only)
   - Environment: `production`
5. **Click "Run workflow"**
6. **Wait for manual approval** (if configured)

**Expected Duration**: 5-8 minutes

---

### Rollback Procedure

**Docker Compose Rollback**:
```bash
# List previous images
docker images ghcr.io/your-org/ai-resume-screener

# Update docker-compose.yml to use previous tag
image: ghcr.io/your-org/ai-resume-screener:sha-abc123

# Redeploy
docker-compose up -d
```

**AWS ECS Rollback**:
```bash
# List task definitions
aws ecs list-task-definitions --family-prefix ai-resume-task

# Update service to previous revision
aws ecs update-service \
  --cluster ai-resume-cluster \
  --service ai-resume-service \
  --task-definition ai-resume-task:42
```

**Kubernetes Rollback**:
```bash
# View rollout history
kubectl rollout history deployment/ai-resume-screener

# Rollback to previous version
kubectl rollout undo deployment/ai-resume-screener

# Rollback to specific revision
kubectl rollout undo deployment/ai-resume-screener --to-revision=3
```

---

## Troubleshooting

### Common Issues and Solutions

#### 1. Test Workflow Failures

**Issue**: Tests pass locally but fail in CI
```
Error: ModuleNotFoundError: No module named 'sentence_transformers'
```

**Solution**:
```bash
# Ensure requirements.txt is up to date
pip freeze > requirements.txt

# Verify Docker build includes all dependencies
docker build --target testing -t test-image .
docker run test-image pytest tests/
```

---

#### 2. Docker Build Timeouts

**Issue**: Build exceeds 6-hour limit
```
Error: The job running on runner GitHub Actions X has exceeded the maximum execution time
```

**Solution**:
```yaml
# Use Docker layer caching
- name: Setup Docker Buildx
  uses: docker/setup-buildx-action@v3
  with:
    buildkitd-flags: --debug

# Add cache configuration
- name: Cache Docker layers
  uses: actions/cache@v3
  with:
    path: /tmp/.buildx-cache
    key: ${{ runner.os }}-buildx-${{ github.sha }}
    restore-keys: |
      ${{ runner.os }}-buildx-
```

---

#### 3. Trivy Scan Failures

**Issue**: Trivy finds vulnerabilities in base images
```
Error: Total: 5 (CRITICAL: 2, HIGH: 3)
```

**Solution**:
```bash
# Update base image in Dockerfile
FROM python:3.11-slim-bookworm  # Use latest stable Debian

# Suppress false positives (use sparingly)
- name: Run Trivy scanner
  with:
    trivyignores: .trivyignore
```

Create `.trivyignore`:
```
# CVE-2023-XXXXX - False positive, not applicable
CVE-2023-12345
```

---

#### 4. Codecov Upload Failures

**Issue**: Coverage reports not uploading
```
Error: Codecov token not found
```

**Solution**:
1. Get token from https://codecov.io/
2. Add to GitHub Secrets as `CODECOV_TOKEN`
3. Verify workflow uses correct token reference:
```yaml
- name: Upload coverage to Codecov
  uses: codecov/codecov-action@v3
  with:
    token: ${{ secrets.CODECOV_TOKEN }}
    files: ./coverage.xml
```

---

#### 5. GHCR Push Permission Denied

**Issue**: Cannot push to GitHub Container Registry
```
Error: denied: permission_denied: write_package
```

**Solution**:
```bash
# Create Personal Access Token (PAT) with permissions:
# - write:packages
# - read:packages
# - delete:packages (optional)

# Add to GitHub Secrets as GHCR_TOKEN

# Update workflow:
- name: Login to GHCR
  uses: docker/login-action@v3
  with:
    registry: ghcr.io
    username: ${{ github.actor }}
    password: ${{ secrets.GHCR_TOKEN }}
```

---

#### 6. Deploy Workflow Health Check Failures

**Issue**: Health checks timeout
```
Error: Health check failed after 3 attempts
```

**Solution**:
```bash
# Increase timeout in workflow
HEALTH_CHECK_TIMEOUT: 60
HEALTH_CHECK_RETRIES: 5

# Verify service is actually running
docker-compose ps
docker-compose logs app

# Check if port is exposed
curl -v http://localhost:8000/health

# Verify environment variables
docker-compose exec app env | grep -E 'SECRET_KEY|API_KEY'
```

---

#### 7. CodeQL Analysis Failures

**Issue**: CodeQL out of memory
```
Error: CodeQL database creation failed: out of memory
```

**Solution**:
```yaml
- name: Initialize CodeQL
  uses: github/codeql-action/init@v2
  with:
    languages: python
    ram: 4096  # Increase RAM allocation
    threads: 2  # Reduce thread count
```

---

#### 8. Bandit False Positives

**Issue**: Bandit flags secure code as vulnerable
```
[B603] subprocess_without_shell_equals_true
```

**Solution**:
Create `.bandit` config:
```yaml
skips:
  - B603  # subprocess without shell=True (if false positive)

exclude_dirs:
  - tests/
  - venv/
```

Update workflow:
```bash
bandit -r app/ utils/ --configfile .bandit
```

---

#### 9. Matrix Build Failures

**Issue**: Specific Python version fails
```
Error: Python 3.12 tests failing on Windows
```

**Solution**:
```yaml
strategy:
  matrix:
    python-version: ['3.10', '3.11', '3.12']
    os: [ubuntu-latest, windows-latest]
    exclude:
      - python-version: '3.12'
        os: windows-latest  # Temporarily exclude
  fail-fast: false  # Continue other jobs
```

---

#### 10. Secret Scanning False Positives

**Issue**: TruffleHog/Gitleaks flag test fixtures
```
Found AWS key in tests/fixtures/sample_resume.txt
```

**Solution**:
Create `.gitleaks.toml`:
```toml
[allowlist]
paths = [
  "tests/fixtures/*",
  "docs/examples/*"
]

regexes = [
  "AKIA[0-9A-Z]{16}TEST"  # Test AWS keys
]
```

Update workflow:
```bash
gitleaks detect --config .gitleaks.toml
```

---

### Debugging Workflows

**Enable debug logging**:
1. Go to **Settings → Secrets → Actions**
2. Add secret: `ACTIONS_STEP_DEBUG` = `true`
3. Re-run workflow

**View detailed logs**:
```bash
# Download workflow logs locally
gh run download <run-id>

# View specific job logs
gh run view <run-id> --log --job <job-id>
```

**SSH into runner** (for self-hosted runners):
```yaml
- name: Setup tmate session
  uses: mxschmitt/action-tmate@v3
  if: failure()  # Only on failure
```

---

## Best Practices

### 1. Branch Protection Rules

Configure in **Settings → Branches → Branch protection rules**:

**For `main` branch**:
- ✅ Require pull request reviews (1 approval)
- ✅ Require status checks to pass:
  - `lint`
  - `test-matrix`
  - `docker-build`
  - `codeql`
- ✅ Require branches to be up to date
- ✅ Require signed commits (recommended)
- ✅ Include administrators

**For `develop` branch**:
- ✅ Require status checks (same as main)
- ⬜ Require pull request reviews (optional)

---

### 2. Workflow Optimization

**Use caching**:
```yaml
- name: Cache pip packages
  uses: actions/cache@v3
  with:
    path: ~/.cache/pip
    key: ${{ runner.os }}-pip-${{ hashFiles('requirements.txt') }}
```

**Parallelize jobs**:
```yaml
jobs:
  lint:
    runs-on: ubuntu-latest
  test:
    runs-on: ubuntu-latest
  # Both run in parallel
```

**Use job dependencies**:
```yaml
jobs:
  build:
    runs-on: ubuntu-latest
  deploy:
    needs: build  # Wait for build to complete
    runs-on: ubuntu-latest
```

---

### 3. Security Best Practices

**Never log secrets**:
```yaml
- name: Deploy
  run: |
    echo "Deploying to ${{ secrets.ENVIRONMENT }}"  # ❌ BAD
    echo "Deploying to production"                  # ✅ GOOD
```

**Use environment protection**:
```yaml
jobs:
  deploy:
    environment:
      name: production
      url: https://api.example.com
    # Requires manual approval
```

**Limit permissions**:
```yaml
permissions:
  contents: read
  packages: write
  security-events: write
```

---

### 4. Notification Strategy

**Success notifications** (optional):
- Slack message on production deploy
- Discord webhook for releases

**Failure notifications** (critical):
- Email to on-call engineer
- Slack alert for security vulnerabilities
- GitHub Issue for critical findings

**Example Slack notification**:
```yaml
- name: Notify Slack
  if: failure()
  uses: slackapi/slack-github-action@v1
  with:
    webhook-url: ${{ secrets.SLACK_WEBHOOK_URL }}
    payload: |
      {
        "text": "❌ Deploy failed: ${{ github.workflow }}",
        "blocks": [
          {
            "type": "section",
            "text": {
              "type": "mrkdwn",
              "text": "*Deploy Failed*\n${{ github.event.head_commit.message }}"
            }
          }
        ]
      }
```

---

### 5. Versioning Strategy

**Semantic Versioning** (SemVer):
```
v1.2.3
 │ │ └─ Patch: Bug fixes
 │ └─── Minor: New features (backward compatible)
 └───── Major: Breaking changes
```

**Git Tags**:
```bash
# Create annotated tag
git tag -a v1.2.3 -m "Release version 1.2.3"

# Push to trigger release workflows
git push origin v1.2.3
```

**Automated versioning** (recommended):
```yaml
- name: Bump version
  uses: anothrNick/github-tag-action@1.61.0
  env:
    GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
    WITH_V: true
    DEFAULT_BUMP: patch
```

---

### 6. Monitoring and Observability

**Key Metrics to Track**:
- Workflow success rate (target: >95%)
- Average workflow duration (target: <10 minutes)
- Time to deploy (target: <15 minutes)
- Test coverage trend (target: increasing)
- Security vulnerabilities (target: 0 critical)

**GitHub Actions Dashboard**:
- https://github.com/YOUR_ORG/AI-Resume-screener/actions

**Recommended Tools**:
- **Codecov**: Test coverage tracking
- **Sentry**: Error tracking in production
- **Datadog/New Relic**: Application performance monitoring
- **Grafana**: Metrics visualization

---

### 7. Cost Optimization

**GitHub Actions Minutes**:
- Free tier: 2,000 minutes/month (Ubuntu)
- Windows builds: 2x multiplier
- macOS builds: 10x multiplier

**Optimization Strategies**:
```yaml
# Run expensive jobs only on main/develop
if: github.ref == 'refs/heads/main' || github.ref == 'refs/heads/develop'

# Skip duplicate jobs
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

# Use self-hosted runners for heavy workloads
runs-on: self-hosted
```

---

### 8. Documentation Standards

**Commit Messages**:
```
feat: Add health check endpoint
fix: Resolve Docker build cache issue
docs: Update CI/CD setup guide
test: Add integration tests for /predict
chore: Bump dependencies
ci: Add CodeQL security scanning
```

**Pull Request Template** (`.github/PULL_REQUEST_TEMPLATE.md`):
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Checklist
- [ ] Tests pass locally
- [ ] Added/updated tests
- [ ] Updated documentation
- [ ] No new security vulnerabilities
```

---

## Next Steps

After completing CI/CD setup:

1. **Configure Secrets**: Add all required secrets to GitHub
2. **Test Workflows**: Push a commit to trigger workflows
3. **Monitor First Run**: Verify all jobs complete successfully
4. **Add Badges**: Update README.md with status badges
5. **Configure Branch Protection**: Enforce workflow checks
6. **Set Up Notifications**: Configure Slack/Discord webhooks
7. **Document Runbook**: Create operations playbook
8. **Train Team**: Share CI/CD documentation with team

---

## Additional Resources

- **GitHub Actions Documentation**: https://docs.github.com/actions
- **Docker Best Practices**: https://docs.docker.com/develop/dev-best-practices/
- **Security Scanning Guide**: https://github.com/features/security
- **Act Documentation**: https://github.com/nektos/act
- **Codecov Documentation**: https://docs.codecov.io/

---

## Support

For issues or questions:
1. Check [Troubleshooting](#troubleshooting) section
2. Review workflow logs in GitHub Actions tab
3. Open an issue on GitHub
4. Contact DevOps team

---

**Document Version**: 1.0  
**Last Updated**: 2026-03-20  
**Maintained By**: DevOps Team
