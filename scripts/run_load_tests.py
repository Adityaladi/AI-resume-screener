"""
Run load testing scenarios for Day 9 production hardening.

Modes:
1) local  - Runs Locust and k6 from local environment
2) docker - Runs API + load generators via docker-compose profile

Usage examples:
    python scripts/run_load_tests.py --mode local --base-url http://127.0.0.1:5000 --api-key your-key
    python scripts/run_load_tests.py --mode docker --api-key your-key --skip-k6-stress
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from urllib import error, request
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
LOAD_DIR = ROOT / "load_tests"
LOG_DIR = ROOT / "logs" / "load-tests"


def run_command(command, env=None, log_file=None):
    print(f"\n[run] {' '.join(command)}")
    if log_file:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\n$ {' '.join(command)}\n")
            completed = subprocess.run(command, cwd=str(ROOT), env=env, stdout=f, stderr=f)
    else:
        completed = subprocess.run(command, cwd=str(ROOT), env=env)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}")


def ensure_installed(binary_name):
    return shutil.which(binary_name) is not None


def ensure_docker_ready():
    if not ensure_installed("docker"):
        raise RuntimeError("docker is not installed or not in PATH")

    try:
        completed = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if completed.returncode != 0:
            raise RuntimeError
    except Exception:
        raise RuntimeError(
            "Docker daemon is not reachable. Start Docker Desktop fully and wait "
            "until status is 'Engine running' before rerunning load tests."
        )


def build_log_file_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return LOG_DIR / f"docker-build-{stamp}.log"


def wait_for_api(base_url, health_path, timeout_seconds):
    url = f"{base_url.rstrip('/')}{health_path}"
    deadline = time.time() + timeout_seconds
    last_error = None

    print(f"Checking API availability at {url} (timeout: {timeout_seconds}s)")

    while time.time() < deadline:
        try:
            with request.urlopen(url, timeout=3) as response:
                status = response.status
                if status == 200:
                    print("API is reachable.")
                    return
                last_error = f"Unexpected status code: {status}"
        except error.URLError as exc:
            last_error = str(exc)
        except Exception as exc:  # pragma: no cover - defensive
            last_error = str(exc)

        time.sleep(1)

    localhost_hint = ""
    if "localhost" in base_url:
        localhost_hint = (
            "\nHint: try --base-url http://127.0.0.1:5000 to avoid IPv6 localhost issues."
        )

    raise RuntimeError(
        "API is not reachable before load test start. "
        f"Last error: {last_error}. "
        "Make sure the API server is running and listening on the configured address."
        f"{localhost_hint}"
    )


def _service_names(args):
    services = []
    if not args.skip_locust:
        services.append("load-locust")
    if not args.skip_k6_smoke:
        services.append("load-k6-smoke")
    if not args.skip_k6_stress:
        services.append("load-k6-stress")
    return services


def run_docker_mode(args, env):
    ensure_docker_ready()

    services = _service_names(args)
    if not services:
        print("No load generators selected; nothing to run.")
        return

    compose_cmd = ["docker", "compose", "--profile", "load-test"]
    app_build_cmd = ["docker", "compose", "build", "app", "--progress", "plain"]
    build_log = build_log_file_path()

    print("\n=== Docker Mode ===")
    print(f"Build log: {build_log}")
    print("Building app image...")
    run_command(app_build_cmd, env=env, log_file=str(build_log))
    print("Starting app service...")
    run_command(compose_cmd + ["up", "-d", "app"], env=env)

    if not args.skip_health_check:
        wait_for_api(args.base_url, args.health_path, args.startup_timeout)

    for service in services:
        print(f"\nRunning service: {service}")
        run_command(compose_cmd + ["run", "--rm", service], env=env)

    print("\nDocker mode load tests completed.")
    if args.auto_down:
        print("Shutting down compose services...")
        run_command(compose_cmd + ["down"], env=env)


def run_local_mode(args, env):
    print("\n=== Local Mode ===")
    if not args.skip_health_check:
        wait_for_api(args.base_url, args.health_path, args.startup_timeout)

    if not args.skip_locust:
        run_command(
            [
                sys.executable,
                "-m",
                "locust",
                "-f",
                str(LOAD_DIR / "locustfile.py"),
                "--host",
                args.base_url,
                "--headless",
                "-u",
                str(args.locust_users),
                "-r",
                str(args.locust_spawn_rate),
                "--run-time",
                args.locust_duration,
            ],
            env=env,
        )

    if not args.skip_k6_smoke:
        if not ensure_installed("k6"):
            raise RuntimeError("k6 is not installed or not in PATH")
        run_command(
            [
                "k6",
                "run",
                str(LOAD_DIR / "k6_smoke.js"),
            ],
            env={**env, "BASE_URL": args.base_url},
        )

    if not args.skip_k6_stress:
        if not ensure_installed("k6"):
            raise RuntimeError("k6 is not installed or not in PATH")
        run_command(
            [
                "k6",
                "run",
                str(LOAD_DIR / "k6_stress.js"),
            ],
            env={**env, "BASE_URL": args.base_url},
        )


def main():
    parser = argparse.ArgumentParser(description="Run API load tests")
    parser.add_argument("--mode", choices=["local", "docker"], default="local")
    parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--health-path", default="/health")
    parser.add_argument("--startup-timeout", type=int, default=30)
    parser.add_argument("--skip-health-check", action="store_true")
    parser.add_argument("--auto-down", action="store_true")
    parser.add_argument("--locust-users", type=int, default=40)
    parser.add_argument("--locust-spawn-rate", type=int, default=10)
    parser.add_argument("--locust-duration", default="2m")
    parser.add_argument("--skip-locust", action="store_true")
    parser.add_argument("--skip-k6-smoke", action="store_true")
    parser.add_argument("--skip-k6-stress", action="store_true")
    args = parser.parse_args()

    env = os.environ.copy()
    env["API_KEY"] = args.api_key
    env["LOAD_TEST_API_KEY"] = args.api_key
    env["LOAD_TEST_DATA_FILE"] = str(LOAD_DIR / "payloads.json")
    env["LOCUST_USERS"] = str(args.locust_users)
    env["LOCUST_SPAWN_RATE"] = str(args.locust_spawn_rate)
    env["LOCUST_DURATION"] = args.locust_duration

    print("=== Load Test Runner ===")
    print(f"Mode: {args.mode}")
    print(f"Base URL: {args.base_url}")
    print(f"API key: {'set' if args.api_key else 'not set'}")

    if args.mode == "docker":
        run_docker_mode(args, env)
    else:
        run_local_mode(args, env)

    print("\nAll requested load tests completed.")


if __name__ == "__main__":
    main()
