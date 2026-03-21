"""
app/security.py
---------------
Security module for AI Resume Screener API.

Features:
    - API Key Authentication
    - Rate Limiting (per IP and per API key)
    - Input Validation
    - Request Logging / Audit Trail
    - Security Headers

Configuration via environment variables:
    API_KEY_REQUIRED     - Enable/disable API key auth (default: true in production)
    API_KEYS             - Comma-separated list of valid API keys
    RATE_LIMIT_ENABLED   - Enable/disable rate limiting (default: true)
    RATE_LIMIT_REQUESTS  - Max requests per window (default: 100)
    RATE_LIMIT_WINDOW    - Window in seconds (default: 60)
"""

import hashlib
import hmac
import logging
import os
import re
import secrets
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from functools import wraps
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Tuple

from flask import Flask, Request, Response, g, jsonify, request

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

def _get_bool_env(key: str, default: bool) -> bool:
    """Parse boolean environment variable."""
    value = os.environ.get(key, "").lower()
    if value in ("true", "1", "yes", "on"):
        return True
    if value in ("false", "0", "no", "off"):
        return False
    return default


def _get_int_env(key: str, default: int) -> int:
    """Parse integer environment variable."""
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


class SecurityConfig:
    """Security configuration loaded from environment."""
    
    # API Key Authentication
    API_KEY_REQUIRED: bool = _get_bool_env("API_KEY_REQUIRED", True)
    API_KEYS: List[str] = [
        k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()
    ]
    API_KEY_HEADER: str = os.environ.get("API_KEY_HEADER", "X-API-Key")
    
    # Rate Limiting
    RATE_LIMIT_ENABLED: bool = _get_bool_env("RATE_LIMIT_ENABLED", True)
    RATE_LIMIT_REQUESTS: int = _get_int_env("RATE_LIMIT_REQUESTS", 100)
    RATE_LIMIT_WINDOW: int = _get_int_env("RATE_LIMIT_WINDOW", 60)  # seconds
    RATE_LIMIT_BY_KEY: bool = _get_bool_env("RATE_LIMIT_BY_KEY", True)  # Also limit by API key
    
    # Input Validation
    MAX_RESUME_TEXT_LENGTH: int = _get_int_env("MAX_RESUME_TEXT_LENGTH", 500_000)  # 500KB
    MAX_JOB_DESC_LENGTH: int = _get_int_env("MAX_JOB_DESC_LENGTH", 100_000)  # 100KB
    MAX_FILENAME_LENGTH: int = _get_int_env("MAX_FILENAME_LENGTH", 255)
    MAX_BATCH_FILES: int = _get_int_env("MAX_BATCH_FILES", 50)
    MAX_ZIP_FILES: int = _get_int_env("MAX_ZIP_FILES", 100)
    MAX_ZIP_UNCOMPRESSED: int = _get_int_env("MAX_ZIP_UNCOMPRESSED", 100 * 1024 * 1024)  # 100MB
    
    # Logging
    AUDIT_LOG_ENABLED: bool = _get_bool_env("AUDIT_LOG_ENABLED", True)
    
    # Endpoints that don't require authentication
    PUBLIC_ENDPOINTS: List[str] = ["/health"]


# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═══════════════════════════════════════════════════════════════════════════════

# Configure security logger
security_logger = logging.getLogger("security")
if not security_logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ))
    security_logger.addHandler(handler)
    security_logger.setLevel(logging.INFO)


# ═══════════════════════════════════════════════════════════════════════════════
# RATE LIMITING
# ═══════════════════════════════════════════════════════════════════════════════

class RateLimiter:
    """
    Thread-safe sliding window rate limiter.
    
    Tracks requests per identifier (IP or API key) within a time window.
    """
    
    def __init__(
        self,
        max_requests: int = 100,
        window_seconds: int = 60
    ):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: Dict[str, List[float]] = defaultdict(list)
        self._lock = Lock()
    
    def _cleanup_old_requests(self, identifier: str, now: float) -> None:
        """Remove requests outside the current window."""
        cutoff = now - self.window_seconds
        self._requests[identifier] = [
            t for t in self._requests[identifier] if t > cutoff
        ]
    
    def is_allowed(self, identifier: str) -> Tuple[bool, Dict[str, Any]]:
        """
        Check if a request is allowed for the given identifier.
        
        Returns:
            Tuple of (allowed: bool, info: dict with rate limit details)
        """
        now = time.time()
        
        with self._lock:
            self._cleanup_old_requests(identifier, now)
            current_count = len(self._requests[identifier])
            
            info = {
                "limit": self.max_requests,
                "remaining": max(0, self.max_requests - current_count - 1),
                "reset": int(now + self.window_seconds),
                "window": self.window_seconds,
            }
            
            if current_count >= self.max_requests:
                info["remaining"] = 0
                return False, info
            
            self._requests[identifier].append(now)
            return True, info
    
    def get_usage(self, identifier: str) -> Dict[str, Any]:
        """Get current rate limit usage for an identifier."""
        now = time.time()
        
        with self._lock:
            self._cleanup_old_requests(identifier, now)
            current_count = len(self._requests[identifier])
            
            return {
                "limit": self.max_requests,
                "used": current_count,
                "remaining": max(0, self.max_requests - current_count),
                "reset": int(now + self.window_seconds),
            }


# Global rate limiter instance
_rate_limiter: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """Get or create the global rate limiter."""
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter(
            max_requests=SecurityConfig.RATE_LIMIT_REQUESTS,
            window_seconds=SecurityConfig.RATE_LIMIT_WINDOW
        )
    return _rate_limiter


# ═══════════════════════════════════════════════════════════════════════════════
# API KEY AUTHENTICATION
# ═══════════════════════════════════════════════════════════════════════════════

def _hash_api_key(key: str) -> str:
    """Create a secure hash of an API key for comparison."""
    return hashlib.sha256(key.encode()).hexdigest()


def _constant_time_compare(a: str, b: str) -> bool:
    """Compare strings in constant time to prevent timing attacks."""
    return hmac.compare_digest(a.encode(), b.encode())


def validate_api_key(provided_key: Optional[str]) -> bool:
    """
    Validate an API key against configured keys.
    
    Uses constant-time comparison to prevent timing attacks.
    """
    if not provided_key:
        return False
    
    if not SecurityConfig.API_KEYS:
        # No keys configured - allow all (development mode)
        security_logger.warning("No API keys configured - allowing all requests")
        return True
    
    provided_hash = _hash_api_key(provided_key)
    
    for valid_key in SecurityConfig.API_KEYS:
        valid_hash = _hash_api_key(valid_key)
        if _constant_time_compare(provided_hash, valid_hash):
            return True
    
    return False


def generate_api_key(prefix: str = "ars") -> str:
    """
    Generate a secure API key.
    
    Format: {prefix}_{random_hex}
    Example: ars_a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4
    """
    random_part = secrets.token_hex(16)
    return f"{prefix}_{random_part}"


# ═══════════════════════════════════════════════════════════════════════════════
# INPUT VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

class InputValidationError(ValueError):
    """Raised when input validation fails."""
    pass


def validate_text_input(
    text: Any,
    field_name: str,
    max_length: int,
    allow_empty: bool = False
) -> str:
    """
    Validate text input.
    
    Args:
        text: The input to validate
        field_name: Name of the field (for error messages)
        max_length: Maximum allowed length
        allow_empty: Whether empty strings are allowed
    
    Returns:
        Sanitized text string
    
    Raises:
        InputValidationError: If validation fails
    """
    if text is None:
        if allow_empty:
            return ""
        raise InputValidationError(f"{field_name} is required")
    
    if not isinstance(text, str):
        raise InputValidationError(f"{field_name} must be a string")
    
    # Strip whitespace
    text = text.strip()
    
    if not text and not allow_empty:
        raise InputValidationError(f"{field_name} cannot be empty")
    
    if len(text) > max_length:
        raise InputValidationError(
            f"{field_name} exceeds maximum length of {max_length:,} characters"
        )
    
    return text


def validate_filename(filename: str) -> str:
    """
    Validate and sanitize a filename.
    
    Prevents path traversal and other filename attacks.
    
    Returns:
        Sanitized filename
    
    Raises:
        InputValidationError: If filename is invalid
    """
    if not filename:
        raise InputValidationError("Filename is required")
    
    # Remove any path components
    filename = os.path.basename(filename)
    
    # Check length
    if len(filename) > SecurityConfig.MAX_FILENAME_LENGTH:
        raise InputValidationError(
            f"Filename exceeds maximum length of {SecurityConfig.MAX_FILENAME_LENGTH}"
        )
    
    # Check for null bytes (common attack vector)
    if "\x00" in filename:
        raise InputValidationError("Invalid filename: contains null byte")
    
    # Check for path traversal patterns
    if ".." in filename or filename.startswith("/") or filename.startswith("\\"):
        raise InputValidationError("Invalid filename: path traversal detected")
    
    # Allow only safe characters
    safe_pattern = re.compile(r'^[\w\-. ]+$')
    if not safe_pattern.match(filename):
        raise InputValidationError(
            "Invalid filename: contains disallowed characters"
        )
    
    return filename


def validate_pdf_file(file_bytes: bytes, filename: str) -> None:
    """
    Validate a PDF file.
    
    Checks:
        - File signature (magic bytes)
        - File size
        - Filename extension
    
    Raises:
        InputValidationError: If validation fails
    """
    # Check filename
    validate_filename(filename)
    
    if not filename.lower().endswith(".pdf"):
        raise InputValidationError("Only PDF files are supported")
    
    # Check PDF magic bytes
    if not file_bytes.startswith(b'%PDF'):
        raise InputValidationError(
            "Invalid PDF file: missing PDF signature"
        )
    
    # Size is checked by Flask's MAX_CONTENT_LENGTH


def validate_zip_file(zip_bytes: bytes, filename: str) -> List[str]:
    """
    Validate a ZIP file for security issues.
    
    Protections:
        - ZIP bomb detection (compression ratio)
        - Maximum files limit
        - Path traversal in filenames
    
    Returns:
        List of valid PDF filenames in the ZIP
    
    Raises:
        InputValidationError: If validation fails
    """
    validate_filename(filename)
    
    if not filename.lower().endswith(".zip"):
        raise InputValidationError("Only ZIP files are supported")
    
    try:
        import io
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            # Check for encrypted ZIP
            for info in zf.infolist():
                if info.flag_bits & 0x1:  # Encrypted
                    raise InputValidationError("Encrypted ZIP files are not supported")
            
            # Check total uncompressed size (ZIP bomb protection)
            total_uncompressed = sum(info.file_size for info in zf.infolist())
            if total_uncompressed > SecurityConfig.MAX_ZIP_UNCOMPRESSED:
                raise InputValidationError(
                    f"ZIP file too large when extracted "
                    f"(max {SecurityConfig.MAX_ZIP_UNCOMPRESSED // (1024*1024)}MB)"
                )
            
            # Check compression ratio (ZIP bomb detection)
            compressed_size = len(zip_bytes)
            if compressed_size > 0 and total_uncompressed / compressed_size > 100:
                raise InputValidationError(
                    "ZIP file has suspicious compression ratio"
                )
            
            # Get PDF files and validate filenames
            pdf_files = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                
                # Check for path traversal
                if ".." in info.filename or info.filename.startswith("/"):
                    raise InputValidationError(
                        f"Invalid filename in ZIP: {info.filename}"
                    )
                
                # Only allow PDFs
                if info.filename.lower().endswith(".pdf"):
                    pdf_files.append(info.filename)
            
            # Check file count
            if len(pdf_files) > SecurityConfig.MAX_ZIP_FILES:
                raise InputValidationError(
                    f"ZIP contains too many files (max {SecurityConfig.MAX_ZIP_FILES})"
                )
            
            if not pdf_files:
                raise InputValidationError("ZIP file contains no PDF files")
            
            return pdf_files
            
    except zipfile.BadZipFile:
        raise InputValidationError("Invalid ZIP file")


def validate_batch_files(files: list) -> List[Tuple[str, bytes]]:
    """
    Validate batch file upload.
    
    Returns:
        List of (filename, file_bytes) tuples
    
    Raises:
        InputValidationError: If validation fails
    """
    if not files:
        raise InputValidationError("No files provided")
    
    if len(files) > SecurityConfig.MAX_BATCH_FILES:
        raise InputValidationError(
            f"Too many files (max {SecurityConfig.MAX_BATCH_FILES})"
        )
    
    validated = []
    for f in files:
        if not f or not f.filename:
            continue
        
        try:
            file_bytes = f.read()
            validate_pdf_file(file_bytes, f.filename)
            validated.append((f.filename, file_bytes))
        except InputValidationError:
            raise
        except Exception as e:
            raise InputValidationError(f"Error reading file {f.filename}: {e}")
    
    return validated


# ═══════════════════════════════════════════════════════════════════════════════
# REQUEST HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_client_ip(request: Request) -> str:
    """
    Get the client IP address, accounting for proxies.
    
    Checks X-Forwarded-For header first (for reverse proxy setups).
    """
    # Check for proxy header
    if request.headers.get("X-Forwarded-For"):
        # Get the first IP in the chain (client IP)
        return request.headers["X-Forwarded-For"].split(",")[0].strip()
    
    # Check for real IP header (nginx)
    if request.headers.get("X-Real-IP"):
        return request.headers["X-Real-IP"]
    
    # Fall back to remote address
    return request.remote_addr or "unknown"


def get_api_key(request: Request) -> Optional[str]:
    """Extract API key from request headers."""
    return request.headers.get(SecurityConfig.API_KEY_HEADER)


def mask_api_key(key: Optional[str]) -> str:
    """Mask an API key for logging (show only first/last 4 chars)."""
    if not key or len(key) < 12:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


# ═══════════════════════════════════════════════════════════════════════════════
# AUDIT LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

def log_request(
    request: Request,
    response_status: int,
    api_key: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None
) -> None:
    """
    Log an API request for audit purposes.
    
    Args:
        request: Flask request object
        response_status: HTTP response status code
        api_key: API key used (if any)
        extra: Additional fields to log
    """
    if not SecurityConfig.AUDIT_LOG_ENABLED:
        return
    
    log_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "method": request.method,
        "path": request.path,
        "client_ip": get_client_ip(request),
        "api_key": mask_api_key(api_key),
        "status": response_status,
        "user_agent": request.headers.get("User-Agent", "unknown")[:100],
    }
    
    if extra:
        log_data.update(extra)
    
    # Log at appropriate level based on status
    if response_status >= 500:
        security_logger.error(f"API Request: {log_data}")
    elif response_status >= 400:
        security_logger.warning(f"API Request: {log_data}")
    else:
        security_logger.info(f"API Request: {log_data}")


# ═══════════════════════════════════════════════════════════════════════════════
# FLASK MIDDLEWARE / DECORATORS
# ═══════════════════════════════════════════════════════════════════════════════

def add_security_headers(response: Response) -> Response:
    """Add security headers to response."""
    # Prevent clickjacking
    response.headers["X-Frame-Options"] = "DENY"
    # Prevent MIME type sniffing
    response.headers["X-Content-Type-Options"] = "nosniff"
    # XSS protection (legacy browsers)
    response.headers["X-XSS-Protection"] = "1; mode=block"
    # Referrer policy
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    # Content Security Policy
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    # Cache control for sensitive data
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    
    return response


def require_api_key(f: Callable) -> Callable:
    """
    Decorator to require API key authentication.
    
    Skips authentication for public endpoints.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Skip auth for public endpoints
        if request.path in SecurityConfig.PUBLIC_ENDPOINTS:
            return f(*args, **kwargs)
        
        # Skip if auth not required (development mode)
        if not SecurityConfig.API_KEY_REQUIRED:
            return f(*args, **kwargs)
        
        api_key = get_api_key(request)
        
        if not validate_api_key(api_key):
            log_request(request, 401, api_key)
            return jsonify({
                "error": "Unauthorized",
                "message": f"Valid API key required in {SecurityConfig.API_KEY_HEADER} header"
            }), 401
        
        # Store validated key in g for later use
        g.api_key = api_key
        return f(*args, **kwargs)
    
    return decorated_function


def rate_limit(f: Callable) -> Callable:
    """
    Decorator to apply rate limiting.
    
    Rate limits by IP address and optionally by API key.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Skip if rate limiting disabled
        if not SecurityConfig.RATE_LIMIT_ENABLED:
            return f(*args, **kwargs)
        
        limiter = get_rate_limiter()
        client_ip = get_client_ip(request)
        
        # Check IP-based rate limit
        allowed, info = limiter.is_allowed(f"ip:{client_ip}")
        
        # Also check API key rate limit if enabled and key provided
        if allowed and SecurityConfig.RATE_LIMIT_BY_KEY:
            api_key = get_api_key(request)
            if api_key:
                allowed, info = limiter.is_allowed(f"key:{mask_api_key(api_key)}")
        
        # Add rate limit headers to response
        def add_rate_limit_headers(response: Response) -> Response:
            response.headers["X-RateLimit-Limit"] = str(info["limit"])
            response.headers["X-RateLimit-Remaining"] = str(info["remaining"])
            response.headers["X-RateLimit-Reset"] = str(info["reset"])
            return response
        
        if not allowed:
            response = jsonify({
                "error": "Rate limit exceeded",
                "message": f"Max {info['limit']} requests per {info['window']} seconds",
                "retry_after": info["reset"] - int(time.time())
            })
            response.status_code = 429
            response = add_rate_limit_headers(response)
            log_request(request, 429, get_api_key(request), {"rate_limited": True})
            return response
        
        # Execute the function and add headers to response
        response = f(*args, **kwargs)
        
        # Handle tuple responses (response, status_code)
        if isinstance(response, tuple):
            resp, status = response
            if hasattr(resp, 'headers'):
                resp = add_rate_limit_headers(resp)
            return resp, status
        
        if hasattr(response, 'headers'):
            response = add_rate_limit_headers(response)
        
        return response
    
    return decorated_function


def init_security(app: Flask) -> None:
    """
    Initialize security features for the Flask app.
    
    Sets up:
        - Security headers on all responses
        - Request logging
        - Error handlers
    """
    @app.after_request
    def after_request(response: Response) -> Response:
        """Add security headers and log request."""
        response = add_security_headers(response)
        
        # Log the request
        api_key = getattr(g, 'api_key', None) or get_api_key(request)
        log_request(request, response.status_code, api_key)
        
        return response
    
    @app.errorhandler(413)
    def request_entity_too_large(error):
        """Handle file too large errors."""
        return jsonify({
            "error": "Request too large",
            "message": "File size exceeds maximum allowed (10MB)"
        }), 413
    
    @app.errorhandler(429)
    def rate_limit_exceeded(error):
        """Handle rate limit errors."""
        return jsonify({
            "error": "Rate limit exceeded",
            "message": "Too many requests, please try again later"
        }), 429
    
    # Log security configuration on startup
    security_logger.info(f"Security initialized - API Key Required: {SecurityConfig.API_KEY_REQUIRED}")
    security_logger.info(f"Rate Limiting: {SecurityConfig.RATE_LIMIT_ENABLED} ({SecurityConfig.RATE_LIMIT_REQUESTS}/min)")
    
    if SecurityConfig.API_KEY_REQUIRED and not SecurityConfig.API_KEYS:
        security_logger.warning(
            "API_KEY_REQUIRED=true but no API_KEYS configured! "
            "Set API_KEYS environment variable or disable auth with API_KEY_REQUIRED=false"
        )
