class AppError(Exception):
    """Base application exception."""

    def __init__(self, message: str, status_code: int = 500, error_code: str = "internal_error"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class GeminiRateLimitError(AppError):
    """Raised when Gemini API returns HTTP 429 / RESOURCE_EXHAUSTED."""

    def __init__(
        self,
        message: str = "AI service rate limit exceeded. Please try again shortly.",
    ):
        super().__init__(
            message=message,
            status_code=429,
            error_code="ai_rate_limit_exceeded",
        )


class GeminiServiceError(AppError):
    """Raised when Gemini API fails or returns invalid output."""

    def __init__(
        self,
        message: str = "AI service failed to process the request. Please try again.",
        status_code: int = 502,
    ):
        super().__init__(
            message=message,
            status_code=status_code,
            error_code="ai_service_error",
        )
