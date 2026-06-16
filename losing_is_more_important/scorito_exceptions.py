"""Scorito client exceptions."""


class ScoritoError(Exception):
    """Base exception for Scorito client errors."""


class ScoritoAuthError(ScoritoError):
    """Authentication or authorization failure."""


class ScoritoRateLimitError(ScoritoError):
    """Rate limit exceeded."""


class ScoritoEmptyResponseError(ScoritoError):
    """Empty or unusable response."""


class ScoritoIncompleteDataError(ScoritoError):
    """Match data is missing required fields."""
