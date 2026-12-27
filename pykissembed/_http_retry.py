"""Shared HTTP status classification for transient provider failures."""

_HTTP_TOO_MANY_REQUESTS = 429
_HTTP_SERVER_ERROR_MIN = 500
_HTTP_SERVER_ERROR_MAX = 600
_NO_STATUSES: frozenset[int] = frozenset()


def is_retryable_status(status_code: object, extra_statuses: frozenset[int]) -> bool:
    """Classify a status code as a rate limit or server failure worth retrying.

    Parameters
    ----------
    status_code : object
        Status reported by the provider; anything but an integer is permanent.
    extra_statuses : frozenset[int]
        Further status codes this provider is known to recover from.

    Returns
    -------
    bool
        Whether the status is transient.
    """
    return isinstance(status_code, int) and (
        status_code in extra_statuses
        or status_code == _HTTP_TOO_MANY_REQUESTS
        or _HTTP_SERVER_ERROR_MIN <= status_code < _HTTP_SERVER_ERROR_MAX
    )


def is_retryable_http_error(
    exc: Exception,
    timeout_error: type[Exception],
    *,
    http_error: type[Exception] | None = None,
    extra_statuses: frozenset[int] = _NO_STATUSES,
) -> bool:
    """Classify timeout, rate-limit, and server failures for retry.

    Parameters
    ----------
    exc : Exception
        Failure raised by a provider request.
    timeout_error : type[Exception]
        Provider timeout exception type.
    http_error : type[Exception] | None
        Required HTTP exception type, if the provider exposes one.
    extra_statuses : frozenset[int]
        Further status codes this provider is known to recover from.

    Returns
    -------
    bool
        Whether the failure is transient under the provider's exception contract.
    """
    if isinstance(exc, timeout_error):
        return True
    # Jev accepts response-bearing failures from its generic request boundary;
    # the embedding transports require their HTTPError type before reading a status.
    if http_error is not None and not isinstance(exc, http_error):
        return False
    response = getattr(exc, "response", None)
    return is_retryable_status(getattr(response, "status_code", None), extra_statuses)
