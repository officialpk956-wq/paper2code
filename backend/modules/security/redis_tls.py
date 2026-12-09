"""Configure Redis TLS without modifying global client behavior."""

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def secure_redis_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "rediss":
        return url
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["ssl_cert_reqs"] = "required"
    query["ssl_check_hostname"] = "true"
    return urlunsplit(parts._replace(query=urlencode(query)))
