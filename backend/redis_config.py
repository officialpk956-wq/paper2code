import redis

from backend.config import RedisSettings
from backend.modules.security.redis_tls import secure_redis_url

_settings = RedisSettings.from_env()
REDIS_CACHE_URL = _settings.cache
REDIS_SESSIONS_URL = _settings.sessions
REDIS_RATE_LIMIT_URL = _settings.rate_limit

try:
    cache_redis = redis.from_url(
        secure_redis_url(REDIS_CACHE_URL),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    cache_redis.ping()
except Exception:
    cache_redis = None

try:
    session_redis = redis.from_url(
        secure_redis_url(REDIS_SESSIONS_URL),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    session_redis.ping()
except Exception:
    session_redis = None

try:
    rate_limit_redis = redis.from_url(
        secure_redis_url(REDIS_RATE_LIMIT_URL),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
    rate_limit_redis.ping()
except Exception:
    rate_limit_redis = None
