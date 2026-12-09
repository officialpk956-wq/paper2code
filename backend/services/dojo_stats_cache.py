"""Best-effort bounded cache for public aggregate counters only."""

import json
import math

from redis.exceptions import RedisError

KEY = "dojo:global_stats:v2"
TTL = 60
COUNTS = ("total_users", "total_submissions", "total_problems")


def _valid(value):
    if not isinstance(value, dict) or set(value) != {*COUNTS, "avg_acceptance_rate"}:
        return False
    rate = value["avg_acceptance_rate"]
    return (
        all(type(value[k]) is int and value[k] >= 0 for k in COUNTS)
        and type(rate) in (int, float)
        and 0 <= rate <= 1
        and math.isfinite(rate)
    )


def public_stats(cache, loader):
    if cache is not None:
        try:
            raw = cache.get(KEY)
            if raw and len(raw) <= 2048:
                value = json.loads(raw)
                if _valid(value):
                    return value
        except (RedisError, ValueError, TypeError, RecursionError):
            pass
    value = loader()
    if cache is not None:
        try:
            cache.setex(KEY, TTL, json.dumps(value))
        except RedisError:
            pass
    return value
