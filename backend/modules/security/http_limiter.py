"""Shared HTTP limiter; routers do not import the application entrypoint."""

from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
