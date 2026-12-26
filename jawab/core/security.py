"""Passwords (Argon2id) and random tokens. Only the SHA-256 of a token is stored."""

import hashlib
import secrets
from functools import lru_cache

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from jawab.core.config import Settings


@lru_cache(maxsize=4)
def _hasher(memory_kib: int, time_cost: int) -> PasswordHasher:
    return PasswordHasher(time_cost=time_cost, memory_cost=memory_kib, parallelism=1)


def hash_password(password: str, settings: Settings) -> str:
    return _hasher(settings.argon2_memory_kib, settings.argon2_time_cost).hash(password)


def verify_password(password_hash: str, password: str, settings: Settings) -> bool:
    try:
        return _hasher(settings.argon2_memory_kib, settings.argon2_time_cost).verify(password_hash, password)
    except (VerificationError, InvalidHashError):
        return False


def new_token(prefix: str = "") -> str:
    """256 random bits, safe in an address."""
    return prefix + secrets.token_urlsafe(32)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()
