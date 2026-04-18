"""
FIA Network Utilities - Connectivity checking with caching.
"""

import time
import requests
from utils.logger import get_logger

import config

log = get_logger("network")

_last_check_time: float = 0.0
_last_check_result: bool = False


def is_online() -> bool:
    """
    Check internet connectivity. Result is cached for CONNECTIVITY_CACHE_SECONDS
    to avoid network latency on every turn.
    """
    global _last_check_time, _last_check_result

    now = time.time()
    if now - _last_check_time < config.CONNECTIVITY_CACHE_SECONDS:
        return _last_check_result

    try:
        resp = requests.head(
            config.CONNECTIVITY_CHECK_URL,
            timeout=5,
            allow_redirects=True,
        )
        _last_check_result = resp.status_code < 400
    except (requests.ConnectionError, requests.Timeout):
        _last_check_result = False
    except Exception as e:
        log.warning(f"Connectivity check error: {e}")
        _last_check_result = False

    _last_check_time = now
    log.debug(f"Connectivity: {'online' if _last_check_result else 'offline'}")
    return _last_check_result


def clear_cache():
    """Force next check to hit the network."""
    global _last_check_time
    _last_check_time = 0.0
