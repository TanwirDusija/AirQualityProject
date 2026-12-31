import os

import requests


API_BASE_URL = os.environ.get("AIR_QUALITY_API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT_SECONDS = 120


class APIError(RuntimeError):
    pass


def api_request(method, path, *, params=None, json=None):
    url = f"{API_BASE_URL.rstrip('/')}{path}"
    try:
        response = requests.request(
            method,
            url,
            params=params,
            json=json,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise APIError(
            f"Cannot reach the API at {API_BASE_URL}. Start the FastAPI server and try again."
        ) from exc

    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise APIError(f"API error ({response.status_code}): {detail}")
    try:
        return response.json()
    except ValueError as exc:
        raise APIError("The API returned an invalid JSON response.") from exc


def api_get(path, *, params=None):
    return api_request("GET", path, params=params)


def api_post(path, *, json):
    return api_request("POST", path, json=json)
