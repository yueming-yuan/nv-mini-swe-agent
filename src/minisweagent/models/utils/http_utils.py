import asyncio
import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_http_client: Optional[httpx.AsyncClient] = None


def init_http_client(max_connections: int = 100, timeout: Optional[float] = None):
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=max_connections),
            timeout=httpx.Timeout(timeout),
        )


async def _post_with_retry(client: httpx.AsyncClient, url: str, payload: dict, max_retries: int = 60) -> dict:
    retry_count = 0
    while retry_count < max_retries:
        try:
            response = await client.post(url, json=payload or {})
            response.raise_for_status()
            try:
                return response.json()
            except Exception:
                return response.text
        except Exception as e:
            retry_count += 1

            if isinstance(e, httpx.HTTPStatusError):
                response_text = e.response.text
            else:
                response_text = None

            logger.info(
                f"POST error: {e}, retrying... (attempt {retry_count}/{max_retries}, url={url}, response={response_text})"
            )

            if retry_count >= max_retries:
                logger.error(f"Max retries ({max_retries}) reached, failing... (url={url})")
                raise e

            await asyncio.sleep(1)

    raise RuntimeError("Unexpected exit from retry loop")


async def post(url: str, payload: dict, max_retries: int = 60) -> dict:
    global _http_client
    if _http_client is None:
        init_http_client()

    return await _post_with_retry(_http_client, url, payload, max_retries)

