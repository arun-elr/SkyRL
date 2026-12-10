import errno
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest

from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    InferenceServerTimeoutError,
    RemoteInferenceClient,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["connector", "connect_timeout", "server_disconnected"])
async def test_load_lora_adapter_retries_only_after_definite_connection_failure(failure_kind):
    client = RemoteInferenceClient.__new__(RemoteInferenceClient)
    server_url = "http://inference:8000"
    client.server_urls = [server_url]
    requests = []

    class FakeResponse:
        status = 200

        async def text(self):
            return "Success"

    @asynccontextmanager
    async def request(method, url, *, timeout, json):
        requests.append(json["lora_name"])
        if json["lora_name"] == "tenant-a":
            if failure_kind == "connector":
                connection = SimpleNamespace(host="inference", port=8000, ssl=False)
                raise aiohttp.ClientConnectorError(connection, OSError(errno.EHOSTUNREACH, "No route to host"))
            if failure_kind == "connect_timeout":
                raise aiohttp.ConnectionTimeoutError("Connect timed out")
            raise aiohttp.ServerDisconnectedError()
        yield FakeResponse()

    client._get_session = AsyncMock(return_value=SimpleNamespace(request=request))

    with pytest.raises((aiohttp.ClientConnectionError, InferenceServerTimeoutError)):
        await client.load_lora_adapter("tenant-a", "/tmp/lora/tenant-a")

    if failure_kind == "server_disconnected":
        with pytest.raises(InferenceServerTimeoutError, match="still in flight or unconfirmed"):
            await client.load_lora_adapter("tenant-b", "/tmp/lora/tenant-b")
        assert requests == ["tenant-a"]
    else:
        result = await client.load_lora_adapter("tenant-b", "/tmp/lora/tenant-b")
        assert result[server_url] == {"status": 200, "body": "Success"}
        assert requests == ["tenant-a", "tenant-b"]
