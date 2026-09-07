"""Integration tests for the FastMCP 3 resource interface."""

import base64
import importlib.util
import io
import json
import os

import pytest
import pytest_asyncio
from PIL import Image as PILImage

_FASTMCP_AVAILABLE = importlib.util.find_spec("fastmcp") is not None

pytestmark = pytest.mark.skipif(
    not _FASTMCP_AVAILABLE, reason="fastmcp is not installed"
)

if _FASTMCP_AVAILABLE:
    from fastmcp import Client
    from mcp.types import BlobResourceContents, TextResourceContents

    from fle.env.protocols._mcp import mcp
    from fle.env.protocols._mcp import (
        resources as resources_module,
    )  # registers resources
    from fle.env.protocols._mcp import tools as tools_module  # noqa: F401
    from fle.env.protocols._mcp.init import state


@pytest_asyncio.fixture(scope="class", loop_scope="class")
async def mcp_client():
    """Run a real in-process FastMCP transport for the test class."""
    async with Client(mcp) as client:
        yield client


async def read_one(client, uri):
    contents = await client.read_resource(uri)
    assert len(contents) == 1
    return contents[0]


async def read_text(client, uri):
    content = await read_one(client, uri)
    assert isinstance(content, TextResourceContents)
    return content.text


async def reconnect(client):
    result = await client.call_tool("reconnect")
    assert not result.is_error


@pytest.mark.asyncio(loop_scope="class")
class TestMCPResources:
    async def test_render_with_position_default(self, mcp_client):
        await reconnect(mcp_client)
        result = await read_one(mcp_client, "fle://render/0/0/32")
        assert isinstance(result, BlobResourceContents)
        assert result.mimeType == "image/png"

        if os.getenv("DISPLAY_TEST_IMAGES", "false").lower() == "true":
            image = PILImage.open(io.BytesIO(base64.b64decode(result.blob)))
            image.show()

    async def test_render_with_position_custom(self, mcp_client):
        await reconnect(mcp_client)
        result = await read_one(mcp_client, "fle://render/10.0/10.0/16")
        assert isinstance(result, BlobResourceContents)

    async def test_entities_resource_default(self, mcp_client):
        await reconnect(mcp_client)
        result = json.loads(
            await read_text(mcp_client, "fle://entities/default/default/default")
        )
        assert isinstance(result, list)
        assert all(isinstance(entity, dict) for entity in result)

    async def test_entities_resource_custom(self, mcp_client):
        await reconnect(mcp_client)
        result = json.loads(await read_text(mcp_client, "fle://entities/50/50/100"))
        assert isinstance(result, list)

    async def test_inventory_resource(self, mcp_client):
        await reconnect(mcp_client)
        result = json.loads(await read_text(mcp_client, "fle://inventory"))
        assert isinstance(result, dict)

    async def test_position_resource(self, mcp_client):
        await reconnect(mcp_client)
        result = json.loads(await read_text(mcp_client, "fle://position"))
        assert set(result) == {"x", "y"}
        assert all(isinstance(value, (int, float)) for value in result.values())

    async def test_entity_names_resource(self, mcp_client):
        names = json.loads(await read_text(mcp_client, "fle://prototypes"))
        assert names
        assert all(isinstance(name, str) for name in names)

    async def test_recipe_resource(self, mcp_client):
        names = json.loads(await read_text(mcp_client, "fle://prototypes"))
        recipe = json.loads(await read_text(mcp_client, f"fle://recipe/{names[0]}"))
        assert recipe["name"] == names[0]
        assert set(recipe) == {"name", "ingredients", "results", "energy_required"}

        missing = await read_text(mcp_client, "fle://recipe/non_existent_recipe_xyz")
        assert "not found" in missing

    async def test_schema_resource(self, mcp_client):
        result = await read_text(mcp_client, "fle://api/schema")
        assert len(result) > 100
        assert any(
            word in result.lower() for word in ("type", "entity", "class", "def")
        )

    async def test_manual_resource(self, mcp_client):
        result = await read_text(mcp_client, "fle://api/manual/move_to")
        assert len(result) > 50

        invalid = await read_text(
            mcp_client, "fle://api/manual/non_existent_method_xyz"
        )
        assert "Error" in invalid or "not a valid" in invalid

    async def test_status_resource(self, mcp_client):
        result = await read_text(mcp_client, "fle://status")
        assert "Connected to Factorio server" in result

    async def test_resource_error_handling_no_connection(self, mcp_client, monkeypatch):
        active_server = state.active_server

        async def no_servers(_ctx=None):
            return "No Factorio servers found"

        monkeypatch.setattr(resources_module, "initialize_session", no_servers)
        state.active_server = None
        try:
            for uri in (
                "fle://inventory",
                "fle://position",
                "fle://entities/0/0/100",
            ):
                with pytest.raises(
                    Exception, match="No active Factorio server connection"
                ):
                    await mcp_client.read_resource(uri)
        finally:
            state.active_server = active_server

    async def test_entities_parameter_conversion(self, mcp_client):
        await reconnect(mcp_client)
        for uri in (
            "fle://entities/0/0/500",
            "fle://entities/10.5/-20.5/100.0",
            "fle://entities/default/default/default",
        ):
            assert isinstance(json.loads(await read_text(mcp_client, uri)), list)

    async def test_render_parameter_conversion(self, mcp_client):
        await reconnect(mcp_client)
        for uri in (
            "fle://render/0/0/16",
            "fle://render/10.5/-20.5/16",
            "fle://render/-100/100/16",
        ):
            assert isinstance(await read_one(mcp_client, uri), BlobResourceContents)

    async def test_recipe_names_consistency(self, mcp_client):
        names = json.loads(await read_text(mcp_client, "fle://prototypes"))
        for name in names[:5]:
            recipe = json.loads(await read_text(mcp_client, f"fle://recipe/{name}"))
            assert recipe["name"] == name

    async def test_resources_without_params(self, mcp_client):
        registered = {
            str(resource.uri) for resource in await mcp_client.list_resources()
        }
        expected = {
            "fle://inventory",
            "fle://position",
            "fle://prototypes",
            "fle://api/schema",
            "fle://status",
        }
        assert expected <= registered
        for uri in expected:
            assert await read_one(mcp_client, uri) is not None

    async def test_resources_with_path_params(self, mcp_client):
        templates = {
            str(resource.uriTemplate)
            for resource in await mcp_client.list_resource_templates()
        }
        assert {
            "fle://entities/{center_x}/{center_y}/{radius}",
            "fle://render/{center_x}/{center_y}/{radius}",
            "fle://recipe/{prototype}",
            "fle://api/manual/{method}",
        } <= templates

        assert await read_one(mcp_client, "fle://entities/0/0/100") is not None
        assert await read_one(mcp_client, "fle://render/0/0/16") is not None
        assert await read_one(mcp_client, "fle://recipe/accumulator") is not None
        assert await read_one(mcp_client, "fle://api/manual/move_to") is not None
