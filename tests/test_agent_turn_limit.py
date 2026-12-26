import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from huggingface_hub.inference._mcp import agent


def test_repeated_tool_calls_stop_at_limit():
    async def turn(messages, **kwargs):
        assert len(messages) <= 3, "unexpected fourth request"
        messages.append({"role": "tool", "name": "lookup"})
        yield messages[-1]

    async def run():
        client = SimpleNamespace(messages=[], process_single_turn_with_tools=turn)
        return [item async for item in agent.Agent.run(client, "search")]

    with patch.object(agent, "MAX_NUM_TURNS", 3):
        assert len(asyncio.run(run())) == 3
