"""Miles <-> agent server adapter (agent function). Environment-agnostic.

Wired as ``--custom-agent-function-path miles_agent.agent_bridge.run`` (with miles' agentic_tool_call generate).
``run`` POSTs each sample's task to an agent server's ``/run`` (a NeMo Gym agent, or miles_harbor's trial server),
passing the session's OpenAI-compatible URL as ``policy_base_url``, so miles' session server records every model
call. The returned dict is merged into ``sample.metadata`` for miles_agent.reward_routing.

No miles imports (torch): this module must load on CPU-only machines.

Env vars:
  AGENT_SERVER_URL    agent server base URL (default http://127.0.0.1:8200); comma-separated for several: each
                      episode goes to the one with the fewest in flight, an abort to all.
  AGENT_RUN_TIMEOUT   wall-clock cap in seconds for one /run call (default 600).
  MILES_OPD_DUMP_DIR  set for the OPD pilot dump: the agent's ``messages`` are forwarded as metadata[TRANSCRIPT_KEY].
  TV_DIR              set for trajectory-viewer's writer (miles_agent.tv_writer): the same.
"""

import asyncio
import logging
import os
import random
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_POST_ATTEMPTS = 3
_POST_BACKOFF_S = (1.0, 5.0)
TRANSCRIPT_KEY = "transcript"

# Episodes in flight per agent server. miles calls run() from one event loop (the rollout
# process), so a plain dict counts them.
_in_flight: dict[str, int] = {}


def agent_urls() -> list[str]:
    """AGENT_SERVER_URL's agent servers, in order."""
    raw = os.getenv("AGENT_SERVER_URL", "http://127.0.0.1:8200")
    return [url.strip().rstrip("/") for url in raw.split(",") if url.strip()]


async def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST JSON and return the JSON response, retrying transport errors.

    No HTTP timeout here: the caller bounds the whole episode with
    asyncio.wait_for (a /run legitimately takes minutes).
    """
    async with httpx.AsyncClient(timeout=None) as client:
        for attempt in range(_POST_ATTEMPTS):
            try:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                return response.json()
            except httpx.TransportError:
                if attempt == _POST_ATTEMPTS - 1:
                    raise
                await asyncio.sleep(random.uniform(*_POST_BACKOFF_S))
    raise AssertionError("unreachable")


def _resolve_session_url(base_url: str) -> str:
    """The session's OpenAI-compatible policy URL."""
    return f"{base_url}/v1"


def build_run_body(
    base_url: str,
    prompt: Any,
    request_kwargs: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Rebuild tool_call_agent's ToolCallAgentRunRequest from miles' sample fields.

    Sampling kwargs cross the dialect boundary here: miles speaks chat
    completions (max_tokens), the /run body speaks the Responses API
    (max_output_tokens); tool_call_agent translates back on the engine side.
    """
    params: dict[str, Any] = {
        "input": prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}],
        "tools": metadata.get("tools") or [],
    }
    for key in ("temperature", "top_p"):
        if request_kwargs.get(key) is not None:
            params[key] = request_kwargs[key]
    if request_kwargs.get("max_tokens") is not None:
        params["max_output_tokens"] = request_kwargs["max_tokens"]
    # Flatten every metadata field except tools (consumed above) into the body:
    # the run-request schema is extra="allow", so any environment's grading
    # extras (expected_answer, test_cases, ...) flow through without this
    # adapter naming them. Reserved keys come last so metadata cannot override them.
    extras = {k: v for k, v in metadata.items() if k != "tools"}
    body = {
        **extras,
        "responses_create_params": params,
        "policy_base_url": _resolve_session_url(base_url),
    }
    if wants_transcript():
        # a Harbor trial server answers with its agent's chat only when asked (an agent that ignores it: no harm)
        body["return_messages"] = True
    return body


def wants_transcript() -> bool:
    """The OPD dump and trajectory-viewer's writer keep the agent's chat (metadata[TRANSCRIPT_KEY])."""
    return bool(os.getenv("MILES_OPD_DUMP_DIR") or os.getenv("TV_DIR"))


async def abort(args: Any) -> None:
    """Miles' agent abort hook (miles.utils.misc.call_agent_abort_hook): DAPO
    oversampling has the groups it needs, and miles waits for every episode
    still in flight before training. Ask the agent server to stop them now
    (a trial server cancels its running trials, no grading); an agent without
    POST /abort (env_loop_agent) leaves its episodes to drain. Every agent server of
    AGENT_SERVER_URL is asked."""
    for agent_server_url in agent_urls():
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(f"{agent_server_url}/abort", json={})
            if response.status_code == 404:
                continue
            response.raise_for_status()
            logger.info(f"agent {agent_server_url} aborted {response.json().get('aborted')} in-flight episodes")
        except Exception as e:
            logger.warning(f"agent abort at {agent_server_url} failed: {e}")


async def run(
    base_url: str,
    prompt: Any,
    request_kwargs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, Any] | None:
    """Run one episode via the tool_call_agent server.

    Returns the reward dict merged into sample.metadata. On transport
    failure/timeout the recorded session still becomes a sample, the reward
    hook scores it 0.0 (no "reward" key), and env_metrics.run_transport_failed
    marks it so the failure is a wandb env/* metric instead of a silent zero.
    Episodes that never reached the model are ABORTED by the generate layer,
    so a check_no_aborted dynamic-sampling filter drops their group.
    """
    metadata = metadata or {}
    request_kwargs = request_kwargs or {}

    agent_server_url = min(agent_urls(), key=lambda url: _in_flight.get(url, 0))
    timeout_s = float(os.getenv("AGENT_RUN_TIMEOUT", "600"))

    body = build_run_body(base_url, prompt, request_kwargs, metadata)
    _in_flight[agent_server_url] = _in_flight.get(agent_server_url, 0) + 1
    try:
        response = await asyncio.wait_for(post_json(f"{agent_server_url}/run", body), timeout=timeout_s)
    except TimeoutError:
        logger.error(f"tool_call_agent /run at {agent_server_url} timed out after {timeout_s:.0f}s")
        return {"env_metrics": {"run_transport_failed": 1.0}}
    except asyncio.CancelledError:
        logger.warning(f"tool_call_agent /run at {agent_server_url} cancelled")
        return {"env_metrics": {"run_transport_failed": 1.0}}
    except Exception as e:
        logger.error(f"tool_call_agent /run at {agent_server_url} failed: {e}")
        return {"env_metrics": {"run_transport_failed": 1.0}}
    finally:
        _in_flight[agent_server_url] -= 1

    # Every top-level numeric except reward is an agent/env counter (e.g.
    # policy_400_truncated, tool_errors_model_bad_args, tool_errors_env_*):
    # forward generically so new counters reach wandb env/* with no code here.
    env_metrics = {
        key: float(value)
        for key, value in response.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and key != "reward"
    }
    env_metrics["run_transport_failed"] = 0.0
    result: dict[str, Any] = {"reward": response.get("reward", 0.0), "env_metrics": env_metrics}
    # Agents that measure their own overhead (env_loop_agent's env reset/step
    # time) report it under agent_metrics; miles' generate layer reads
    # agent_metrics.total_tool_time into Sample.non_generation_time.
    if isinstance(response.get("agent_metrics"), dict):
        result["agent_metrics"] = {
            key: float(value)
            for key, value in response["agent_metrics"].items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    if wants_transcript() and response.get("messages") is not None:
        result[TRANSCRIPT_KEY] = response["messages"]
    return result
