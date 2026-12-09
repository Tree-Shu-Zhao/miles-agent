"""miles_harbor.vanillux: TMax's harness against a fake OpenAI-compatible server (replies scripted per test, every
request recorded) and a fake environment that runs each command with a real bash in a scratch root."""

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")  # the Harbor package is in gym_root/miles_harbor's venv, not in every checkout

import miles_harbor.vanillux as vanillux  # noqa: E402
from harbor.agents.factory import AgentFactory  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.trial.config import AgentConfig  # noqa: E402
from miles_harbor.harness_api import Outcome  # noqa: E402
from miles_harbor.vanillux import (  # noqa: E402
    SUBMIT_MARKER,
    VanilluxAgent,
    bash_command,
    first_call,
    observation,
    truncate_observation,
)


def call(command, call_id="c1", name="bash", arguments=None):
    """A tool call of ``command``; ``arguments`` (a raw string) instead of the JSON ``{"command": command}``."""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({"command": command}) if arguments is None else arguments},
    }


def reply(*calls, content="THOUGHT: x", reasoning="thinking", prompt_tokens=100, completion_tokens=10):
    message = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if calls:
        message["tool_calls"] = list(calls)
    return {
        "id": "r",
        "object": "chat.completion",
        "created": 0,
        "model": "model",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": message}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class Server:
    """Answers each POST with the next scripted reply (an int: that HTTP status), recording the request bodies."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                answer = server.replies.pop(0) if server.replies else 400  # unscripted: the run ends at once
                status, body = (
                    (answer, {"error": {"message": "too long"}}) if isinstance(answer, int) else (200, answer)
                )
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"


# the sandbox's paths the harness and the tests use, each where a path begins
SANDBOX_PATHS = re.compile(r"(?<![\w./-])/(?:tmp/|workspace\b|output\b|logs/|root\b|app\b)")

# GNU timeout where the host has none (macOS): the command in a process group of its own, killed whole at the limit,
# stopped first: a shell the kill reached after its child would report the child's death ("Killed: 9") in the output
TIMEOUT_SHIM = f"""#!{sys.executable}
import os, signal, subprocess, sys
args = sys.argv[1:]
while args[0].startswith("--"):
    args.pop(0)
limit = float(args.pop(0))
child = subprocess.Popen(args, start_new_session=True)
try:
    sys.exit(child.wait(timeout=limit))
except subprocess.TimeoutExpired:
    os.killpg(child.pid, signal.SIGSTOP)
    os.killpg(child.pid, signal.SIGKILL)
    child.wait()
    sys.exit(124)
"""


class Environment:
    """Runs commands with bash, the sandbox's / at ``root`` (its absolute paths in a command rewritten under it); its
    output one stream (stderr in stdout), as Harbor's docker environment gives it, or ``apart``, as OpenSandbox's."""

    def __init__(self, root, apart=False):
        self.root, self.apart, self.commands = root, apart, []
        self.env = dict(os.environ)
        if shutil.which("timeout") is None:
            shim = root.parent / "bin" / "timeout"
            shim.parent.mkdir(exist_ok=True)
            shim.write_text(TIMEOUT_SHIM)
            shim.chmod(0o755)
            self.env["PATH"] = f"{shim.parent}{os.pathsep}{self.env['PATH']}"

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append((command, timeout_sec))
        command = SANDBOX_PATHS.sub(lambda m: f"{self.root}{m.group(0)}", command)
        script = command if self.apart else "exec 2>&1\n" + command
        done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=self.root, env=self.env)
        return SimpleNamespace(stdout=done.stdout or None, stderr=done.stderr or None, return_code=done.returncode)


@pytest.fixture
def root(tmp_path):
    for d in ("tmp", "logs"):
        (tmp_path / "sb" / d).mkdir(parents=True)
    return tmp_path / "sb"


async def run_agent(tmp_path, root, replies, apart=False, **kwargs):
    server = Server(replies)
    agent = VanilluxAgent(
        logs_dir=tmp_path / "agent",
        model_name="model",
        extra_env={"OPENAI_BASE_URL": server.url, "OPENAI_API_KEY": "EMPTY"},
        **kwargs,
    )
    environment = Environment(root, apart=apart)
    await agent.setup(environment)
    context = AgentContext()
    await agent.run("  Do the task.  ", environment, context)
    server.httpd.shutdown()
    return server, environment, context, VanilluxAgent.outcome(tmp_path / "agent")


async def test_a_run_keeps_the_shell_and_replays_each_reply_as_the_server_sent_it(tmp_path, root):
    replies = [
        reply(call("cd /workspace && export X=42 && echo hi")),
        reply(call("pwd; echo $X; ls /nonexistent; (exit 3)", "c2")),
        reply(call(f"echo {SUBMIT_MARKER}", "c3")),
    ]
    server, _, context, outcome = await run_agent(tmp_path, root, replies)
    assert outcome.submitted and outcome.exit_status == "submitted" and outcome.steps == 3
    first, second, third = server.requests
    assert first["messages"][0]["content"] == vanillux.SYSTEM_TEMPLATE
    assert first["messages"][1]["content"].startswith("Please solve this task:\n\nDo the task.\n\nYou can execute")
    assert first["tools"] == [vanillux.BASH_TOOL] and first["max_tokens"] == 16384
    assert "temperature" not in first and "top_p" not in first  # the server's sampling
    # the reply as sent, reasoning included, then the step's observation
    assert second["messages"][2] == {
        "role": "assistant",
        "content": "THOUGHT: x",
        "reasoning_content": "thinking",
        "tool_calls": [call("cd /workspace && export X=42 && echo hi")],
    }
    assert second["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "hi\n\n\n(exit_code=0)"}
    # the cwd and the export persisted; the command's exit code
    obs = third["messages"][5]["content"]
    assert obs.startswith(f"{root}/workspace\n42\n") and "No such file" in obs and obs.endswith("(exit_code=3)")
    # the conversation's tokens so far (the server's 110) and the estimate of the observation: under 16384 left
    assert second["max_tokens"] == 16384 and context.n_output_tokens == 30 and context.n_input_tokens == 300
    trajectory = json.loads((tmp_path / "agent" / "trajectory.json").read_text())
    assert len(trajectory) == 7 and trajectory[-1]["tool_calls"][0]["id"] == "c3"


FORMAT_ERROR = {"role": "user", "content": vanillux.format_error_message(vanillux.NO_TOOL_CALL_ERROR)}


@pytest.mark.parametrize(
    "bad",
    [
        reply(),  # no call
        reply(call("echo a", name="python"), call("echo a", "c2")),  # another tool's first: the bash call after it too
        reply(call("", arguments="{oops"), call("echo a", "c2")),  # arguments no JSON
        reply(call("", arguments='["echo a"]')),  # arguments no JSON object
        reply(call("", arguments="")),  # no arguments
        reply(call("", arguments='{"command": ["echo", "a"]}')),  # a command no string
    ],
)
async def test_a_reply_whose_first_call_is_no_bash_call_is_a_format_error_step_and_the_episode_goes_on(
    tmp_path, root, bad
):
    # TMax v1.1's rollout and Vanillux2Agent: the format-error message as a user message, a step, nothing run
    replies = [bad, reply(call(f"echo {SUBMIT_MARKER}", "c3"))]
    server, environment, _, outcome = await run_agent(tmp_path, root, replies)
    assert (outcome.exit_status, outcome.submitted, outcome.steps) == ("submitted", True, 2)
    assert server.requests[1]["messages"][-2:] == [bad["choices"][0]["message"], FORMAT_ERROR]
    assert len(environment.commands) == 2  # the setup, the submit
    status = json.loads((tmp_path / "agent" / vanillux.STATUS_FILE).read_text())
    assert (status["format_errors"], status["model_calls"]) == (1, 2)


async def test_format_errors_in_a_row_end_only_at_the_step_limit(tmp_path, root):
    server, environment, _, outcome = await run_agent(tmp_path, root, [reply(), reply(), reply()], max_steps=3)
    assert (outcome.exit_status, outcome.steps) == ("step_limit", 3) and len(server.requests) == 3
    assert len(environment.commands) == 1


async def test_only_a_replys_first_call_runs_its_other_calls_unanswered(tmp_path, root):
    # TMax v1.1's rollout: a reply is one step, its first call's; the reply stays as the server sent it
    replies = [reply(call("echo a"), call("echo b", "c2"), call(f"echo {SUBMIT_MARKER}", "c3")), reply(call("echo c"))]
    server, environment, _, outcome = await run_agent(tmp_path, root, replies, max_steps=2)
    assert (outcome.exit_status, outcome.steps) == ("step_limit", 2) and len(server.requests) == 2
    assert server.requests[1]["messages"][-2:] == [
        replies[0]["choices"][0]["message"],
        {"role": "tool", "tool_call_id": "c1", "content": "a\n\n\n(exit_code=0)"},
    ]
    assert len(environment.commands) == 3  # the setup, echo a, echo c: the submit in the third call never ran


@pytest.mark.parametrize("arguments", ['{"command": ""}', "{}"])
async def test_a_bash_call_without_a_command_runs_an_empty_one(tmp_path, root, arguments):
    replies = [reply(call("", arguments=arguments)), reply(call(f"echo {SUBMIT_MARKER}", "c2"))]
    server, _, _, outcome = await run_agent(tmp_path, root, replies)
    assert (outcome.exit_status, outcome.steps) == ("submitted", 2)
    assert server.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "(no output)\n\n(exit_code=0)",
    }


async def test_the_context_budget_shrinks_each_reply_and_ends_the_run(tmp_path, root):
    # the response budget: 1000 + 65536 - (1000 + 60000) - (len("hi\n\n\n(exit_code=0)") / 2.5 + 1 + 32) = 5496
    replies = [
        reply(call("echo hi"), prompt_tokens=1000, completion_tokens=60000),
        reply(call("echo hi"), prompt_tokens=66000, completion_tokens=400),
    ]
    server, _, _, outcome = await run_agent(tmp_path, root, replies)
    assert server.requests[1]["max_tokens"] == 5496 and len(server.requests) == 2
    assert (outcome.exit_status, outcome.steps) == ("context", 2)
    # the context's, for a first prompt past 2,048 tokens: 67584 - (3000 + 60000) - 40 = 4544
    replies = [reply(call("echo hi"), prompt_tokens=3000, completion_tokens=60000)]
    server, _, _, outcome = await run_agent(tmp_path, root, replies)
    assert server.requests[1]["max_tokens"] == 4544
    # a request the server refuses as too long ends it too
    _, _, _, outcome = await run_agent(tmp_path, root, [400])
    assert (outcome.exit_status, outcome.steps) == ("context", 0)


def trajectory(tmp_path):
    return json.loads((tmp_path / "agent" / vanillux.TRAJECTORY_FILE).read_text())


async def test_a_command_past_its_timeout_ends_the_episode_unsubmitted(tmp_path, root):
    # TMax v1.1: the episode ends at once, reward 0 (a submit in the same output too: the timeout first)
    replies = [reply(call("echo a")), reply(call(f"echo {SUBMIT_MARKER}; sleep 5", "c2")), reply(call("echo c"))]
    server, environment, _, outcome = await run_agent(tmp_path, root, replies, command_timeout=1)
    assert (outcome.exit_status, outcome.submitted, outcome.steps) == ("command_timeout", False, 2)
    assert len(server.requests) == 2
    # the timed-out step's observation, which the model never sees, in the trajectory alone
    assert trajectory(tmp_path)[-1] == {
        "role": "tool",
        "tool_call_id": "c2",
        "content": f"{SUBMIT_MARKER}\n\nCommand timed out after 1s.\n\n\n(exit_code=124)",
    }
    command, timeout_sec = environment.commands[2]
    mark = re.search(rf"{re.escape(vanillux.EXIT_MARK_PREFIX)}[0-9a-f]{{32}}", command).group(0)
    assert (command, timeout_sec) == (bash_command(f"echo {SUBMIT_MARKER}; sleep 5", 1, mark), 31)
    assert environment.commands[3] == (vanillux.exit_mark_probe(mark), 60)


@pytest.mark.parametrize("command", ["exit 124", "(exit 124)", "timeout 1 sleep 5"])
async def test_an_exit_124_of_the_commands_own_is_no_timeout(tmp_path, root, command):
    # TMax v1.1's mark: the command's own 124 (a `timeout` it ran, as the prompt asks) is its exit code alone
    replies = [reply(call(f"echo a; {command}")), reply(call(f"echo {SUBMIT_MARKER}", "c2"))]
    server, _, _, outcome = await run_agent(tmp_path, root, replies, command_timeout=10)
    assert (outcome.exit_status, outcome.steps) == ("submitted", 2)
    assert server.requests[1]["messages"][-1]["content"] == "a\n\n\n(exit_code=124)"
    assert not list((root / "tmp").glob(".swerl_vanillux_exit.*"))  # the probe took the mark away


async def test_harbors_exec_timing_out_is_a_command_timeout(tmp_path, root):
    class Stuck(Environment):
        async def exec(self, command, **kwargs):
            if "echo a" in command:
                raise RuntimeError("Command timed out after 11 seconds")
            return await super().exec(command, **kwargs)

    server = Server([reply(call("echo a"))])
    agent = VanilluxAgent(
        logs_dir=tmp_path / "agent",
        model_name="model",
        extra_env={"OPENAI_BASE_URL": server.url, "OPENAI_API_KEY": "EMPTY"},
    )
    environment = Stuck(root)
    await agent.setup(environment)
    await agent.run("Do the task.", environment, AgentContext())
    server.httpd.shutdown()
    assert VanilluxAgent.outcome(tmp_path / "agent") == Outcome("command_timeout", False, 1)


async def test_stderr_follows_stdout_as_tmax_puts_them_when_the_backend_gives_them_apart(tmp_path, root):
    # OpenSandbox's exec gives the streams apart, as TMax's docker exec did: stdout, a newline, then stderr, the
    # timeout's notice leading it
    replies = [
        reply(call("echo out; echo err >&2; exit 2")),
        reply(call("echo err >&2", "c2")),
        reply(call("echo started; echo warn >&2; sleep 5", "c3")),
    ]
    _, _, _, outcome = await run_agent(tmp_path, root, replies, apart=True, command_timeout=1)
    assert outcome.exit_status == "command_timeout"
    assert [m["content"] for m in trajectory(tmp_path) if m["role"] == "tool"] == [
        "out\n\nerr\n\n\n(exit_code=2)",
        "err\n\n\n(exit_code=0)",
        "started\n\nCommand timed out after 1s.\nwarn\n\n\n(exit_code=124)",
    ]


async def test_a_command_with_a_nul_byte_is_a_failed_step_as_tmaxs_rollout_answers_it(tmp_path, root):
    # no process takes a NUL in an argument (the exec raised ValueError, a trial lost); TMax's
    # rollout answers a step that raised with the error and goes on
    replies = [reply(call("printf 'a\x00b' > /tmp/x")), reply(call(f"echo {SUBMIT_MARKER}", "c2"))]
    server, environment, _, outcome = await run_agent(tmp_path, root, replies)
    assert (outcome.exit_status, outcome.steps) == ("submitted", 2)
    assert server.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "Step 'bash' failed: embedded null byte. Args: {'command': \"printf 'a\\x00b' > /tmp/x\"}",
    }
    assert len(environment.commands) == 2 and not any("\x00" in c for c, _ in environment.commands)  # setup, submit


def test_observations_cut_long_outputs_as_mini_swe_agent_does():
    out = "a" * 6000 + "b" * 6000
    cut = truncate_observation(out)
    assert cut.startswith(vanillux.OBS_TOO_LONG_HINT) and "---- 2000 chars elided ----" in cut
    assert cut.endswith("b" * 5000) and observation("", 0) == "(no output)\n\n(exit_code=0)"


def test_a_replys_step_is_its_first_call_when_that_is_a_bash_call():
    assert first_call({"tool_calls": [call("ls"), call("x", "c2", name="python")]}) == ("c1", {"command": "ls"})
    assert first_call({"tool_calls": [call("", arguments="{}")]}) == ("c1", {})
    assert first_call({"tool_calls": [{"id": "c", "function": {"name": "bash", "arguments": {"command": "ls"}}}]}) == (
        "c",
        {"command": "ls"},
    )
    for bad in (
        {"content": "x"},
        {"tool_calls": []},
        {"tool_calls": [call("x", name="python"), call("ls", "c2")]},
        {"tool_calls": [call("", arguments="{oops"), call("ls", "c2")]},
        {"tool_calls": [call("", arguments="")]},
        {"tool_calls": [call("", arguments="3")]},
        {"tool_calls": [call("", arguments='{"command": 3}')]},
        {"tool_calls": [{"id": "c", "function": {"name": "bash"}}]},
    ):
        assert first_call(bad) is None, bad


def test_harbor_loads_it_by_import_path_with_the_endpoint_env(tmp_path):
    config = AgentConfig(
        import_path="miles_harbor.vanillux:VanilluxAgent",
        kwargs=VanilluxAgent.rollout_kwargs({"command_timeout": 60}, step_limit=64, max_tokens=8192),
        **VanilluxAgent.ENDPOINT.agent_config("http://h:1/v1/", "EMPTY", "model"),
    )
    agent = AgentFactory.create_agent_from_config(config, logs_dir=tmp_path)
    assert type(agent) is VanilluxAgent and agent.model_name == "model"
    assert (agent.max_steps, agent.max_tokens, agent.command_timeout) == (64, 8192, 60)
    # the endpoint is this process's, not exported into the sandbox's commands (Harbor's exec env is extra_env)
    assert agent.extra_env == {} and agent._get_env("OPENAI_BASE_URL") == "http://h:1/v1"
    assert not VanilluxAgent.ENDPOINT.in_sandbox


@pytest.mark.parametrize("failure", ["status", "refused"])
async def test_a_failing_model_server_ends_the_run_with_ModelCallError(tmp_path, root, monkeypatch, failure):
    # no outcome to train on: after MODEL_CALL_ATTEMPTS failed calls the run raises (the trial server then answers
    # 500, not a reward), its status saying so; "refused": a closed port, as a model server that is gone
    sleeps = []

    async def no_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(vanillux, "asyncio", SimpleNamespace(sleep=no_sleep, CancelledError=asyncio.CancelledError))
    server = Server([503] * vanillux.MODEL_CALL_ATTEMPTS)
    url = server.url
    if failure == "refused":
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{s.getsockname()[1]}/v1"
    agent = VanilluxAgent(
        logs_dir=tmp_path / "agent", model_name="model", extra_env={"OPENAI_BASE_URL": url, "OPENAI_API_KEY": "EMPTY"}
    )
    environment = Environment(root)
    await agent.setup(environment)
    with pytest.raises(vanillux.ModelCallError) as raised:
        await agent.run("Do the task.", environment, AgentContext())
    server.httpd.shutdown()
    expected = {"status": "InternalServerError: Error code: 503", "refused": "APIConnectionError: Connection error."}
    assert str(raised.value).startswith(expected[failure])
    assert sleeps == [2.0, 4.0, 8.0]
    assert len(server.requests) == (vanillux.MODEL_CALL_ATTEMPTS if failure == "status" else 0)
    status = json.loads((tmp_path / "agent" / vanillux.STATUS_FILE).read_text())
    assert (status["exit_status"], status["steps"], status["model_calls"]) == ("model_error", 0, 0)
    assert VanilluxAgent.outcome(tmp_path / "agent") == Outcome("model_error", False, 0)
