"""TMax's harness (arXiv 2606.23321): the "vanillux" bash agent its RL ran in (open-instruct's swerl_vanillux_sandbox,
hamishivi/tmax @6d3d606c), as a Harbor agent that runs beside the sandbox and works in it through environment.exec.

    agents: [{import_path: "miles_harbor.vanillux:VanilluxAgent", model_name: ..., kwargs: {...}}]

What the model sees is TMax's training environment's, verbatim:
- its system prompt and first user message (vanillux_prompts.yaml) and one tool, ``bash`` (_BASH_TOOL);
- a persistent shell: each command runs in a fresh bash that restores the last command's exported env and cwd
  (/app to begin with), under ``timeout --signal=TERM --kill-after=10 <command_timeout>``;
- TMax v1.1's rollout (@57a155ac): each reply is one step and only its first tool call runs; a first call that is no
  valid ``bash`` call gets the format-error message (a user message) and the episode goes on; a command past its
  timeout ends the episode unsubmitted (exit ``command_timeout``, reward 0), while a command's own exit 124 is just
  its exit code (EXIT_MARK_PREFIX);
- the observation: stdout then stderr (mini-swe-agent's head/tail cut past 10,000 characters), then
  ``(exit_code=N)``; a command with a NUL byte gets TMax's ``Step 'bash' failed: ...`` and the episode goes on;
- ``echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`` submits and Harbor's verifier runs the tests; TMax's 0 for no submit
  is the trial server's ``reward_requires_submit``;
- budgets (TMax's): ``max_steps`` 64, ``max_tokens`` 16,384 a reply, ``max_response_tokens`` 65,536,
  ``max_context_tokens`` 67,584; new observations' tokens are overestimated (OBS_BYTES_PER_TOKEN), and the episode
  ends once less than MIN_REPLY_TOKENS is left or the server refuses a request as too long.

Where it can differ from TMax's: a backend whose exec merges stderr into stdout (Harbor's docker environment) shows
them interleaved; one that keeps them apart (OpenSandbox) shows TMax's layout.

The model is called from this process through the OpenAI client (OPENAI_BASE_URL, OPENAI_API_KEY; never exported
into the sandbox). Each reply goes back into the conversation as returned, so a session server's token history
continues; sampling left unset is the server's. The run is logged to ``<logs>/vanillux.json`` and
``<logs>/trajectory.json``, which ``outcome`` reads.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import openai
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from miles_harbor.harness_api import Endpoint, Outcome

logger = logging.getLogger(__name__)

VERSION = "tmax-6d3d606c+miles3"
SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# vanillux_prompts.yaml (open_instruct/environments), verbatim; the training system prompt
# (scripts/train/debug/envs/swerl_vanillux_sandbox_system_prompt.txt) is its system_template
SYSTEM_TEMPLATE = """\
You are a helpful assistant that can interact with a computer.

Your response must include a THOUGHT section before your action where you
explain your reasoning. After the THOUGHT, you must call the `bash` tool
with EXACTLY ONE bash command (multiple commands chained with `&&` or `||`
count as a single action).

Failure to follow these rules — calling no tool, calling a tool other than
`bash`, or omitting the THOUGHT — will cause your response to be rejected.
"""
INSTANCE_TEMPLATE = """\
Please solve this task:

{{task}}

You can execute bash commands and edit files (with `sed`, `cat > file << 'EOF'`,
etc.) to implement the necessary changes.

## Recommended Workflow

This workflow should be done step-by-step so that you can iterate on your
changes and any possible problems.

1. Analyze the codebase / environment by finding and reading relevant files.
2. If applicable, create a script to reproduce the issue or expected behaviour.
3. Implement the change(s) by editing the source code or environment state.
4. Verify your fix works by running your script (or relevant test) again.
5. Test edge cases to ensure your fix is robust.
6. Submit your changes and finish your work by issuing the following command:
   `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
   Do not combine it with any other command. After this command, you cannot
   continue working on this task.

## Important Rules

1. Every response must contain exactly one tool call to `bash`.
2. Directory and environment-variable changes ARE persistent across calls
   in this harness — you can `cd` and `export` and subsequent commands will
   see the change. (This differs from upstream mini-swe-agent's subshell
   model; treat the shell as a long-running login shell.)
3. Long-running commands: wrap with `timeout`, e.g. `timeout 30 <command>`.
4. Interactive commands are not possible. Use `yes`/`no` piping or
   non-interactive flags as appropriate.
5. Output may be truncated. Use `head`, `tail`, `grep`, `sed -n 'A,Bp'`,
   etc. to filter large outputs.

## Useful command examples

### Create a new file:
`cat <<'EOF' > newfile.py
import numpy as np
hello = "world"
print(hello)
EOF`

### Edit files with sed:
`sed -i 's/old_string/new_string/g' filename.py`        # all occurrences
`sed -i '1s/old_string/new_string/' filename.py`         # first on line 1
`sed -i '1,10s/old_string/new_string/g' filename.py`     # lines 1-10

### View file content:
`nl -ba filename.py | sed -n '10,20p'`
"""
OBS_MAX_CHARS, OBS_HEAD_CHARS, OBS_TAIL_CHARS = 10000, 5000, 5000
OBS_TOO_LONG_HINT = """\
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a
smaller number of lines selectively. If you're using grep or find and it
produced too much output, you can use a more selective search pattern.
If you really need to see something from the full command's output, you
can redirect output to a file and then search in that file.
"""
FORMAT_ERROR_TEMPLATE = """\
Format error: {{error}}

Please always provide EXACTLY ONE call to the `bash` tool. If you want to
end the task, please issue the command `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
via the `bash` tool, with no other content in the command.
"""
NO_TOOL_CALL_ERROR = "Your last response did not include a valid `bash` tool call."

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Execute a bash command in a persistent shell. "
            "Working directory and environment variables are preserved between calls."
        ),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to execute."}},
            "required": ["command"],
        },
    },
}

# swerl_vanillux_sandbox's persistent shell
WRAPPER_PATH = "/tmp/.swerl_vanillux_bash_wrapper.sh"
CWD_PATH = "/tmp/.swerl_vanillux_cwd"
ENV_PATH = "/tmp/.swerl_vanillux_env"
WRAPPER = f"""#!/bin/bash
set -a
source {shlex.quote(ENV_PATH)} 2>/dev/null || true
set +a
_cwd="$(cat {shlex.quote(CWD_PATH)} 2>/dev/null || echo /app)"
cd "$_cwd" 2>/dev/null || cd /workspace || exit 1
eval "$1"
_exit_code=$?
export -p > {shlex.quote(ENV_PATH)}
pwd > {shlex.quote(CWD_PATH)}
exit $_exit_code
"""
# reset: the dirs, /app (the working dir's link when the image has none), the shell's first cwd and env, the wrapper
PREPARE = (
    "mkdir -p /workspace /output /logs/verifier /root && "
    "cd /workspace && "
    '{ [ -d /app ] || { _P="$(pwd)"; [ "$_P" != "/" ] && ln -sf "$_P" /app; }; } && '
    f"printf '%s\\n' /app > {shlex.quote(CWD_PATH)} && "
    f": > {shlex.quote(ENV_PATH)} && "
    f"cat > {shlex.quote(WRAPPER_PATH)} <<'VANILLUX_WRAPPER_EOF'\n{WRAPPER}VANILLUX_WRAPPER_EOF\n"
    f"chmod +x {shlex.quote(WRAPPER_PATH)}"
)
# a step's mark (this, then the step's own id): "124" in it when the command exited 124 of itself, none when its
# timeout killed it (swerl_vanillux_sandbox's exit_status_path, @57a155ac)
EXIT_MARK_PREFIX = "/tmp/.swerl_vanillux_exit."

# the context budget: an observation's tokens are estimated from its UTF-8 bytes (Qwen's tokenizer gives ~3-4 bytes a
# token for English and code; 2.5 overestimates), the request's template tokens around it, the least reply worth asking
OBS_BYTES_PER_TOKEN = 2.5
TEMPLATE_TOKENS = 32
MIN_REPLY_TOKENS = 256
MODEL_CALL_ATTEMPTS = 4
STATUS_FILE = "vanillux.json"
TRAJECTORY_FILE = "trajectory.json"


def render_instance(task: str) -> str:
    return INSTANCE_TEMPLATE.replace("{{task}}", task)


def format_error_message(error: str) -> str:
    return FORMAT_ERROR_TEMPLATE.replace("{{error}}", error)


def truncate_observation(output: str) -> str:
    """mini-swe-agent's head/tail cut of a long output, as swerl_vanillux_sandbox applies it."""
    if len(output) <= OBS_MAX_CHARS:
        return output
    elided = len(output) - OBS_HEAD_CHARS - OBS_TAIL_CHARS
    return (
        f"{OBS_TOO_LONG_HINT}\n\n"
        f"---- HEAD ({OBS_HEAD_CHARS} chars) ----\n"
        f"{output[:OBS_HEAD_CHARS]}\n"
        f"---- {elided} chars elided ----\n"
        f"---- TAIL ({OBS_TAIL_CHARS} chars) ----\n"
        f"{output[-OBS_TAIL_CHARS:]}"
    )


def observation(output: str, exit_code: int) -> str:
    return f"{truncate_observation(output) if output else '(no output)'}\n\n(exit_code={exit_code})"


def step_failed(error: str, args: Mapping[str, Any]) -> str:
    """TMax's rollout's answer to a step that raised (its process_request), the episode going on."""
    return f"Step 'bash' failed: {error}. Args: {dict(args)}"


def bash_command(command: str, timeout_s: int, mark: str) -> str:
    """The sandbox command of one step: the wrapper under ``timeout``, as swerl_vanillux_sandbox runs it, from a shell
    that writes ``mark`` once the wrapper exits 124 of itself. ``timeout`` sends its TERM to its whole process group:
    that shell dies of it before it could write one, so a timeout leaves no mark."""
    inner = (
        f'bash {shlex.quote(WRAPPER_PATH)} "$1"; _ec=$?; '
        f'[ "$_ec" -ne 124 ] || echo 124 > {shlex.quote(mark)}; exit "$_ec"'
    )
    return f"timeout --signal=TERM --kill-after=10 {timeout_s} bash -c {shlex.quote(inner)} _ {shlex.quote(command)}"


def exit_mark_probe(mark: str) -> str:
    """Reads a step's mark (empty when there is none) and removes it."""
    return f"if [ -f {shlex.quote(mark)} ]; then cat {shlex.quote(mark)}; rm -f {shlex.quote(mark)}; fi"


def first_call(message: Mapping[str, Any]) -> tuple[str | None, dict] | None:
    """A reply's step: its first tool call, (call id, arguments), when it is a valid ``bash`` call: arguments a JSON
    object, its ``command`` a string or absent. None, a format error, for no call, another tool's call, arguments
    that are no JSON object (TMax's parser: first_tool_call_invalid) or a ``command`` that is no string."""
    calls = message.get("tool_calls") or []
    if not calls:
        return None
    function = calls[0].get("function") or {}
    args = function.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if function.get("name") != "bash" or not isinstance(args, dict) or not isinstance(args.get("command", ""), str):
        return None
    return calls[0].get("id"), args


def estimated_tokens(text: str) -> int:
    return int(len(text.encode("utf-8")) / OBS_BYTES_PER_TOKEN) + 1


def _openai_env(base_url: str, api_key: str) -> dict[str, str]:
    return {"OPENAI_BASE_URL": base_url, "OPENAI_API_KEY": api_key}


class ModelCallError(RuntimeError):
    """The model server failed a call MODEL_CALL_ATTEMPTS times: the episode has no outcome to train on."""


class VanilluxAgent(BaseAgent):
    # the OpenAI client at the server's /v1, the model by the name the server serves, called from this process
    ENDPOINT = Endpoint(model_name=lambda model: model, env=_openai_env, in_sandbox=False)

    @staticmethod
    def name() -> str:
        return "vanillux"

    def version(self) -> str:
        return VERSION

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        max_steps: int = 64,
        max_tokens: int = 16384,
        max_response_tokens: int = 65536,
        max_context_tokens: int = 67584,
        temperature: float | None = None,
        top_p: float | None = None,
        command_timeout: int = 120,
        request_timeout_s: float = 3600.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.max_steps = int(max_steps)
        self.max_tokens = int(max_tokens)
        self.max_response_tokens = int(max_response_tokens)
        self.max_context_tokens = int(max_context_tokens)
        self.temperature = temperature
        self.top_p = top_p
        self.command_timeout = int(command_timeout)
        self.request_timeout_s = float(request_timeout_s)

    @property
    def extra_env(self) -> dict[str, str]:
        """None: Harbor exports an agent's env into every command of its run, and this agent's (the server's URL and
        key) is its own process's; its run reads it from there (_get_env)."""
        return {}

    @staticmethod
    def rollout_kwargs(kwargs: Mapping[str, Any], *, step_limit: int | None, max_tokens: int | None) -> dict:
        """The agent's kwargs with a rollout's limits: its steps (tool calls) and each reply's tokens."""
        kwargs = dict(kwargs)
        if step_limit is not None:
            kwargs["max_steps"] = step_limit
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return kwargs

    @staticmethod
    def outcome(agent_dir: Path) -> Outcome:
        """From the status the run writes as it ends (STATUS_FILE)."""
        try:
            status = json.loads((agent_dir / STATUS_FILE).read_text())
        except (OSError, ValueError):
            return Outcome(exit_status=None, submitted=False, steps=None)
        steps = status.get("steps")
        return Outcome(
            exit_status=status.get("exit_status"),
            submitted=status.get("exit_status") == "submitted",
            steps=steps if isinstance(steps, int) else None,
        )

    @staticmethod
    def messages(agent_dir: Path) -> list[dict[str, Any]] | None:
        """The run's chat as it went to the model (TRAJECTORY_FILE), or None when it is not there."""
        try:
            messages = json.loads((agent_dir / TRAJECTORY_FILE).read_text())
        except (OSError, ValueError):
            return None
        return messages if isinstance(messages, list) else None

    async def setup(self, environment: BaseEnvironment) -> None:
        result = await environment.exec(command=PREPARE, timeout_sec=60)
        if result.return_code != 0:
            output = (result.stdout or "") + (result.stderr or "")
            raise RuntimeError(f"vanillux: the shell's setup failed (rc={result.return_code}): {output}")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_TEMPLATE},
            {"role": "user", "content": render_instance(instruction.strip())},
        ]
        status: dict[str, Any] = {
            "exit_status": "step_limit",
            "steps": 0,
            "model_calls": 0,
            "format_errors": 0,
        }
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        # the conversation's tokens after the last reply (the server's count), what was added since (estimated), and
        # where the response budget ends (the first prompt's tokens plus max_response_tokens)
        context_tokens, pending, limit = None, 0, self.max_context_tokens
        client = openai.AsyncOpenAI(
            base_url=self._get_env("OPENAI_BASE_URL", "OPENAI_API_BASE"),
            api_key=self._get_env("OPENAI_API_KEY") or "EMPTY",
            timeout=self.request_timeout_s,
            max_retries=0,
        )
        started = time.monotonic()
        try:
            while status["steps"] < self.max_steps:
                reply_tokens = self.max_tokens
                if context_tokens is not None:
                    reply_tokens = min(reply_tokens, limit - context_tokens - pending)
                if reply_tokens < MIN_REPLY_TOKENS:
                    status["exit_status"] = "context"
                    break
                try:
                    response = await self._query(client, messages, reply_tokens)
                except openai.BadRequestError as e:  # the server refuses the request: the context is full
                    status.update(exit_status="context", error=str(e)[-500:])
                    break
                status["model_calls"] += 1
                if response.usage is not None:
                    usage["prompt_tokens"] += response.usage.prompt_tokens or 0
                    usage["completion_tokens"] += response.usage.completion_tokens or 0
                    if context_tokens is None:
                        limit = min(limit, (response.usage.prompt_tokens or 0) + self.max_response_tokens)
                    context_tokens = (response.usage.prompt_tokens or 0) + (response.usage.completion_tokens or 0)
                    pending = 0
                # the reply as the server returned it (a session server continues its tokens), every call in it
                message = response.choices[0].message.model_dump(exclude_none=True)
                messages.append(message)
                status["steps"] += 1
                step = first_call(message)
                if step is None:
                    status["format_errors"] += 1
                    added = self._answer(messages, None, format_error_message(NO_TOOL_CALL_ERROR))
                else:
                    call_id, args = step
                    command = args.get("command", "")
                    if "\x00" in command:  # no process takes it as an argument: TMax's exec raised on it
                        added = self._answer(messages, call_id, step_failed("embedded null byte", args))
                    else:
                        output, exit_code, timed_out = await self._bash(environment, command)
                        if timed_out:  # TMax v1.1: the episode's end, before a submit in its output
                            status["exit_status"] = "command_timeout"
                            self._answer(messages, call_id, observation(output, exit_code))
                            break
                        if SUBMIT_MARKER in output:
                            status["exit_status"] = "submitted"
                            break
                        added = self._answer(messages, call_id, observation(output, exit_code))
                pending += estimated_tokens(added) + TEMPLATE_TOKENS
        except ModelCallError as e:
            status.update(exit_status="model_error", error=str(e)[-500:])
            raise
        except asyncio.CancelledError:  # Harbor's timeout of the agent, or the trial cancelled
            status["exit_status"] = "cancelled"
            raise
        except Exception as e:  # the sandbox failed it: no ending of the agent's own
            status.update(exit_status="error", error=f"{type(e).__name__}: {e}"[-500:])
            raise
        finally:
            await client.close()
            status["agent_s"] = round(time.monotonic() - started, 1)
            status.update(usage)
            context.n_input_tokens = usage["prompt_tokens"]
            context.n_output_tokens = usage["completion_tokens"]
            context.metadata = {**(context.metadata or {}), "vanillux": status}
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / TRAJECTORY_FILE).write_text(json.dumps(messages, indent=1, default=str) + "\n")
            (self.logs_dir / STATUS_FILE).write_text(json.dumps(status) + "\n")

    async def _query(self, client: openai.AsyncOpenAI, messages: list[dict[str, Any]], max_tokens: int) -> Any:
        sampling = {k: v for k, v in (("temperature", self.temperature), ("top_p", self.top_p)) if v is not None}
        for attempt in range(1, MODEL_CALL_ATTEMPTS + 1):
            try:
                return await client.chat.completions.create(
                    model=self.model_name, messages=messages, tools=[BASH_TOOL], max_tokens=max_tokens, **sampling
                )
            except openai.BadRequestError:
                raise
            except (openai.APIConnectionError, openai.APIStatusError) as e:
                if attempt == MODEL_CALL_ATTEMPTS:
                    raise ModelCallError(f"{type(e).__name__}: {e}") from e
                logger.warning("vanillux: model call %d/%d failed: %s", attempt, MODEL_CALL_ATTEMPTS, e)
                await asyncio.sleep(2.0 * 2 ** (attempt - 1))
        raise AssertionError("unreachable")

    async def _bash(self, environment: BaseEnvironment, command: str) -> tuple[str, int, bool]:
        """One step's command in the sandbox: its output and exit code, as TMax puts them together (stdout, then stderr
        after a newline, a timeout's notice leading stderr), and whether it ran past its timeout: an exit 124 without
        the step's mark, or Harbor's exec timing out."""
        notice = f"Command timed out after {self.command_timeout}s.\n"
        mark = f"{EXIT_MARK_PREFIX}{uuid.uuid4().hex}"
        try:
            # Harbor's own timeout a margin past timeout's TERM and KILL, in case the sandbox stops answering
            result = await environment.exec(
                command=bash_command(command, self.command_timeout, mark), timeout_sec=self.command_timeout + 30
            )
        except RuntimeError as e:
            if "timed out" not in str(e):
                raise
            return notice, 124, True
        timed_out = False
        if result.return_code == 124:
            probe = await environment.exec(command=exit_mark_probe(mark), timeout_sec=60)
            if probe.return_code != 0:
                raise RuntimeError(f"vanillux: the step's exit mark could not be read (rc={probe.return_code})")
            timed_out = (probe.stdout or "").strip() != "124"
        output, stderr = result.stdout or "", result.stderr or ""
        if timed_out:
            stderr = notice + stderr
        if stderr:
            output = f"{output}\n{stderr}" if output else stderr
        return output, result.return_code, timed_out

    @staticmethod
    def _answer(messages: list[dict[str, Any]], call_id: str | None, content: str) -> str:
        """The step's observation: a tool message for the reply's call, else a user message."""
        if call_id:
            messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
        else:
            messages.append({"role": "user", "content": content})
        return content
