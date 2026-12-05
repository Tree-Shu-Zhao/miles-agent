# Local patches on top of upstream pins

Patch-form copies of every local change carried on the 3rd-party pins.

The `3rdparty/miles` gitlink pins the UPSTREAM base commit (`8e419cc73`, the
`v0.2.0` release tag, which anyone can fetch from radixark/miles). The patched
commits exist only in local working trees, so the live source is always
**base + these patches applied with `git am`**, in this order:

    cd 3rdparty/miles
    git checkout v0.2.0             # the pinned upstream base, 8e419cc73
    git am ../../patches/miles/miles-reward-key-none-safe.patch
    git am ../../patches/miles/miles-save-while-resident.patch
    git am ../../patches/miles/miles-fp32-lm-head.patch
    git am ../../patches/miles/miles-fp32-lm-head-hybrid.patch
    git am ../../patches/miles/miles-qwen3.5-2B-model-args.patch
    # conflicts: git apply --3way <patch> then resolve + commit

Verified 2026-12-04: on a fresh `v0.2.0` checkout this sequence applies with
plain `git am` and gives tree `32d7333607` (only the commit SHAs differ
between checkouts; `5d0b0f9ba5` without the last patch, `b14a04f595` without
the last two, `c1ff3ccad8` without the last three, `c983ea0703` without the
last four). `patch_ids.txt` pins each patch's `git patch-id --stable`;
`tests/test_miles_patches_applied.py` checks both the ids and the working tree.
The bump from `v0.1.2` (414 upstream commits) dropped four patches:
`miles-mamba-packed-seq-idx.patch` (upstream covers it),
`miles-env-metrics.patch` (miles' log hooks do the job),
`miles-session-text-parts.patch` (no agent here sends part lists) and
`miles-preempt-save.patch` (the entry stops on miles' own
`--save-trigger-sentinel`); their sections below say why. Three patches needed
a port (the v0.2.0 notes in their sections) and two applied unchanged
(reward-key-none-safe, qwen3.5-2B-model-args: same patch ids as before). The bump from `c7d81d478` to `v0.1.2` (840 upstream
commits) dropped `miles-weight-version-spans.patch` and half of the former
`miles-session-client-view.patch`, and `miles-qwen25-tito.patch` went with
Qwen2.5 itself. Consequences:

- `git submodule status` shows `+` for 3rdparty/miles by design; `.gitmodules`
  sets `ignore = all` so `git status` / `git add -A` / `git add -u` leave it
  alone. `git commit -a` does NOT honor that and would re-pin the gitlink to a
  local SHA nobody can fetch: never use `git commit -a` here, never stage
  `3rdparty/miles` unless you are bumping the upstream base.
- `scripts/check_patches.sh` refuses a 3rdparty/miles checkout that lacks any
  of these patches (subject check; `--apply` applies the missing ones in
  `series` order), and `tests/test_miles_patches_applied.py` checks the same
  locally, plus that every patch's id matches `patch_ids.txt`.
- Upstream bump = move the gitlink to the new base, `git checkout <base>`,
  re-`git am` the patches, re-export them with `git format-patch` if they
  needed conflict resolution, and update the SHA above.

## Dropped on the v0.2.0 bump: miles-mamba-packed-seq-idx.patch

It set `PackedSeqParams.seq_idx` from the packed boundaries, so that Megatron's
Mamba mixer restarts its conv and SSM states at every packed sample. Upstream
does the same since #4222 (`fix(megatron): reset Mamba state at packed-sample
boundaries in THD`, in v0.2.0): `get_packed_seq_params` passes
`total_tokens`, from which `PackedSeqParams` derives `seq_idx` itself, and
`tests/fast/backends/megatron_utils/test_packed_seq_params.py` checks the same
`[0]*5 + [1]*2 + [2]*4 + [3]*5` case the patch's test did.
The bug it fixed was found on Nemotron-3.5-Lightning (a smoke run: train vs
rollout log-prob diff 0.08-0.12 and 3% of tokens outside the DPPO trust region,
where Qwen3.5-4B shows 0.009).

## Dropped on the v0.2.0 bump: miles-env-metrics.patch

It averaged every numeric under `sample.metadata["env_metrics"]` over the full
sample set into `rollout/env/*` (training) and `eval/<ds>/env/*` (evaluation)
inside miles' own metrics. miles has hooks for this (the customization docs):
`--custom-rollout-log-function-path` and
`--custom-eval-rollout-log-function-path` get the samples, and their return
value says whether miles' default logging is skipped. `miles_agent/env_metrics.py`
logs the same names through them (`launcher.ENV_METRICS_ARGS`, on every recipe
through `session_args`) and returns False, so miles' own metrics are unchanged;
the env/* row is logged separately at the same step key. The producers did not
change: gym_root's tool_call_agent counts policy_400_truncated and tool_errors
into the /run response, `miles_agent/agent_bridge.py` forwards them and stamps
run_transport_failed=1 on a /run transport failure (otherwise a silent 0.0
reward), and the OPD hook adds its opd_* counters. The session-server v2 caveat
moved with it (the module docstring). `tests/test_env_metrics.py` pins the
miles lines the hooks rely on.

## Dropped on the v0.2.0 bump: miles-session-text-parts.patch

It flattened text-only OpenAI content-part lists (the form ProRL's OpenHands
fork sends) into SGLang's space-joined string, in the forwarded body and in the
messages both session versions render input_ids from: the TITO templates read
string content only. The agents this repo runs send string content (the
env_loop_agent episodes behind agent_bridge, mini-swe-agent under Harbor), and v0.2.0
and upstream main still render the client's messages as sent, so the patch only
mattered for a black-box agent that sends lists: such an agent has to flatten
its content itself, or the patch comes back (its last version is in this
directory's history, with `test_text_part_content_renders_as_sglang_string`).

## Dropped on the v0.2.0 bump: miles-preempt-save.patch

`--preempt-sentinel <path>` made both drivers stop at the earliest safe point
on a preemption or time-limit signal: abort the rollout or eval in flight,
save the last trained step, write `<path>.done`. `scripts/run_local.sh` now
does it with miles' own `--save-trigger-sentinel` (docs/cluster.md, Contract C):
on the job's sentinel it touches `<sentinel>.save`; miles saves at its next
train step (synchronously) and removes the file; the entry then writes
`<sentinel>.done` (`{"rollout_id": N}` from the checkpoint tracker), stops the
driver's ray job (named through `MILES_SCRIPT_RAY_SUBMISSION_ID`) and the
driver, and the wrapper requeues or exits as before. What changes: the rollout
in flight is finished and trained on instead of aborted, so the save lands
after the rest of that rollout and one train step; the signal's lead (600 s
before a time limit, a preemption's GraceTime) must cover that, or the kill
comes first and the run resumes from its last periodic save. The miles fast
tests the patch brought (tests/fast/utils/test_preempt.py, the lock and
train-actor tests) left the smoke list with it.

## Not a patch: TE's attention window for FlashAttention 4 (the v0.2.0 image)

The first train step under the v0.2.0 image died in the backward with `SM100
backward with head_dim=256 does not support local attention`. Transformer Engine
hands FlashAttention 4 its causal window `(-1, 0)`. Since flash-attn-4
4.0.0b30, FA4 reads a mixed-sign pair as a literal band, so `(-1, 0)` is an
empty local window. The forward is wrong at every head dim, and the head_dim 256
backward (Qwen3.5's full-attention layers) refuses it. `--attention-backend
auto` picks the same FA4 path, and TE's cuDNN path has no head_dim 256 backward
for this shape (radixark/miles#4735).

The fix is no patch: `miles_agent/te_fa4_window.py` is miles' Megatron init hook
(`--custom-megatron-init-path`, `launcher.TE_FA4_WINDOW_ARGS`, on every
training run). It rebinds TE's two FA4 entry points so that a negative window
side reaches FA4 as `None`. This is the same mapping as the open upstream
radixark/miles#4465 and TE's own fix (TransformerEngine#3540, backported as
radixark/TransformerEngine 6d8b505, which this image's TE lacks). Drop the hook
once the image's TE carries the backport.

## Dropped on the v0.1.2 bump: miles-qwen25-tito.patch

The qwen25 TITO tokenizer entry for Qwen2.5 (stock TITO has none: the engine
stops at `<|im_end|>` while the chat template renders `<|im_end|>\n`, so the
default splice drops one token per ChatML turn boundary). Qwen2.5 is retired:
the recipes run the Qwen3.5 / Qwen3 families, whose TITO entries are upstream
(`qwen35`, `qwen3`; miles_agent/launcher.py MODEL_FAMILIES), so nothing
selects qwen25 any more and `--tito-model qwen25` is now an invalid choice.
Branches that still run Qwen2.5 keep the patch on their own pins.

## Dropped on the v0.1.2 bump: miles-weight-version-spans.patch

It fixed the `weight_version/mixed_version_ratio` blind spot: miles read
only the trailing scalar `weight_version`, so a request whose decode
straddled a weight update looked version-pure. Upstream now does the same
(#1891 and #1892): `Sample.weight_versions` holds the per-call token spans
from `meta_info["weight_versions"]` on the native path and the session
path, and `mixed_version_ratio` counts versions over all spans. The patch's
other half, `weight_version/retracted_sample_ratio` and
`retractions_per_sample` from `meta_info["num_retractions"]`, was dropped
with it: it was the fallback signal for when spans are missing, and both
read ~0 on our runs (docs/agentic_rl_metrics.md).

## miles-reward-key-none-safe.patch

Dict-reward support fix (applies cleanly).
Aborted/unscored samples keep
reward=None and never meet the reward hook, so with the miles_agent
reward-routing contract active ({"env", "train"} + metadata raw_reward):
(a) key extraction crashed on None["key"] in both eval collection twins and
get_reward_value instead of flowing into none_reward_ratio accounting, and
(b) the raw_reward metadata paths (metrics + train-data conversion) gated on
samples[0] then crashed on the first unscored sample. Pass None through and
fall back per sample. Found by mrsmoke16/18 (eval slices with aborted
episodes — agent /run 500s under load are a pre-existing flake at this
scale: passed smokes carried ~174 of them).

## miles-save-while-resident.patch

Zero-weight checkpoint fix (ported by hand:
the drivers now call `rollout_executor.save()` instead of
`rollout_manager.save.remote()`, and upstream moved the eval-before-train
block next to the old `save()`). v0.1.2 still had the bug: `--offload-train`
still forced the backup off (its arguments.py:3679), `wake_up()` only resumes
torch_memory_saver, `save_model()` saves the model as it is, and both
`use_critic` branches still offload before the save gate. Upstream's opt-in
`--rematerialize-param-from-master-weight` rebuilds the actor's params only
(it asserts `num_critic_only_steps == 0`), so it does not cover this path.
With --offload-train miles
force-disables the param-buffer CPU backup (arguments.py:1645 in v0.2.0), so
torch_memory_saver.pause() DISCARDS bf16 param contents and wake_up()
remaps fresh zero pages; only the next train step's weights_backuper
restore refills them. Both drivers' use_critic branches offloaded the
just-trained model BEFORE the save gate, then save's onload()+save_model
serialized all-zero bf16 weights while the separately backed-up optimizer
state stayed real. Silent: the converter, the save log, and in-loop evals
(sglang holds real weights) all look healthy. Hit every one of
colo1n_ppo_r1's 10 checkpoints (sync colocated PPO); GRPO and criticless
async runs were safe only because their branch saves before offloading.
Fix: decide the save before training and save each model inline while
resident (the proven criticless pattern). Weights for the affected run
were recovered offline from the distributed optimizer's fp32 main params
(an offline recovery script, validated bitwise on a good ckpt).
Worth reporting upstream together with the finding below.

v0.2.0 port: the bug is still there (`--offload-train` still sets
`disable_param_buffers_cpu_backup`, and both drivers' critic branches still
offload before `save()` onloads). v0.2.0's `train.py` now saves the rollout
state before the models ("persist data progress before model saving
publishes the latest checkpoint", and `tests/fast/test_train.py` checks that
order): the port keeps it by saving the rollout state when the save is decided,
before the train step (it is stored per rollout id, so the state is the same as
after the step), then each model inline. `train_async.py` keeps v0.2.0's order
(models, then rollout state).

## miles-fp32-lm-head.patch

The trainer scores the policy with fp32 logits (no upstream equivalent).
`--sglang-enable-fp32-lm-head` already makes
the engines sample from fp32 logits, but Megatron's output layer rounds the
trainer's logits to bf16 (a spacing of 0.125 for logits in [16, 32)), so the
log-probs the loss and its importance ratios use come from a different
distribution than the one sampled. `--fp32-lm-head` passes Megatron's
`output_processor` hook to the model's forward (training and forward-only),
which hands back the final hidden states and the output weight instead of
the logits; `get_log_probs_and_entropy` then computes each response chunk's
logits as bf16 x bf16 with fp32 accumulation and output, their logsumexp, the
sampled tokens' log-probs and, detached, the entropy (`loss/hub/fp32_lm_head.py`).
The backward recomputes each chunk with TF32 matmuls and accumulates the
weight gradient in fp32, so no `[tokens, vocab]` tensor of the micro-batch
exists: it also frees the bf16 logits and their gradient (35 GB each for a
69,632-token micro-batch over Qwen3.5's 248,320-token vocabulary).

Limits (`validate_fp32_lm_head_args`, from miles_validate_args): Megatron
backend, tensor and context parallel 1, no `--true-on-policy-mode`, no
sampling-support replay (`--rollout-top-p` below 1 or `--rollout-top-k`: their
masks of the logits; checked on the flags, since miles derives
`use_sampling_support_replay` later), entropy coefficient 0 (the entropy is
observed, never differentiated). Tests:
tests/fast/backends/training_utils/loss/test_fp32_lm_head.py (log-probs,
entropy and gradients equal fp32 autograd on the full logits).


v0.2.0 port: the flag is declared in `miles/utils/args/configs/train.py`; the
dispatch sits before v0.2.0's `--log-probs-backend` choice. The validator now
reads `tensor_model_parallel_size` / `context_parallel_size` without a default
and also refuses `--log-probs-backend fused`, a critic (the hook would replace
its value head; checked on `--advantage-estimator ppo`, since miles derives
`use_critic` later in miles_validate_args: reading `args.use_critic` raised
AttributeError on every run, found by the tmax smoke on nsc-svg, 2026-12-04)
and `--loss-type score_centering` (its `map_logit_rows` needs
whole-vocabulary logit rows). Upstream main (after v0.2.0) has
`--log-probs-backend fused_lm_head` on the same `output_processor` hook, but
its tiles are the output layer's bf16 logits: it saves memory, not precision,
so it does not replace this patch.

## miles-fp32-lm-head-hybrid.patch

`--fp32-lm-head` for a model whose forward has no `output_processor` hook
(after miles-fp32-lm-head.patch). Megatron's
`HybridModel`, which Megatron-Bridge builds for Nemotron-H (Mamba-2 + MoE +
attention), does not take the hook, so the first patch's forward failed on it.
`fp32_lm_head.hidden_states_out(model)` now wraps both forward calls: a model
whose forward takes the hook (`GPTModel`) gets it as before; any other has its
output layer return its input for the call, so the model's own
`logits.transpose(0, 1)` hands back the final hidden states in the hook's
`[b, s, h]` layout and the output weight goes to the same stash. A model with
MTP layers but no hook is refused (their loss runs through the output layer
before the logits do): Nemotron-H trains without its MTP layer
(`MILES_NEMOTRONH_KEEP_MTP` unset). Tests: the `hidden_states_out` cases in
tests/fast/backends/training_utils/loss/test_fp32_lm_head.py.

## miles-qwen3.5-2B-model-args.patch

`scripts/models/qwen3.5-2B.py` (after miles-fp32-lm-head-hybrid.patch). v0.2.0
(like v0.1.2) ships model-arg scripts for Qwen3.5
0.8B / 4B / 9B / 27B / 35B-A3B but not 2B, and `--megatron-model-type` is
resolved only against the pin's scripts/models (model_args_utils.py), so a
Qwen3.5-2B policy (the R2S paper's 2B students)
could neither be converted nor trained. The script is the 4B one with the 2B
dimensions from Qwen/Qwen3.5-2B config.json: 24 layers, hidden 2048, ffn
6144, 8 heads / 2 kv groups, tied embeddings (no
`--untie-embeddings-and-output-weights`, like 0.8B and 4B). Upstreamable as is.

## Finding: offload-train x distributed weight push (no patch)

The async-PPO crash investigated on 2026-08-30 (CUDA illegal memory access in
the pp process group at the first weight push) is NOT keep-old-actor or the
critic - it is --offload-train (torch_memory_saver) x
update_weight_from_distributed. Isolation matrix: koa+async no-offload PASS,
critic colocated+offload PASS, critic async+offload CRASH, grpo async+offload
no-critic CRASH, ppo async no-offload PASS. Async PPO arms therefore pass
--no-offload-train (both 7B models resident; fits a 288 GB GPU).

A fifth patch (miles-uncorrected-async-ppo.patch, an env-var escape hatch
around validate_async_off_policy_correction) was carried briefly for the
algorithm campaign and removed on 2026-08-31 after the fa3n_ppo_r1
post-mortem confirmed the validator's rationale: uncorrected async PPO
runs with ratio==1 (clip inert) and collapses. Standard practice now:
don't run it; async PPO uses --keep-old-actor (+ optional --use-tis).
