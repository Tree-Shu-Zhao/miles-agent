"""TMax's DPPO with the binary total-variation trust region, as miles' TIS/RS hook.

As in TMax (arXiv 2606.23321; DPPO arXiv 2602.04879): the engine's log-probs are the old policy mu, PPO's clip is off,
and a token's loss is -A * r with r = pi / mu. A token is masked where its probability moved more than DELTA and the
update would push it further ((A > 0 and r > 1) or (A < 0 and r < 1)); masked tokens still count in the denominator.
The ratio's gradient is capped at RATIO_CAP like TMax's --dppo_ratio_cap 10 (r > cap: pg_loss * cap / r). Log-probs
are clamped to [-30, 0] as TMax does. The hook sees pg_loss, not A: with the clip off, A's sign is -pg_loss's.

    --use-rollout-logprobs --eps-clip 1e6 --eps-clip-high 1e6 \\
    --get-mismatch-metrics --custom-tis-function-path miles_agent.dppo.dppo_binary_tv

and neither --use-tis nor --eps-clip-c.
"""

from typing import Any

import torch

# TMax's threshold on |mu(y) - pi(y)| (qwen35_4b.sh --dppo_divergence_threshold 0.1)
DELTA = 0.1
# TMax's cap on the importance ratio's weight (qwen35_4b.sh --dppo_ratio_cap 10.0)
RATIO_CAP = 10.0
# eps_clip at least this: PPO's clip, which DPPO drops, is off
NO_CLIP = 1e3


def dppo_binary_tv(
    args: Any,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    if min(args.eps_clip, args.eps_clip_high) < NO_CLIP or getattr(args, "eps_clip_c", None) is not None:
        raise ValueError("dppo_binary_tv needs PPO's clip off: --eps-clip 1e6 --eps-clip-high 1e6, no --eps-clip-c")
    if not args.use_rollout_logprobs:
        raise ValueError("dppo_binary_tv needs --use-rollout-logprobs: mu is the rollout engine's policy")
    pi_log = torch.cat(train_log_probs, dim=0).detach().float()
    mu_log = torch.cat(rollout_log_probs, dim=0).to(pi_log.device).float()
    if pi_log.shape != pg_loss.shape or mu_log.shape != pg_loss.shape:
        raise ValueError(f"dppo_binary_tv: log-probs {pi_log.shape} / {mu_log.shape} vs pg_loss {pg_loss.shape}")
    tv = (pi_log.clamp(-30, 0).exp() - mu_log.clamp(-30, 0).exp()).abs()
    ratio = (pi_log - mu_log).clamp(-20, 20).exp()
    loss = pg_loss.detach()
    away = ((loss < 0) & (ratio > 1)) | ((loss > 0) & (ratio < 1))
    masked = (tv > DELTA) & away
    capped = ratio > RATIO_CAP
    # above the cap the gradient's weight is cap, not r: scale -A * r by cap / r (detached)
    scale = torch.where(capped, RATIO_CAP / ratio, torch.ones_like(ratio)) * (~masked).to(ratio.dtype)
    metrics = {
        "dppo_masked_frac": masked.float(),
        "dppo_tv": tv,
        "dppo_tv_over_frac": (tv > DELTA).float(),
        "dppo_ratio_capped_frac": (capped & ~masked).float(),
    }
    return pg_loss * scale.to(pg_loss.dtype), loss_masks, metrics
