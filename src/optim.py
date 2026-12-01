"""Optimizers for pretrained-encoder fine-tuning (proposal04): AdamW (optionally ZeRO-sharded) or AdamW8bit,
with a stateless linear warm-up / linear decay schedule (exact on resume: lr is a function of the step)."""
import torch


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # No weight decay on biases, LayerNorm/scale vectors, the masked_spec_embed vector and other 1-D tensors.
        (no_decay if p.ndim < 2 or name.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def build_adamw(model, ocfg, world_size):
    name = ocfg["name"]
    groups = param_groups(model, ocfg["weight_decay"])
    kwargs = dict(lr=ocfg["lr"], betas=tuple(ocfg["betas"]), eps=ocfg["eps"])
    if name == "AdamW8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, **kwargs)
    if name != "AdamW":
        raise ValueError(f"Unsupported optimizer {name}")
    if ocfg.get("zero") and world_size > 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        # Adam states sharded across ranks (~2.4 GB/GPU instead of 4.8 GB for 600 M parameters).
        return ZeroRedundancyOptimizer(groups, optimizer_class=torch.optim.AdamW, **kwargs)
    return torch.optim.AdamW(groups, **kwargs)


def is_zero(optimizer):
    from torch.distributed.optim import ZeroRedundancyOptimizer
    return isinstance(optimizer, ZeroRedundancyOptimizer)


class LinearWarmupDecay:
    """lr(step) = peak * min(step / warmup, (total - step) / (total - warmup)), floored at 0.
    `step` = number of completed optimizer updates; schedule interface matches Eden (step_batch/step_epoch)."""

    def __init__(self, optimizer, total_steps, warmup_fraction=None, warmup_steps=None):
        if total_steps < 1:
            raise ValueError("total_steps must be positive")
        self.optimizer, self.total = optimizer, int(total_steps)
        self.warmup = int(warmup_steps) if warmup_steps is not None else max(1, round(warmup_fraction * total_steps))
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.step_batch(0)

    def factor(self, step):
        if step < self.warmup:
            return (step + 1) / self.warmup  # never exactly 0 on the first update
        return max(0.0, (self.total - step) / max(1, self.total - self.warmup))

    def step_batch(self, step):
        f = self.factor(step)
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * f

    def step_epoch(self, epoch):
        pass

    def state_dict(self):
        return {"total": self.total, "warmup": self.warmup, "base_lrs": list(self.base_lrs)}

    def load_state_dict(self, state):
        if state["total"] != self.total or state["warmup"] != self.warmup:
            raise ValueError("Schedule length changed since checkpoint")
        self.base_lrs = list(state["base_lrs"])
