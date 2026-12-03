"""Actual icefall Zipformer2 encoder plus a small character CTC head."""
import torch
from torch import nn
from src.vendor.icefall.zipformer import Zipformer2
from src.vendor.icefall.subsampling import Conv2dSubsampling
from src.vendor.icefall.scaling import ScheduledFloat


class ZipformerCTC(nn.Module):
    def __init__(self, cfg, vocab_size, feature_dim=80):
        super().__init__()
        self.config = cfg
        if cfg["initialization"] != "scratch":
            raise ValueError("P01 supports scratch initialization; resume via checkpoint")
        dropout = lambda: ScheduledFloat((0.0, cfg["dropout_start"]),
                                         (float(cfg["dropout_end_step"]), cfg["dropout_end"]),
                                         default=cfg["dropout_end"])
        self.encoder_embed = Conv2dSubsampling(feature_dim, cfg["encoder_dim"][0], dropout=dropout())
        keys = ["encoder_dim", "encoder_unmasked_dim", "num_encoder_layers", "downsampling_factor",
                "feedforward_dim", "num_heads", "query_head_dim", "value_head_dim", "pos_head_dim",
                "pos_dim", "cnn_module_kernel", "output_downsampling_factor", "causal", "warmup_batches"]
        args = {k: tuple(cfg[k]) if isinstance(cfg[k], list) else cfg[k] for k in keys}
        self.encoder = Zipformer2(**args, dropout=dropout(), chunk_size=(-1,), left_context_frames=(-1,))
        self.ctc_output = nn.Sequential(nn.Dropout(cfg["ctc_dropout"]),
                                        nn.Linear(max(cfg["encoder_dim"]), vocab_size))

    def set_step(self, step):
        # Cache scheduled modules once: walking ~1k modules every update costs host time.
        if not hasattr(self, "_scheduled_modules"):
            scheduled = []
            for name, module in self.named_modules():
                if hasattr(module, "name"):
                    module.name = name
                if hasattr(module, "batch_count"):
                    scheduled.append(module)
            object.__setattr__(self, "_scheduled_modules", scheduled)
        for module in self._scheduled_modules:
            module.batch_count = float(step)

    def forward(self, features, lengths):
        x, lengths = self.encoder_embed(features, lengths)
        mask = torch.arange(x.size(1), device=x.device)[None, :] >= lengths[:, None]
        x, lengths = self.encoder(x.transpose(0, 1), lengths, mask)
        return self.ctc_output(x.transpose(0, 1)).float().log_softmax(-1), lengths


class W2vBertCTC(nn.Module):
    """facebook/w2v-bert-2.0 (MIT) + randomly initialised adapter and CTC head over our 37-token vocabulary.

    Same interface as ZipformerCTC: forward(features[B,T,160], lengths) -> (log_probs[B,T',V] fp32, out_lengths).
    The CTC blank is OUR tokenizer's blank id (pad_token_id), not upstream 0.
    """

    HF_OVERRIDES = ("add_adapter", "num_adapter_layers", "layerdrop", "hidden_dropout", "activation_dropout",
                    "attention_dropout", "feat_proj_dropout", "final_dropout", "mask_time_prob",
                    "mask_time_length", "mask_time_min_masks", "mask_feature_prob", "mask_feature_length")

    def __init__(self, cfg, vocab_size, blank_id, hf_config=None):
        super().__init__()
        from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC
        self.config = cfg
        if hf_config is not None:  # inference / tests: architecture only, weights come from a state_dict
            self.net = Wav2Vec2BertForCTC(Wav2Vec2BertConfig.from_dict(dict(hf_config)))
        else:
            overrides = {k: cfg[k] for k in self.HF_OVERRIDES if k in cfg}
            overrides.update(vocab_size=vocab_size, pad_token_id=blank_id, ctc_loss_reduction="mean",
                             ctc_zero_infinity=True, apply_spec_augment=bool(cfg["apply_spec_augment"]))
            if cfg.get("pretrained"):
                self.net, info = Wav2Vec2BertForCTC.from_pretrained(
                    cfg["pretrained"], revision=cfg["revision"], output_loading_info=True, **overrides)
                # Only the new adapter and CTC head may be freshly initialised; anything else = silent failure.
                fresh = [k for k in info["missing_keys"] if not k.startswith(("lm_head.", "wav2vec2_bert.adapter."))]
                if fresh or info.get("mismatched_keys"):
                    raise RuntimeError(f"Pretrained encoder weights not loaded: {fresh[:5]} {info.get('mismatched_keys')}")
                self.loading_info = {k: sorted(map(str, v))[:50] for k, v in info.items()}
            else:
                base = dict(cfg.get("hf_architecture") or {})
                base.update(overrides)
                self.net = Wav2Vec2BertForCTC(Wav2Vec2BertConfig(**base))
        hc = self.net.config
        if hc.vocab_size != vocab_size or hc.pad_token_id != blank_id:
            raise ValueError("CTC head size / blank id differ from the tokenizer")
        if hf_config is None and hc.apply_spec_augment != bool(cfg["apply_spec_augment"]):
            raise ValueError("apply_spec_augment override was not applied")
        if self.net.wav2vec2_bert.adapter is not None:
            # HF applies `layerdrop` to the adapter layer too: a skipped stride-2 adapter silently doubles the
            # output length while CTC lengths still assume downsampling. Never drop the adapter.
            self.net.wav2vec2_bert.adapter.layerdrop = 0.0
        if cfg.get("gradient_checkpointing"):
            self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def hf_config(self):
        return self.net.config.to_dict()

    def set_step(self, step):  # interface parity with ZipformerCTC (no scheduled modules)
        pass

    def output_lengths(self, feature_lengths):
        c = self.net.config
        lengths = torch.as_tensor(feature_lengths).long()
        if c.add_adapter:
            pad = c.adapter_kernel_size // 2
            for _ in range(c.num_adapter_layers):
                lengths = torch.div(lengths + 2 * pad - c.adapter_kernel_size, c.adapter_stride,
                                    rounding_mode="floor") + 1
        return lengths

    def forward(self, features, lengths):
        mask = (torch.arange(features.size(1), device=features.device)[None, :] < lengths[:, None]).long()
        logits = self.net(input_features=features, attention_mask=mask).logits
        if self.training and torch.is_grad_enabled():
            # Layerdrop skips different layers per rank/microbatch. With gradient accumulation (DDP no_sync), a
            # layer used locally in an earlier microbatch but dropped on ALL ranks in the synchronising one is
            # "globally unused" for DDP: its accumulated gradient is never all-reduced, replicas diverge (and the
            # global-norm clip factor differs per rank). A zero-weighted touch of every parameter makes each
            # parameter part of every forward graph, so DDP always all-reduces every gradient.
            touch = sum(p.reshape(-1)[0] for p in self.parameters() if p.requires_grad)
            logits = logits + (touch * 0.0).to(logits.dtype)
        out_lengths = self.output_lengths(lengths)
        if logits.size(1) != int(self.output_lengths(torch.tensor([features.size(1)]))[0]):
            raise RuntimeError("Model output length differs from the CTC length formula")
        return logits.float().log_softmax(-1), out_lengths


def build_model(cfg, tokenizer, feature_dim=None, hf_config=None):
    kind = cfg["type"]
    if kind == "zipformer_ctc":
        return ZipformerCTC(cfg, len(tokenizer), feature_dim)
    if kind == "w2v_bert_ctc":
        return W2vBertCTC(cfg, len(tokenizer), tokenizer.blank_id, hf_config=hf_config)
    raise ValueError(f"Unknown model.type {kind!r}")


def transient_state(model):
    """icefall adaptive state NOT in state_dict: Whiten.prob (switched min/max during backward)
    and Balancer.mem_cutoff (CUDA memory estimator). Saved per rank for faithful resume."""
    out = {}
    for name, module in model.named_modules():
        if hasattr(module, "min_prob") and hasattr(module, "max_prob") and hasattr(module, "prob"):
            out[name + ".prob"] = float(module.prob)
        estimator = getattr(module, "mem_cutoff", None)
        if estimator is not None:
            out[name + ".mem_cutoff"] = (estimator.count, estimator.count_above, float(estimator.cutoff))
    return out


def load_transient_state(model, state):
    modules = dict(model.named_modules())
    expected = set(transient_state(model))
    if set(state) != expected:
        raise ValueError("Transient module state does not match this model architecture")
    for key, value in state.items():
        name, attribute = key.rsplit(".", 1)
        module = modules[name]
        if attribute == "prob":
            module.prob = value
        else:
            module.mem_cutoff.count, module.mem_cutoff.count_above, module.mem_cutoff.cutoff = value


def output_lengths(feature_lengths):
    """Encoder output lengths computed on CPU (no GPU sync): (T-7)//2, then (x+1)//2."""
    return (((feature_lengths - 7) // 2) + 1) // 2


ZipformerCTC.output_lengths = staticmethod(output_lengths)


def ctc_losses(log_probs, lengths, batch, blank_id, length_fn=output_lengths):
    # Prefer host-side lengths derived from feature lengths; avoids a device sync per microbatch.
    lengths = length_fn(batch["feature_lengths"]) if "feature_lengths" in batch else lengths.cpu()
    feasible = lengths >= batch["minimum_lengths"]
    if not bool(feasible.all()):
        raise ValueError("CTC-infeasible targets escaped preflight")
    # FP32 CTC, no zero_infinity hiding invalid samples.
    return torch.nn.functional.ctc_loss(
        log_probs.transpose(0, 1).contiguous(), batch["labels"].cpu(),
        lengths, batch["label_lengths"].cpu(), blank=blank_id,
        reduction="none", zero_infinity=False,
    ) / batch["label_lengths"].to(log_probs.device).clamp_min(1)
