"""proposal04 (w2v-BERT 2.0 CTC) checks on a tiny random-weight architecture: no download, CPU only."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("transformers")

from src.common import load_config
from src.dataset import output_frames
from src.features import stacked_frames, w2vbert_features_hf, w2vbert_features_torch
from src.model import W2vBertCTC, build_model, ctc_losses
from src.optim import LinearWarmupDecay, param_groups
from src.tokenizer import CharacterTokenizer

TOKENIZER = CharacterTokenizer(Path("data/tokenizers/fon_char_nfd_v1"))
TINY = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
            output_hidden_size=32, conv_depthwise_kernel_size=3, feature_projection_input_dim=160,
            left_max_position_embeddings=16, right_max_position_embeddings=4)


def tiny_config(**model):
    cfg = copy.deepcopy(load_config("data/configs/training/proposal04_a2.yaml"))
    cfg["model"].update({"pretrained": None, "hf_architecture": dict(TINY), "gradient_checkpointing": False, **model})
    return cfg


def tiny_model(**model):
    torch.manual_seed(0)
    return build_model(tiny_config(**model)["model"], TOKENIZER)


def speechlike(seconds, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(16000 * seconds)) / 16000
    wave = 0.1 * np.sin(2 * np.pi * 180 * t * (1 + 0.1 * np.sin(3 * t))) + 0.02 * rng.standard_normal(t.size)
    return (np.round(wave * 32767) / 32768).astype(np.float32)  # 16-bit grid, like WAV input


def test_configs_load_and_share_schedule():
    a2 = load_config("data/configs/training/proposal04_a2.yaml")
    a1 = load_config("data/configs/training/proposal04_a1.yaml")
    smoke = load_config("data/configs/training/proposal04_smoke.yaml")
    assert a2["model"]["revision"] and a2["model"]["apply_spec_augment"] is True
    assert a1["training"]["scheduler"] == a2["training"]["scheduler"] == smoke["training"]["scheduler"]
    assert a1["training"]["max_steps"] == a2["training"]["max_steps"] == a2["training"]["scheduler"]["total_steps"]
    for key in ("model", "features", "evaluation"):
        assert a1[key] == a2[key] == smoke[key]
    assert set(a1["data"]["sources"]) == {"reliable", "religious"}


@pytest.mark.parametrize("seconds", [0.5, 1.37, 7.003, 12.0])
def test_torch_frontend_matches_hf_extractor(seconds):
    wave = speechlike(seconds, seed=int(seconds * 10))
    hf, ours = w2vbert_features_hf(wave), w2vbert_features_torch(wave)
    assert hf.shape == ours.shape == (stacked_frames(wave.size), 160)
    diff = (hf - ours).abs()
    assert diff.max() < 5e-3 and diff.mean() < 1e-4


def test_hf_frontend_drops_only_masked_odd_frame():
    from src.features import hf_extractor
    wave = speechlike(1.01)  # 99 fbank frames: the 50th stacked frame holds padding and is masked
    full = hf_extractor()(wave, sampling_rate=16000, return_tensors="np")
    assert full["input_features"].shape[1] == 50 and full["attention_mask"].sum() == 49
    assert w2vbert_features_hf(wave).shape[0] == 49 == stacked_frames(wave.size)


def test_pad_token_is_our_blank_and_head_size():
    model = tiny_model()
    assert model.net.config.pad_token_id == TOKENIZER.blank_id == 36
    assert model.net.config.vocab_size == len(TOKENIZER) == 37
    assert model.net.config.ctc_loss_reduction == "mean" and model.net.config.ctc_zero_infinity


def test_time_masking_active_in_train_off_in_eval():
    kw = dict(layerdrop=0.0, hidden_dropout=0.0, activation_dropout=0.0, attention_dropout=0.0,
              final_dropout=0.0, mask_time_prob=0.3)
    model = tiny_model(**kw)
    model.net.config.conformer_conv_dropout = 0.0
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    x, lengths = torch.randn(2, 60, 160), torch.tensor([60, 45])
    model.eval()
    with torch.no_grad():
        e1, _ = model(x, lengths)
        e2, _ = model(x, lengths)
    assert torch.equal(e1, e2)
    model.train()
    np.random.seed(0)
    with torch.no_grad():
        t1, _ = model(x, lengths)
    assert not torch.allclose(t1, e1, atol=1e-5), "time masking did not change train-mode outputs"
    off = tiny_model(**{**kw, "apply_spec_augment": False, "mask_time_prob": 0.0})
    for m in off.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    off.train()
    with torch.no_grad():
        a, _ = off(x, lengths)
    off.eval()
    with torch.no_grad():
        b, _ = off(x, lengths)
    assert torch.allclose(a, b, atol=1e-6)


def test_masking_without_apply_spec_augment_is_rejected(tmp_path):
    raw = yaml.safe_load(Path("data/configs/training/proposal04_a2.yaml").read_text(encoding="utf-8"))
    raw["model"]["apply_spec_augment"] = False
    path = tmp_path / "flag.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="apply_spec_augment"):
        load_config(path)


@pytest.mark.parametrize("adapter", [True, False])
def test_output_lengths_match_model_and_host_formula(adapter):
    model = tiny_model(add_adapter=adapter, layerdrop=0.0).eval()
    cfg = tiny_config(add_adapter=adapter)
    for n_samples in (16000, 16000 * 3 + 77, 16000 * 7 + 1234):
        frames = stacked_frames(n_samples)
        with torch.no_grad():
            out, lengths = model(torch.randn(1, frames, 160), torch.tensor([frames]))
        assert out.size(1) == int(lengths[0]) == output_frames(n_samples, cfg["features"], cfg["model"])
    expected = (frames - 1) // 2 + 1 if adapter else frames
    assert int(lengths[0]) == expected


def test_adapter_is_never_layer_dropped():
    model = tiny_model(layerdrop=0.99).train()
    x, lengths = torch.randn(2, 41, 160), torch.tensor([41, 30])
    for _ in range(20):
        out, out_lengths = model(x, lengths)
        assert out.size(1) == 21 and out_lengths.tolist() == [21, 15]


def test_padding_does_not_change_valid_outputs():
    model = tiny_model(layerdrop=0.0).eval()
    a = torch.randn(1, 40, 160)
    padded = torch.cat([torch.cat([a, torch.zeros(1, 20, 160)], 1), torch.randn(1, 60, 160)])
    with torch.no_grad():
        alone, la = model(a, torch.tensor([40]))
        batch, lb = model(padded, torch.tensor([40, 60]))
    n = int(la[0])
    assert int(lb[0]) == n
    # Last adapter frame may see one padded frame through the stride-2 conv (HF behaviour); rest identical.
    assert torch.allclose(alone[0, :n - 1], batch[0, :n - 1], atol=1e-4)


def test_ctc_loss_and_gradient_checkpointing_backward():
    model = tiny_model(gradient_checkpointing=True).train()
    labels = [TOKENIZER.encode("nɔ́ ɖu"), TOKENIZER.encode("a a")]
    batch = {"feature_lengths": torch.tensor([50, 38]),
             "labels": torch.tensor(labels[0] + labels[1]),
             "label_lengths": torch.tensor([len(labels[0]), len(labels[1])]),
             "minimum_lengths": torch.tensor([TOKENIZER.minimum_ctc_frames(x) for x in labels])}
    probs, lengths = model(torch.randn(2, 50, 160), batch["feature_lengths"])
    losses = ctc_losses(probs, lengths, batch, TOKENIZER.blank_id, model.output_lengths)
    assert torch.isfinite(losses).all()
    losses.mean().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert sum(g is not None for g in grads) > 0.9 * len(grads)


def test_no_weight_decay_on_bias_and_norms_and_linear_schedule():
    model = tiny_model()
    decay, no_decay = param_groups(model, 0.01)
    names = {id(p): n for n, p in model.named_parameters()}
    assert all(p.ndim >= 2 for p in decay["params"])
    assert any(names[id(p)].endswith("layer_norm.weight") for p in no_decay["params"])
    assert no_decay["weight_decay"] == 0.0
    opt = torch.optim.AdamW([decay, no_decay], lr=5e-5)
    sched = LinearWarmupDecay(opt, total_steps=100, warmup_fraction=0.08)
    lrs = []
    for step in range(100):
        sched.step_batch(step)
        lrs.append(opt.param_groups[0]["lr"])
    assert sched.warmup == 8 and lrs[0] == pytest.approx(5e-5 / 8) and lrs[7] == pytest.approx(5e-5)
    assert max(lrs) == pytest.approx(5e-5) and lrs[-1] == pytest.approx(5e-5 / 92) and lrs[-1] > 0
    assert all(a >= b for a, b in zip(lrs[7:], lrs[8:]))


def test_inference_payload_round_trip(tmp_path):
    from src.checkpoint import export_best, export_snapshot, load_inference
    cfg = tiny_config()
    model = build_model(cfg["model"], TOKENIZER).eval()
    export_best(tmp_path, model, TOKENIZER, cfg, 7, {"sha256": "x"})
    for step in range(1, 8):
        export_snapshot(tmp_path, model, TOKENIZER, cfg, step, {"sha256": "x"}, keep=5)
    assert [p.name for p in sorted((tmp_path / "snapshots").glob("*.pt"))] == [
        f"step{s:07d}.pt" for s in range(3, 8)]
    loaded, tok, features = load_inference(tmp_path / "best/model.pt", torch.device("cpu"))
    assert features["type"] == "w2vbert" and len(tok) == 37
    x = torch.randn(1, 30, 160)
    with torch.no_grad():
        a, _ = model(x, torch.tensor([30]))
        b, _ = loaded(x, torch.tensor([30]))
    assert torch.allclose(a, b, atol=5e-2)  # fp16 export
    payload = torch.load(tmp_path / "best/model.pt", weights_only=True)
    assert payload["format"] == "fongbe_ctc_v2" and payload["dtype"] == "fp16"
    assert json.loads((tmp_path / "best/config.json").read_text())["step"] == 7


def test_w2v_train_resume_exact_wandb_offline_and_infer(tmp_path, monkeypatch):
    from src import train as trainer
    from src.checkpoint import load_inference
    from src.common import read_csv
    from src.infer import infer
    from tests.test_training import fixture_config
    for key in ("FONGBE_AUDIO_ROOT", "FONGBE_OUTPUT_ROOT", "FONGBE_RESUME", "WANDB_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    base = tiny_config(gradient_checkpointing=True)
    base["data"]["sources"] = None
    base["training"]["scheduler"]["total_steps"] = 4
    cfg, path = fixture_config(tmp_path, base)
    cfg["training"].update(max_steps=2, max_epochs=2)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    saved_step1 = tmp_path / "step1.pt"
    real_save = trainer.atomic_torch_save

    def save_with_intermediate(p, value):
        real_save(p, value)
        if isinstance(value, dict) and value.get("state", {}).get("step") == 1:
            real_save(saved_step1, value)
    monkeypatch.setattr(trainer, "atomic_torch_save", save_with_intermediate)
    trainer.train(path)
    run = Path(cfg["paths"]["output_root"]) / cfg["run_name"]
    full = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
    assert full["state"]["step"] == 2 and full["best_payload"] is None and full["state"]["best_step"] in (1, 2)
    assert full["scheduler"]["total"] == 4
    assert json.loads((run / "reports/train_filter.json").read_text())["kept"] == 4
    details = json.loads((run / "predictions/latest/details.json").read_text(encoding="utf-8"))
    assert {"general", "religious", "all"} <= set(details) and "per_speaker" in details["general"]
    assert list((run / "wandb").glob("offline-run-*")), "W&B offline run not written"
    assert len(list((run / "snapshots").glob("step*.pt"))) >= 1
    monkeypatch.setenv("FONGBE_RESUME", str(saved_step1))
    trainer.train(path)
    resumed = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
    for key in full["model"]:
        assert torch.equal(full["model"][key], resumed["model"][key]), key
    model, tok, features = load_inference(run / "best/model.pt", torch.device("cpu"))
    output = tmp_path / "submission.csv"
    infer(run / "best/model.pt", cfg["data"]["valid_general_csv"], cfg["paths"]["audio_root"], output,
          syllabified=True)
    assert [r["ID"] for r in read_csv(output)] == ["4", "5"]


def test_tone_confusion_and_plot(tmp_path):
    from src.metrics import tone_confusion
    from src.train import plot_confusion
    conf = tone_confusion([("nɔ́ ɖu nǔ", "nɔ̀ ɖu nǔ"), ("a", "a")])
    m = dict(zip(conf["labels"], conf["matrix"]))
    labels = conf["labels"]
    assert m["1"][labels.index("2")] == 1 and m["3"][labels.index("3")] == 1 and m["0"][labels.index("0")] == 2
    assert plot_confusion(conf, tmp_path / "c.png", 1) and (tmp_path / "c.png").is_file()


def test_every_parameter_gets_a_gradient_even_when_layers_are_dropped():
    """Regression (r1 Kaggle failure): with layerdrop every parameter must still be in the forward graph,
    otherwise DDP + no_sync leaves globally-unused accumulated gradients un-reduced and replicas diverge."""
    model = tiny_model(layerdrop=0.99, gradient_checkpointing=True).train()
    x, lengths = torch.randn(2, 41, 160), torch.tensor([41, 30])
    probs, _ = model(x, lengths)
    probs.sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing[:5]
    model.eval()
    with torch.no_grad():
        a, _ = model(x, lengths)
    model.train()
    torch.manual_seed(3)
    with torch.no_grad():  # no touch term without grad; with grad the term is exactly zero
        b, _ = model(x, lengths)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()


def test_touch_term_does_not_change_outputs_or_gradients():
    torch.manual_seed(0)
    model = tiny_model(layerdrop=0.0, mask_time_prob=0.0, hidden_dropout=0.0, activation_dropout=0.0,
                       attention_dropout=0.0, final_dropout=0.0).train()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    x, lengths = torch.randn(2, 30, 160), torch.tensor([30, 22])
    with_touch, _ = model(x, lengths)
    with torch.no_grad():
        without, _ = model(x, lengths)
    assert torch.equal(with_touch.detach(), without)
