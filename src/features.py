"""w2v-BERT 2.0 frontend (SeamlessM4TFeatureExtractor semantics), training and inference.

Per utterance: waveform*2^15 -> Kaldi-style 80-mel fbank (25 ms Povey window, 10 ms hop, preemphasis 0.97,
DC removal, no dither, snip_edges) -> per-utterance mean / variance normalisation (ddof=1, eps 1e-7) ->
stacking of 2 consecutive frames -> [F // 2, 160].

Padding semantics (recorded for proposal05): the HF extractor pads F to an even number of frames with
`padding_value` and marks the stacked frame containing the pad as masked (attention_mask[k] = frame 2k+1 is
real). We therefore keep exactly F // 2 stacked frames per utterance and drop the masked odd tail; batches
are right-padded with zeros plus an attention mask, so the padding value never reaches unmasked outputs.
"""
import numpy as np
import torch

SAMPLE_RATE = 16000
WINDOW = 400
HOP = 160
STRIDE = 2


def stacked_frames(n_samples):
    """Number of 160-dim frames the model sees for an utterance of n_samples."""
    frames = max(0, (int(n_samples) - WINDOW) // HOP + 1)
    return frames // STRIDE


_EXTRACTOR = None


def hf_extractor():
    global _EXTRACTOR
    if _EXTRACTOR is None:
        from transformers import SeamlessM4TFeatureExtractor
        # Same parameters as facebook/w2v-bert-2.0 preprocessor_config.json (no network access needed).
        _EXTRACTOR = SeamlessM4TFeatureExtractor(feature_size=80, num_mel_bins=80, sampling_rate=SAMPLE_RATE,
                                                 stride=STRIDE, padding_value=1.0)
    return _EXTRACTOR


def w2vbert_features_hf(wave):
    """Reference implementation: the Hugging Face extractor itself (numpy, CPU)."""
    wave = np.asarray(wave, dtype=np.float32)
    out = hf_extractor()(wave, sampling_rate=SAMPLE_RATE, return_attention_mask=True, return_tensors="np")
    feats, mask = out["input_features"][0], out["attention_mask"][0].astype(bool)
    valid = int(mask.sum())
    if not mask[:valid].all():
        raise ValueError("Unexpected non-prefix attention mask from the HF extractor")
    return torch.from_numpy(np.ascontiguousarray(feats[:valid], dtype=np.float32))


def w2vbert_features_torch(wave):
    """Lightweight re-implementation with torchaudio Kaldi fbank (for frugal CPU inference, proposal05).
    Tested against w2vbert_features_hf (tests/test_w2vbert.py)."""
    import torchaudio
    x = torch.as_tensor(np.asarray(wave, dtype=np.float32)).reshape(1, -1) * 32768.0
    fb = torchaudio.compliance.kaldi.fbank(
        x, sample_frequency=SAMPLE_RATE, num_mel_bins=80, frame_length=25.0, frame_shift=10.0,
        dither=0.0, preemphasis_coefficient=0.97, remove_dc_offset=True, window_type="povey",
        round_to_power_of_two=True, snip_edges=True, low_freq=20.0, high_freq=0.0, use_energy=False,
        use_log_fbank=True, use_power=True, energy_floor=0.0)
    fb = fb.double()
    fb = (fb - fb.mean(0, keepdim=True)) / torch.sqrt(fb.var(0, unbiased=True, keepdim=True) + 1e-7)
    n = fb.size(0) // STRIDE
    return fb[:n * STRIDE].reshape(n, 80 * STRIDE).float()


def w2vbert_features(wave, implementation="hf"):
    if implementation == "hf":
        return w2vbert_features_hf(wave)
    if implementation == "torch":
        return w2vbert_features_torch(wave)
    raise ValueError(f"Unknown w2vbert feature implementation {implementation!r}")
