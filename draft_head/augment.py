"""Real-world acoustic augmentation using real environmental & MUSAN noise banks,
room reverb, gain variation, and 8 kHz telephony band-limiting. 100% real human voices, zero TTS.
"""
from __future__ import annotations

import random
from pathlib import Path
import numpy as np


def _fft_convolve_same(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(x) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)
    peak = int(np.argmax(np.abs(h)))
    return y[peak : peak + len(x)].astype(np.float32)


class RealNoiseAugmenter:
    """Applies real environmental/MUSAN background noises, room reverb, and 8 kHz telephony."""

    def __init__(self, noise_dir: Path, seed: int = 41):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.noise_files: list[Path] = []
        root = Path(noise_dir)
        if root.exists():
            self.noise_files = sorted(root.rglob("*.wav"))
        print(f"[augment] Loaded {len(self.noise_files)} real noise WAVs from {root}", flush=True)

    def _load_mono_16k(self, path: Path) -> np.ndarray:
        import soundfile as sf
        import soxr

        w, sr = sf.read(str(path), dtype="float32")
        if w.ndim > 1:
            w = w[:, 0]
        if sr != 16000:
            w = soxr.resample(w, sr, 16000).astype(np.float32)
        return w

    def _add_noise(self, wave: np.ndarray, snr_db: float) -> np.ndarray:
        if not self.noise_files:
            return wave
        nf = self.rng.choice(self.noise_files)
        try:
            noise = self._load_mono_16k(nf)
        except Exception:
            return wave
        if len(noise) == 0:
            return wave
        if len(noise) < len(wave):
            reps = (len(wave) // len(noise)) + 1
            noise = np.tile(noise, reps)
        start = self.rng.randint(0, max(0, len(noise) - len(wave)))
        seg = noise[start : start + len(wave)]
        sig_rms = float(np.sqrt(np.mean(wave**2)) + 1e-8)
        noi_rms = float(np.sqrt(np.mean(seg**2)) + 1e-8)
        if noi_rms < 1e-6:
            return wave
        scale = sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0)))
        out = wave + seg * scale
        peak = float(np.max(np.abs(out)) + 1e-8)
        if peak > 0.99:
            out = out * (0.98 / peak)
        return out.astype(np.float32)

    def _add_room_reverb(self, wave: np.ndarray) -> np.ndarray:
        # Lightweight Schroeder-style diffuse room impulse response (RT60 = 0.15..0.65s)
        rt60 = self.rng.uniform(0.15, 0.65)
        n = int(16000 * min(rt60, 0.5))
        t = np.arange(n, dtype=np.float32) / 16000.0
        decay = np.exp(-6.9078 * t / rt60)
        rir = self.np_rng.standard_normal(n).astype(np.float32) * decay * self.rng.uniform(0.15, 0.45)
        rir[0] = 1.0  # direct path
        rir /= float(np.sqrt(np.sum(rir**2)) + 1e-8)
        out = _fft_convolve_same(wave, rir)
        peak = float(np.max(np.abs(out)) + 1e-8)
        if peak > 0.99:
            out = out * (0.98 / peak)
        return out.astype(np.float32)

    def _telephony_8k(self, wave: np.ndarray) -> np.ndarray:
        import soxr

        w8 = soxr.resample(wave, 16000, 8000)
        w16 = soxr.resample(w8, 8000, 16000).astype(np.float32)
        return w16[: len(wave)]

    def augment(self, wave: np.ndarray) -> tuple[np.ndarray, str]:
        mode = self.rng.choices(
            ["noise", "reverb_noise", "telephony_noise", "reverb", "gain_noise"],
            weights=[0.40, 0.25, 0.20, 0.05, 0.10],
            k=1,
        )[0]
        w = wave.copy()
        if mode == "noise":
            w = self._add_noise(w, snr_db=self.rng.uniform(4.0, 18.0))
        elif mode == "reverb_noise":
            w = self._add_room_reverb(w)
            w = self._add_noise(w, snr_db=self.rng.uniform(6.0, 20.0))
        elif mode == "telephony_noise":
            w = self._add_noise(w, snr_db=self.rng.uniform(8.0, 22.0))
            w = self._telephony_8k(w)
        elif mode == "reverb":
            w = self._add_room_reverb(w)
        elif mode == "gain_noise":
            gain = 10.0 ** (self.rng.uniform(-12.0, 6.0) / 20.0)
            w = np.clip(w * gain, -0.99, 0.99).astype(np.float32)
            w = self._add_noise(w, snr_db=self.rng.uniform(5.0, 18.0))
        return w, mode
