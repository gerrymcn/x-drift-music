import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from typing import Tuple
from transformers import AutoProcessor, MusicgenForConditionalGeneration

# "deep ambient chill, warm evolving pads, spacious reverb, subtle field recording texture, no drums, calming",
# "lofi ambient chillout, mellow chords, soft vinyl crackle, airy textures, minimal percussion, relaxed",
#  "In the air tonight by phil collins if it was deep ambient chill, warm evolving pads, spacious reverb, subtle field recording texture, drums",  
PROMPTS = PROMPTS = [
    "ambient space music, steady downtempo beat 90 bpm, light tight kick and soft snare, subtle shuffled hats, warm evolving pads, airy synth arpeggio, wide stereo, clean mix, minimal changes, no vocals, focus coding",
    "deep space ambient with a gentle motorik rhythm, minimal percussion, soft kick on quarters, brushed snare, restrained hi-hats, smooth bass pulse, shimmering pads, calm futuristic mood, consistent groove, no vocals",
    "cosmic ambient chill, steady rhythm 80 bpm, light percussion and muted kick, soft analog bassline, drifting pads, sparkly plucks, subtle tape hiss, polished but understated, loopable, productivity background, no vocals",
    "ambient techno-lite (very minimal), 100 bpm, clean kick, soft clap, delicate hi-hats, mellow sub bass, long reverb pads, slow evolving texture, low complexity, consistent energy, no vocals",
    "space station lounge ambient, steady beat 85 bpm, minimal drum kit, quiet kick, soft rim clicks, gentle hats, warm Rhodes-like chords, slow arps, distant synth choir, smooth and non-distracting, no vocals",
    "sci-fi ambient with light breakbeat, steady and restrained, low-volume drums, soft ghost notes, smooth pad swell, subtle granular sparkle, stable tempo, focused work music, no vocals, no dramatic drops",
    "ambient synthwave for concentration, 95 bpm, light drums, tight kick, soft snare, simple bass groove, lush pads, gentle arpeggiator, wide stereo, clean master, consistent and loopable, no vocals",
    "space ambient with polyrhythmic percussion (very subtle), steady pulse, minimal kick, soft hats, warm bass drone, evolving pad texture, sparkling high synth, calm, repetitive, productivity background, no vocals",
]

# Generate multiple candidates per prompt and keep the "best" one.
# For ambient, a simple proxy is: after processing, pick the candidate with the highest RMS.
NUM_CANDIDATES = 3


def _remove_dc(audio: np.ndarray) -> np.ndarray:
    """Remove DC offset per channel."""
    if audio.ndim == 1:
        return audio - float(np.mean(audio))
    # shape (samples, channels)
    return audio - np.mean(audio, axis=0, keepdims=True)


def _peak(audio: np.ndarray) -> float:
    return float(np.max(np.abs(audio))) if audio.size else 0.0


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0


def _peak_normalize(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    p = _peak(audio)
    if p <= 0:
        return audio
    gain = target_peak / p
    return audio * gain


def _soft_limiter(audio: np.ndarray, drive: float = 1.8) -> np.ndarray:
    """Gentle soft clip/limiter using tanh. drive ~1.2–2.5 is typical."""
    # tanh soft clip, rescaled so 1.0 stays ~1.0
    return np.tanh(drive * audio) / np.tanh(drive)


def process_audio(audio: np.ndarray, target_peak: float = 0.95, limiter_drive: float = 1.8) -> np.ndarray:
    """Simple mastering: DC remove -> peak normalize -> soft limiter -> peak normalize."""
    audio = np.asarray(audio, dtype=np.float32)
    audio = _remove_dc(audio)
    audio = _peak_normalize(audio, target_peak=target_peak)
    audio = _soft_limiter(audio, drive=limiter_drive)
    audio = _peak_normalize(audio, target_peak=target_peak)
    # final safety
    audio = np.clip(audio, -1.0, 1.0)
    return audio


def write_wav(path: str, audio: np.ndarray, sr: int) -> None:
    """Write float32 WAV in [-1, 1], shape (samples,) or (samples, channels)."""
    audio = process_audio(audio)
    wavfile.write(path, rate=sr, data=audio)


def generate_best_for_prompt(
    model: MusicgenForConditionalGeneration,
    processor: AutoProcessor,
    prompt: str,
    device: str,
    max_new_tokens: int,
    guidance_scale: float,
    temperature: float,
    top_k: int,
    num_candidates: int = NUM_CANDIDATES,
) -> Tuple[np.ndarray, float]:
    """Return best audio (samples, channels) and its RMS after processing."""
    best_audio = None
    best_score = -1.0

    for _ in range(num_candidates):
        inputs = processor(text=[prompt], padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            audio_values = model.generate(
                **inputs,
                do_sample=True,
                guidance_scale=guidance_scale,
                temperature=temperature,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
            )

        # audio_values: (batch=1, channels, samples) -> (samples, channels)
        clip = audio_values.detach().cpu().numpy()[0]
        clip = np.transpose(clip, (1, 0))

        processed = process_audio(clip)
        score = _rms(processed)

        if score > best_score:
            best_score = score
            best_audio = processed

    assert best_audio is not None
    return best_audio, best_score


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    device = pick_device()
    print(f"Using device: {device}")

    # Model + processor
    #model_id = "facebook/musicgen-small"
    #model_id = "facebook/musicgen-medium"
    model_id = "facebook/musicgen-large"

    processor = AutoProcessor.from_pretrained(model_id)
    model = MusicgenForConditionalGeneration.from_pretrained(model_id)

    # Move to device
    model.to(device)

    # Generation settings
    duration_s = 20

    # MusicGen tokens are produced at ~50 tokens/sec (rule of thumb)
    max_new_tokens = int(duration_s * 50)

    # Decoding params: tuned slightly toward stability/cleaner ambient
    guidance_scale = 5
    temperature = 0.8
    top_k = 120

    t0 = time.time()
    results = []
    for prompt in PROMPTS:
        best_audio, score = generate_best_for_prompt(
            model=model,
            processor=processor,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            guidance_scale=guidance_scale,
            temperature=temperature,
            top_k=top_k,
            num_candidates=NUM_CANDIDATES,
        )
        results.append((prompt, best_audio, score))
    dt = time.time() - t0

    print(
        f"Generated {len(PROMPTS)} prompt(s) with {NUM_CANDIDATES} candidate(s) each "
        f"(~{duration_s}s target) in {dt:.1f}s"
    )

    sr = model.config.audio_encoder.sampling_rate
    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, (_prompt, audio, score) in enumerate(results, start=1):
        out_path = out_dir / f"ambient_chill_{i}.wav"
        write_wav(str(out_path), audio, sr)
        print(f"Wrote: {out_path} (selected RMS={score:.4f})")


if __name__ == "__main__":
    main()