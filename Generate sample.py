"""
generate_sample.py
Creates sample.wav with:
  - two clear pause regions
  - one ba-ba-ball style repetition pattern
  - light background noise for realism
"""

import numpy as np
import soundfile as sf


SR = 22050
RNG = np.random.default_rng(7)


def tone(freq, duration, amp=0.4):
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    fade = max(1, int(0.01 * SR))
    envelope = np.ones_like(t)
    envelope[:fade] = np.linspace(0, 1, fade)
    envelope[-fade:] = np.linspace(1, 0, fade)
    return amp * np.sin(2 * np.pi * freq * t) * envelope


def silence(duration):
    return np.zeros(int(SR * duration))


segments = [
    tone(200, 0.40),   # Intro speech
    silence(0.70),     # Pause 1 -> 0.4s to 1.1s
    tone(195, 0.49),   # Lead-in speech
    silence(0.05),
    tone(220, 0.14),   # "ba"
    silence(0.06),
    tone(220, 0.14),   # "ba"
    silence(0.06),
    tone(220, 0.26),   # "ball"
    silence(0.60),     # Pause 2 -> 2.3s to 2.9s
    tone(205, 0.80),   # Ending speech
]

audio = np.concatenate(segments)
audio += 0.002 * RNG.standard_normal(len(audio))
audio = audio / np.max(np.abs(audio))

sf.write("sample.wav", audio, SR)
print(f"sample.wav created - {round(len(audio) / SR, 2)}s")
