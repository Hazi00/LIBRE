"""
Speech analyzer for pause detection and simple repetition detection.

The module keeps a small public surface:
  - `analyze(path)` for programmatic use
  - direct CLI execution for quick local runs

The current heuristics are intentionally lightweight and tuned to the
project's synthetic `sample.wav`, while still remaining usable for
dataset experiments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping
import os
import warnings

import librosa
import numpy as np

warnings.filterwarnings("ignore")

noise_reducer = None
try:
    import noisereduce as noise_reducer
except ImportError:
    noise_reducer = None

NOISEREDUCE_AVAILABLE = noise_reducer is not None


@dataclass(frozen=True)
class AnalysisConfig:
    use_noise_reduction: bool = False
    split_top_db: int = 20
    split_frame_length: int = 512
    split_hop_length: int = 128
    merge_gap_seconds: float = 0.12
    min_pause_duration: float = 0.30
    repetition_min_unit_duration: float = 0.08
    repetition_max_unit_duration: float = 0.35
    repetition_max_gap: float = 0.12
    repetition_pitch_tolerance_hz: float = 25.0
    min_repetition_units: int = 3

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None = None) -> "AnalysisConfig":
        if values is None:
            return cls()

        merged = asdict(cls())
        merged.update(dict(values))
        return cls(**merged)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CONFIG = AnalysisConfig().to_dict()


@dataclass(frozen=True)
class SpeechUnit:
    start: float
    end: float
    duration: float
    dominant_freq: float

    def to_dict(self) -> dict[str, float]:
        return {
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "dominant_freq": self.dominant_freq,
        }


@dataclass(frozen=True)
class PauseSegment:
    start: float
    end: float
    duration: float

    def to_dict(self) -> dict[str, float]:
        return {
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
        }


@dataclass(frozen=True)
class RepetitionEvent:
    start: float
    end: float
    pattern: str
    repetition_count: int
    units: list[SpeechUnit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "pattern": self.pattern,
            "repetition_count": self.repetition_count,
            "units": [unit.to_dict() for unit in self.units],
        }


@dataclass(frozen=True)
class AnalysisResult:
    file: str
    pauses: list[PauseSegment]
    total_pause_duration: float
    repetitions: list[RepetitionEvent]

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "pauses": [pause.to_dict() for pause in self.pauses],
            "total_pause_duration": round(self.total_pause_duration, 3),
            "repetitions": [repetition.to_dict() for repetition in self.repetitions],
        }


class AudioPreprocessor:
    """Loads and normalizes audio before analysis."""

    def __init__(self, filepath: Path, config: AnalysisConfig):
        self.filepath = filepath
        self.config = config

    def load(self) -> tuple[np.ndarray, int]:
        return librosa.load(self.filepath, sr=None, mono=True)

    @staticmethod
    def normalize(signal: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(signal))) if signal.size else 0.0
        if peak > 0:
            return signal / peak
        return signal

    def remove_noise(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if not self.config.use_noise_reduction or noise_reducer is None:
            return signal

        profile_size = max(1, min(len(signal), int(sample_rate * 0.25)))
        noise_profile = signal[:profile_size]
        return noise_reducer.reduce_noise(
            y=signal,
            sr=sample_rate,
            y_noise=noise_profile,
            prop_decrease=0.7,
        )

    def process(self) -> tuple[np.ndarray, int, float]:
        signal, sample_rate = self.load()
        signal = self.normalize(signal)
        signal = self.remove_noise(signal, sample_rate)
        duration = float(librosa.get_duration(y=signal, sr=sample_rate))
        return signal, sample_rate, duration


class FeatureExtractor:
    """Extracts speech intervals and lightweight descriptors."""

    def __init__(self, signal: np.ndarray, sample_rate: int, config: AnalysisConfig):
        self.signal = signal
        self.sample_rate = sample_rate
        self.config = config

    def extract_speech_units(self) -> list[SpeechUnit]:
        intervals = librosa.effects.split(
            self.signal,
            top_db=self.config.split_top_db,
            frame_length=self.config.split_frame_length,
            hop_length=self.config.split_hop_length,
        )

        units: list[SpeechUnit] = []
        for start_sample, end_sample in intervals:
            segment = self.signal[start_sample:end_sample]
            start_time = round(start_sample / self.sample_rate, 3)
            end_time = round(end_sample / self.sample_rate, 3)
            units.append(
                SpeechUnit(
                    start=start_time,
                    end=end_time,
                    duration=round(end_time - start_time, 3),
                    dominant_freq=round(self.dominant_frequency(segment), 1),
                )
            )
        return units

    def dominant_frequency(self, segment: np.ndarray) -> float:
        if segment.size == 0:
            return 0.0

        windowed = segment * np.hanning(len(segment))
        spectrum = np.abs(np.fft.rfft(windowed))
        if not np.any(spectrum):
            return 0.0

        frequencies = np.fft.rfftfreq(len(segment), d=1 / self.sample_rate)
        return float(frequencies[np.argmax(spectrum)])

    def merge_nearby_units(self, units: list[SpeechUnit]) -> list[SpeechUnit]:
        if not units:
            return []

        merged: list[SpeechUnit] = [units[0]]
        for unit in units[1:]:
            gap = unit.start - merged[-1].end
            if gap <= self.config.merge_gap_seconds:
                merged[-1] = SpeechUnit(
                    start=merged[-1].start,
                    end=unit.end,
                    duration=round(unit.end - merged[-1].start, 3),
                    dominant_freq=merged[-1].dominant_freq,
                )
            else:
                merged.append(unit)
        return merged


class PauseDetector:
    """Builds pause segments from merged speech intervals."""

    def __init__(self, config: AnalysisConfig):
        self.config = config

    def detect(self, speech_runs: list[SpeechUnit], total_duration: float) -> list[PauseSegment]:
        if not speech_runs:
            return []

        pauses: list[PauseSegment] = []
        previous_end = 0.0

        for run in speech_runs:
            gap = run.start - previous_end
            if gap >= self.config.min_pause_duration:
                pauses.append(
                    PauseSegment(
                        start=round(previous_end, 3),
                        end=round(run.start, 3),
                        duration=round(gap, 3),
                    )
                )
            previous_end = run.end

        trailing_gap = total_duration - previous_end
        if trailing_gap >= self.config.min_pause_duration:
            pauses.append(
                PauseSegment(
                    start=round(previous_end, 3),
                    end=round(total_duration, 3),
                    duration=round(trailing_gap, 3),
                )
            )

        return pauses


class RepetitionDetector:
    """Detects repeated short units such as ba-ba-ball."""

    def __init__(self, config: AnalysisConfig):
        self.config = config

    def detect(self, speech_units: list[SpeechUnit]) -> list[RepetitionEvent]:
        events: list[RepetitionEvent] = []
        current_group: list[SpeechUnit] = []

        for unit in speech_units:
            if not self._is_repetition_unit(unit):
                self._flush_group(current_group, events)
                current_group = []
                continue

            if not current_group:
                current_group = [unit]
                continue

            previous = current_group[-1]
            gap = unit.start - previous.end
            pitch_delta = abs(unit.dominant_freq - previous.dominant_freq)

            if gap <= self.config.repetition_max_gap and pitch_delta <= self.config.repetition_pitch_tolerance_hz:
                current_group.append(unit)
            else:
                self._flush_group(current_group, events)
                current_group = [unit]

        self._flush_group(current_group, events)
        return events

    def _is_repetition_unit(self, unit: SpeechUnit) -> bool:
        return self.config.repetition_min_unit_duration <= unit.duration <= self.config.repetition_max_unit_duration

    def _flush_group(self, group: list[SpeechUnit], events: list[RepetitionEvent]) -> None:
        if len(group) < self.config.min_repetition_units:
            return

        events.append(
            RepetitionEvent(
                start=round(group[0].start, 3),
                end=round(group[-1].end, 3),
                pattern=self._classify(group),
                repetition_count=len(group) - 1,
                units=list(group),
            )
        )

    @staticmethod
    def _classify(group: list[SpeechUnit]) -> str:
        durations = [unit.duration for unit in group]
        if len(group) >= 3 and durations[-1] > float(np.mean(durations[:-1])) * 1.4:
            return "ba-ba-ball"
        return "syllable repetition"


class Reporter:
    """Formats results for console output."""

    @staticmethod
    def render(result: AnalysisResult) -> str:
        lines = [f"File: {result.file}", "Pause Segments:"]

        if result.pauses:
            pause_line = ", ".join(
                f"[{pause.start:.1f}s - {pause.end:.1f}s]" for pause in result.pauses
            )
            lines.append(pause_line)
        else:
            lines.append("None")

        lines.append(f"Total Pause Duration: {result.total_pause_duration:.1f}s")
        lines.append("Repetitions:")

        if result.repetitions:
            for repetition in result.repetitions:
                lines.append(f'Detected pattern: "{repetition.pattern}"')
                lines.append(f"Repetition Count: {repetition.repetition_count}")
        else:
            lines.append("Detected pattern: None")
            lines.append("Repetition Count: 0")

        return "\n".join(lines)

    def print_report(self, result: AnalysisResult) -> None:
        print(self.render(result))


class SpeechAnalyzer:
    """Coordinates preprocessing, feature extraction, and reporting."""

    def __init__(self, config: AnalysisConfig | Mapping[str, Any] | None = None):
        if isinstance(config, AnalysisConfig):
            self.config = config
        else:
            self.config = AnalysisConfig.from_mapping(config)

    def analyze_file(self, filepath: str | os.PathLike[str]) -> AnalysisResult:
        path = Path(filepath)

        preprocessor = AudioPreprocessor(path, self.config)
        signal, sample_rate, duration = preprocessor.process()

        extractor = FeatureExtractor(signal, sample_rate, self.config)
        speech_units = extractor.extract_speech_units()
        speech_runs = extractor.merge_nearby_units(speech_units)

        pause_detector = PauseDetector(self.config)
        pauses = pause_detector.detect(speech_runs, duration)

        repetition_detector = RepetitionDetector(self.config)
        repetitions = repetition_detector.detect(speech_units)

        total_pause_duration = sum(pause.duration for pause in pauses)
        return AnalysisResult(
            file=path.name,
            pauses=pauses,
            total_pause_duration=round(total_pause_duration, 3),
            repetitions=repetitions,
        )


def analyze(
    filepath: str | os.PathLike[str],
    config: AnalysisConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Analyze an audio file and print a compact summary.

    Returns a serializable dictionary so other project scripts can reuse it.
    """

    result = SpeechAnalyzer(config).analyze_file(filepath)
    Reporter().print_report(result)
    return result.to_dict()


def main() -> int:
    import sys

    if len(sys.argv) < 2:
        print('Usage: python "Speech analyzer.py" <audio_file.wav>')
        print('Example: python "Speech analyzer.py" sample.wav')
        return 1

    audio_path = Path(sys.argv[1])
    if not audio_path.exists():
        print(f"Error: File not found - {audio_path}")
        return 1

    analyze(audio_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
