# LIBRE Speech Analyzer

LIBRE is a lightweight Python project for detecting pause segments and simple repetition patterns in speech audio. It is designed for quick local experiments, comes with a synthetic demo sample, and includes an optional dataset download script for broader testing.

## Features

- Detects pause regions longer than a configurable threshold
- Detects short repetition patterns such as `ba-ba-ball`
- Supports command-line use and programmatic imports
- Includes a sample audio generator for quick testing
- Includes an optional Kaggle dataset workflow for experiments

## Project Files

- `Speech analyzer.py` - main CLI entry point for analyzing an audio file
- `speech_analyzer.py` - import-friendly wrapper so other scripts can call `analyze()`
- `Generate sample.py` - creates the demo `sample.wav`
- `Download datasets.py` - downloads LibriSpeech and UCLASS samples from Kaggle
- `sample.wav` - synthetic example audio for quick testing

## Requirements

- Python 3.14.3 was used for the current local setup
- Install dependencies with `pip install -r requirements.txt`

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Start

Generate the demo sample:

```powershell
python "Generate sample.py"
```

Analyze the generated sample:

```powershell
python "Speech analyzer.py" sample.wav
```

Use the analyzer from Python code:

```python
from speech_analyzer import analyze

result = analyze("sample.wav")
print(result)
```

## Example Output

```text
File: sample.wav
Pause Segments:
[0.4s - 1.1s], [2.3s - 2.9s]
Total Pause Duration: 1.3s
Repetitions:
Detected pattern: "ba-ba-ball"
Repetition Count: 2
```

## Dataset Workflow

The dataset helper script downloads:

- `yasiashpot/librispeech`
- `vudominhgiang/uclass-stuttered-speech-clips-sep-28k-format`

Before running it, make sure your Kaggle credentials are configured for `kagglehub`.

```powershell
python "Download datasets.py"
```

## Notes

- The current detection logic is heuristic-based, not model-based.
- Noise reduction is optional and only used when enabled in the analyzer config.
- This repository ignores local virtual-environment folders so only the project files are published to GitHub.
- Because some scripts use spaces in their filenames, wrap them in quotes when running from the command line.
