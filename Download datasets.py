"""
download_datasets.py
Downloads both datasets from Kaggle and runs analysis on sample files.
Requires: pip install kagglehub librosa noisereduce scipy soundfile numpy
"""

import os
import sys

def download_datasets():
    try:
        import kagglehub
    except ImportError:
        print("Install kagglehub first: pip install kagglehub")
        sys.exit(1)

    print("Downloading LibriSpeech dataset...")
    librispeech_path = kagglehub.dataset_download("yasiashpot/librispeech")
    print(f"LibriSpeech path: {librispeech_path}")

    print("\nDownloading UCLASS Stuttered Speech dataset...")
    uclass_path = kagglehub.dataset_download(
        "vudominhgiang/uclass-stuttered-speech-clips-sep-28k-format"
    )
    print(f"UCLASS path: {uclass_path}")

    return librispeech_path, uclass_path


def find_audio_files(root_path, extensions=(".wav", ".flac", ".mp3"), limit=5):
    files = []
    for dirpath, _, filenames in os.walk(root_path):
        for f in filenames:
            if f.lower().endswith(extensions):
                files.append(os.path.join(dirpath, f))
                if len(files) >= limit:
                    return files
    return files


if __name__ == "__main__":
    from speech_analyzer import analyze

    librispeech_path, uclass_path = download_datasets()

    print("\n" + "=" * 60)
    print("  ANALYZING LIBRISPEECH SAMPLES (normal speech)")
    print("=" * 60)
    libri_files = find_audio_files(librispeech_path, limit=3)
    for f in libri_files:
        analyze(f)

    print("\n" + "=" * 60)
    print("  ANALYZING UCLASS SAMPLES (stuttered speech)")
    print("=" * 60)
    uclass_files = find_audio_files(uclass_path, limit=3)
    for f in uclass_files:
        analyze(f)