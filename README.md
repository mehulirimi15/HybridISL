# HybridISL

HybridISL is an open-source Python research software package for webcam-based Indian Sign Language (ISL) recognition. The release consolidates four prototype workflows used in the accompanying Software Impacts article:

1. MediaPipe hand-landmark extraction with LSTM classification.
2. MediaPipe hand cropping with ResNet-18 and BiLSTM classification.
3. Few-shot phrase enrolment and real-time phrase recognition using Dynamic Time Warping (DTW).
4. DTW-based ordered word recognition for short two-word sentence assembly, text display, speech output, and optional demonstration recording.

## Scope of this release

The supplied executable code implements landmark-LSTM, ResNet-LSTM and DTW workflows. It **does not contain a T5 training or inference implementation**. The repository and Software Impacts article therefore describe only functionality that is present in version 1.0.0. This avoids overstating the released software.

## Repository structure

- `src/hybridisl/apps/` – seven executable research applications.
- `src/hybridisl/data/phrase_templates_dtw.json` – demonstration templates for four phrases.
- `docs/USER_GUIDE.md` – installation, data layout and key controls.
- `docs/REPRODUCIBILITY.md` – mapping from article claims to scripts and parameters.
- `paper/` – submission-ready Software Impacts files.
- `tests/` – non-camera smoke tests.

## Installation

Python 3.10 or 3.11 is recommended. A webcam is required for real-time applications.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

For scripts that record and merge microphone audio, install `ffmpeg` and ensure it is on `PATH`.

## Configuration

The original absolute Windows paths were removed. Configure locations with environment variables:

```text
HYBRIDISL_DATA_ROOT   Folder containing class-wise training videos
HYBRIDISL_MODEL_PATH Model checkpoint path
HYBRIDISL_BASE_DIR    Working directory for phrase templates and recordings
HYBRIDISL_WORD_DIR    Folder containing one subfolder per word
HYBRIDISL_OUTPUT_DIR  Output folder for generated word templates
```

Example on Windows PowerShell:

```powershell
$env:HYBRIDISL_BASE_DIR="$PWD"
python src/hybridisl/apps/enrol_phrases_dtw.py
python src/hybridisl/apps/realtime_phrases_dtw.py
```

## Quick start: phrase-level DTW demo

The repository includes the author-generated `phrase_templates_dtw.json` for `good morning`, `good night`, `thank you`, and `how are you`. Because these templates contain normalized hand landmarks from one signer, results for another signer may be poor. For scientifically valid use, create signer-specific templates:

```bash
python src/hybridisl/apps/enrol_phrases_dtw.py
python src/hybridisl/apps/realtime_phrases_dtw.py
```

## Reproducibility and privacy

No raw participant video is distributed. The included JSON contains normalized numerical landmark sequences, not images. Users should obtain consent and applicable ethics approval before recording or publishing identifiable sign-language video or audio.

## Citation

Use `CITATION.cff`. After archival release, replace the placeholder repository/DOI fields with the final GitHub and Zenodo identifiers.

## Licence

MIT License. Third-party packages and datasets retain their own licences and terms.
