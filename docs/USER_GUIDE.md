# User guide

## Data layouts

### Class-wise video training

```text
data/videos/
  class_name_1/*.mp4
  class_name_2/*.mp4
```

Used by `landmark_lstm_app.py` and `resnet_lstm_app.py`.

### Word-template generation

```text
data/words/
  thank/*.mp4
  you/*.mp4
  good/*.mp4
  morning/*.mp4
  night/*.mp4
```

Run `build_word_templates.py`, which writes `word_templates_dtw.json` to `HYBRIDISL_OUTPUT_DIR`.

## Applications

| Script | Purpose | Principal controls |
|---|---|---|
| `landmark_lstm_app.py` | Train/load landmark LSTM and run webcam inference | Q quits |
| `resnet_lstm_app.py` | Train/load ResNet-18 + BiLSTM and run webcam inference | Q quits |
| `enrol_phrases_dtw.py` | Record five examples for four phrases | 1-4 label, R record, Q quit |
| `realtime_phrases_dtw.py` | Recognize enrolled complete phrases | R recording toggle, Q quit |
| `build_word_templates.py` | Generate templates from word folders | command line execution |
| `realtime_two_word_sentence.py` | Recognize thank -> you in order | A arm, R record, Q quit |
| `realtime_multi_sentence.py` | Select one of three two-word sequences | 1-3 mode, A arm, R record, Q quit |

## Platform notes

The audio-enabled DTW applications use Windows SAPI through `pywin32`; therefore their speech component is Windows-specific. Recognition and display logic are otherwise standard Python/OpenCV. `ffmpeg` is optional and is required only to mux recorded video and microphone audio.

## Model and data availability

Neural-network checkpoints and raw training videos are not included. They may be large, contain identifiable people, or be subject to third-party dataset licences. The scripts can train checkpoints from a user-provided class-wise video directory. The phrase template JSON is included only as an illustrative numerical example; enrolment is recommended for each signer.
