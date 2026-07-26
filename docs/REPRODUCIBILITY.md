# Reproducibility record

## Version

The article should cite release `v1.0.0` and the immutable archive DOI created after linking the public GitHub repository to Zenodo.

## Code-to-claim map

| Software claim | Implementation |
|---|---|
| 126-dimensional two-hand landmark representation | `landmark_lstm_app.py`, `enrol_phrases_dtw.py`, `build_word_templates.py` |
| LSTM real-time classifier | `landmark_lstm_app.py` |
| ResNet-18 512-dimensional features and BiLSTM | `resnet_lstm_app.py` |
| Few-shot phrase enrolment | `enrol_phrases_dtw.py` |
| Sliding-window DTW phrase recognition | `realtime_phrases_dtw.py` |
| Ordered word-to-sentence composition | `realtime_two_word_sentence.py`, `realtime_multi_sentence.py` |
| Speech output | Windows SAPI or `pyttsx3`, depending on application |
| Optional video/audio recording | DTW real-time applications plus `ffmpeg` |

## Parameters represented in the supplied code

- Phrase enrolment: 5 examples per phrase, 1.2 seconds, assumed 20 fps, at least 8 hand-detected frames.
- Phrase recognition: 1.2-second window, DTW threshold 12.0, 8 confirmation frames, 2-second cooldown.
- Word templates: 32-frame resampling, minimum 10 hand frames, up to 30 templates per word.
- Ordered sentence demo: DTW threshold 14.0, 5 confirmation frames and an idle gate between words.
- Landmark LSTM prototype: 30 frames, 60 epochs, learning rate 0.001 and batch size 8.
- ResNet-LSTM prototype: 16 frames, 35 epochs, learning rate 0.0003 and batch size 4.

## Important boundary

No supplied Python file imports Hugging Face Transformers or implements T5. Consequently, T5 sentence generation is not claimed as part of this software release. Any future T5 module should be released and independently validated before it is added to the article or repository metadata.
