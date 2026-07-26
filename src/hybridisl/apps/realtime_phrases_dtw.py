"""HybridISL application script.

Adapted from the research prototype for the public v1.0.0 release.
Paths are configurable through HYBRIDISL_* environment variables; see README.md.
"""
import os, json, time, threading, subprocess
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
import win32com.client
import sounddevice as sd
import soundfile as sf

# =========================
# PATHS
# =========================
BASE_DIR = os.environ.get("HYBRIDISL_BASE_DIR", os.getcwd())
TEMPLATES_JSON = os.path.join(BASE_DIR, "phrase_templates_dtw.json")
RECORD_DIR = os.path.join(BASE_DIR, "recordings")

# =========================
# SETTINGS
# =========================
WINDOW_SECONDS = 1.2
FPS_ASSUMED = 20
WINDOW = int(WINDOW_SECONDS * FPS_ASSUMED)

DTW_THRESHOLD = 12.0          # tighten/loosen if needed
CONFIRM_FRAMES = 8            # prevents early speaking
COOLDOWN_SECONDS = 2.0
RESET_SECONDS = 1.0
WARMUP_SECONDS = 2.0
REQUIRE_HAND = True

VIDEO_FPS = 20
AUDIO_SR = 44100
AUDIO_CH = 1

mp_hands = mp.solutions.hands

# =========================
# AUDIO RECORDING THREAD
# =========================
record_audio_flag = False

def record_audio_to_wav(wav_path):
    global record_audio_flag
    with sf.SoundFile(wav_path, mode="w", samplerate=AUDIO_SR, channels=AUDIO_CH) as f:
        def callback(indata, frames, time_info, status):
            if record_audio_flag:
                f.write(indata.copy())
            else:
                raise sd.CallbackStop()
        with sd.InputStream(samplerate=AUDIO_SR, channels=AUDIO_CH, callback=callback):
            while record_audio_flag:
                time.sleep(0.05)

# =========================
# HELPERS
# =========================
def extract_hands(frame, hands):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    left = np.zeros((21, 3), dtype=np.float32)
    right = np.zeros((21, 3), dtype=np.float32)
    l_ok = False
    r_ok = False

    if res.multi_hand_landmarks and res.multi_handedness:
        for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
            label = handed.classification[0].label
            pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            if label == "Left":
                left = pts; l_ok = True
            else:
                right = pts; r_ok = True

    feat = np.concatenate([left.reshape(-1), right.reshape(-1)], axis=0).astype(np.float32)
    return feat, l_ok, r_ok

def normalize_seq(seq):
    seq = np.asarray(seq, dtype=np.float32)
    mu = seq.mean(axis=0, keepdims=True)
    std = seq.std(axis=0, keepdims=True) + 1e-6
    return (seq - mu) / std

def dtw_distance(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    T, D = a.shape
    S, _ = b.shape

    INF = 1e18
    dp = np.full((T + 1, S + 1), INF, dtype=np.float64)
    dp[0, 0] = 0.0

    for i in range(1, T + 1):
        for j in range(1, S + 1):
            cost = np.mean(np.abs(a[i - 1] - b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    return float(dp[T, S] / (T + S))

def start_video_writer(frame, ts):
    os.makedirs(RECORD_DIR, exist_ok=True)
    h, w = frame.shape[:2]
    temp_video = os.path.join(RECORD_DIR, f"temp_video_{ts}.mp4")
    temp_audio = os.path.join(RECORD_DIR, f"temp_audio_{ts}.wav")
    final_out  = os.path.join(RECORD_DIR, f"demo_with_audio_{ts}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_video, fourcc, VIDEO_FPS, (w, h))
    return writer, temp_video, temp_audio, final_out

# =========================
# MAIN
# =========================
def main():
    if not os.path.exists(TEMPLATES_JSON):
        raise FileNotFoundError(f"Missing {TEMPLATES_JSON}. Run enrollment first.")

    with open(TEMPLATES_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    templates_by_phrase = {}
    for phrase, seqs in data["templates"].items():
        templates_by_phrase[phrase] = [normalize_seq(np.asarray(s, dtype=np.float32)) for s in seqs]

    phrases = list(templates_by_phrase.keys())

    speaker = win32com.client.Dispatch("SAPI.SpVoice")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    buf = deque(maxlen=WINDOW)

    # detection gating
    armed = True
    gm_streak = 0
    last_spoken = 0.0
    last_match_time = 0.0
    last_label = None

    start_time = time.time()

    # recording
    recording = False
    writer = None
    audio_thread = None
    temp_video = temp_audio = final_out = None

    global record_audio_flag
    record_audio_flag = False

    print("[INFO] Multi-phrase real-time running.")
    print("[INFO] R=start/stop recording | Q=quit")
    print("[INFO] Phrases:", phrases)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            feat, l_ok, r_ok = extract_hands(frame, hands)
            hands_ok = (l_ok or r_ok) if REQUIRE_HAND else True
            buf.append(feat)

            warmup_left = max(0.0, WARMUP_SECONDS - (time.time() - start_time))
            overlay = f"RUN | warmup={warmup_left:.1f}s | L={int(l_ok)} R={int(r_ok)}"

            best_label = None
            best_dist = 1e9
            is_match = False

            if len(buf) == WINDOW and warmup_left <= 0 and hands_ok:
                seq = normalize_seq(np.stack(list(buf), axis=0))

                # find best phrase among all templates
                for phrase in phrases:
                    d = min(dtw_distance(seq, t) for t in templates_by_phrase[phrase])
                    if d < best_dist:
                        best_dist = d
                        best_label = phrase

                is_match = best_dist <= DTW_THRESHOLD
                now = time.time()

                if is_match:
                    last_match_time = now

                # re-arm after "no match" time
                if (now - last_match_time) > RESET_SECONDS:
                    armed = True
                    last_label = None
                    gm_streak = 0

                # streak logic to avoid early speaking
                if is_match and best_label == last_label:
                    gm_streak += 1
                elif is_match:
                    last_label = best_label
                    gm_streak = 1
                else:
                    gm_streak = 0
                    last_label = None

                overlay = f"{'MATCH' if is_match else 'NO'} | {best_label} | DTW={best_dist:.2f} thr={DTW_THRESHOLD:.2f} | streak={gm_streak}/{CONFIRM_FRAMES} | armed={int(armed)}"

                # speak only after stable confirmation
                if is_match and armed and gm_streak >= CONFIRM_FRAMES and (now - last_spoken) > COOLDOWN_SECONDS:
                    speaker.Speak(best_label)  # speaks the phrase text
                    last_spoken = now
                    armed = False
                    gm_streak = 0

            # video recording
            if recording and writer is not None:
                writer.write(frame)
                cv2.putText(frame, "REC", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            cv2.putText(frame, overlay, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            cv2.imshow("PHRASE DEMO (DTW Hands) - R=Record", frame)

            k = cv2.waitKey(1) & 0xFF
            if k in [ord('q'), ord('Q')]:
                break

            if k in [ord('r'), ord('R')]:
                if not recording:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    writer, temp_video, temp_audio, final_out = start_video_writer(frame, ts)

                    record_audio_flag = True
                    audio_thread = threading.Thread(target=record_audio_to_wav, args=(temp_audio,), daemon=True)
                    audio_thread.start()

                    recording = True
                    print("[REC] Started")
                else:
                    recording = False

                    if writer is not None:
                        writer.release()
                        writer = None

                    record_audio_flag = False
                    if audio_thread is not None:
                        audio_thread.join(timeout=2.0)

                    # merge using ffmpeg (must be installed)
                    try:
                        subprocess.run([
                            "ffmpeg", "-y",
                            "-i", temp_video,
                            "-i", temp_audio,
                            "-c:v", "copy",
                            "-c:a", "aac",
                            "-shortest",
                            final_out
                        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                        print(f"[REC] Saved with audio:\n{final_out}")
                    except Exception as e:
                        print("[REC] Could not merge audio+video. Make sure ffmpeg is installed and on PATH.")
                        print("Error:", e)

                    temp_video = temp_audio = final_out = None

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
