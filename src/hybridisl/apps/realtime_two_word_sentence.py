"""HybridISL application script.

Adapted from the research prototype for the public v1.0.0 release.
Paths are configurable through HYBRIDISL_* environment variables; see README.md.
"""
import os, json, time, subprocess
from collections import deque
from datetime import datetime
import threading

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
WORD_JSON = os.path.join(BASE_DIR, "word_templates_dtw.json")
RECORD_DIR = os.path.join(BASE_DIR, "recordings")
os.makedirs(RECORD_DIR, exist_ok=True)

# =========================
# DEMO TARGET
# =========================
WORD1 = "thank"
WORD2 = "you"
FINAL_SENTENCE = "thank you"

# =========================
# REALTIME SETTINGS (tuned for demo stability)
# =========================
MAX_FRAMES = 32
PRED_EVERY_N_FRAMES = 2

# Make it easier to detect than your strict version
DTW_THRESHOLD = 14.0          # higher = more permissive
CONFIRM_FRAMES = 5            # lower = faster confirmation

# Motion gate
MOTION_EPS = 0.012            # lower than your 0.030, otherwise nothing triggers
IDLE_FRAMES_TO_UNLOCK = 6     # must go idle to accept next word

# Hand visibility gate
HAND_RATIO_MIN = 0.40         # 40% frames should have a hand
REQUIRE_BOTH_HANDS = False

# =========================
# RECORDING (mic audio)
# =========================
AUDIO_SR = 16000
AUDIO_CHANNELS = 1

mp_hands = mp.solutions.hands


def normalize_seq(seq):
    seq = np.asarray(seq, dtype=np.float32)
    mu = seq.mean(axis=0, keepdims=True)
    std = seq.std(axis=0, keepdims=True) + 1e-6
    return (seq - mu) / std


def motion_energy(seq):
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) < 2:
        return 0.0
    dif = np.diff(seq, axis=0)
    return float(np.mean(np.abs(dif)))


def dtw_distance(a, b, band=8):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    n, _ = a.shape
    m, _ = b.shape
    INF = 1e18
    dp = np.full((n + 1, m + 1), INF, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j0 = max(1, i - band)
        j1 = min(m, i + band)
        ai = a[i - 1]
        for j in range(j0, j1 + 1):
            cost = float(np.linalg.norm(ai - b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / (n + m))


def best_word_match(seq_norm, bank):
    best_w, best_d = None, 1e18
    for w, temps in bank.items():
        dmin = 1e18
        for t in temps:
            d = dtw_distance(seq_norm, np.asarray(t, dtype=np.float32))
            if d < dmin:
                dmin = d
        if dmin < best_d:
            best_d = dmin
            best_w = w
    return best_w, best_d


def extract_feat(frame, hands):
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
    has_any_hand = (l_ok or r_ok)
    has_both = (l_ok and r_ok)
    return feat, has_any_hand, has_both, l_ok, r_ok


class MicRecorder:
    def __init__(self, sr=AUDIO_SR, channels=AUDIO_CHANNELS):
        self.sr = sr
        self.channels = channels
        self.frames = []
        self.stream = None
        self.lock = threading.Lock()
        self.running = False

    def _callback(self, indata, frames, time_info, status):
        with self.lock:
            if self.running:
                self.frames.append(indata.copy())

    def start(self):
        self.frames = []
        self.running = True
        self.stream = sd.InputStream(samplerate=self.sr, channels=self.channels, callback=self._callback)
        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.running = False
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def save_wav(self, path):
        with self.lock:
            if len(self.frames) == 0:
                empty = np.zeros((int(self.sr * 0.1), self.channels), dtype=np.float32)
                sf.write(path, empty, self.sr)
                return
            audio = np.concatenate(self.frames, axis=0)
        sf.write(path, audio, self.sr)


def mux_av(video_path, wav_path, out_path):
    cmd = ["ffmpeg", "-y", "-i", video_path, "-i", wav_path, "-c:v", "copy", "-c:a", "aac", "-shortest", out_path]
    subprocess.run(cmd, check=False)


def main():
    if not os.path.exists(WORD_JSON):
        raise FileNotFoundError(f"Missing {WORD_JSON}. Run 01_build_word_templates.py first.")

    with open(WORD_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    bank = {k.lower(): v for k, v in data["templates"].items()}
    words = sorted(list(bank.keys()))

    if WORD1 not in bank or WORD2 not in bank:
        raise RuntimeError(f"Your templates must contain folders '{WORD1}' and '{WORD2}'. Found: {words}")

    print("[INFO] Loaded words:", words)
    print("[INFO] DEMO flow: detect THANK -> detect YOU -> speak 'thank you'")
    print("[INFO] Controls: A=ARM/reset | R=record | Q=quit")
    print("[TIP] Click the video window before pressing keys.")

    speaker = win32com.client.Dispatch("SAPI.SpVoice")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    buf = deque(maxlen=MAX_FRAMES)
    hand_hist = deque(maxlen=MAX_FRAMES)
    both_hist = deque(maxlen=MAX_FRAMES)

    # Demo state
    armed = False
    expected = WORD1  # start expecting THANK
    collected = []

    # Debounce lock: after we accept a word, we wait for idle before accepting next
    locked = False
    idle_count = 0

    # stability
    streak_label = None
    streak_count = 0

    # Recording
    recording = False
    writer = None
    rec_video_tmp = None
    rec_audio_wav = None
    rec_final_mp4 = None
    mic = MicRecorder()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        frame_count = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            feat, has_hand, has_both, l_ok, r_ok = extract_feat(frame, hands)
            buf.append(feat)
            hand_hist.append(1 if has_hand else 0)
            both_hist.append(1 if has_both else 0)

            overlay = f"{'ARMED' if armed else 'DISARMED'} | expect={expected.upper()} | collected={' '.join(collected) if collected else '-'}"

            if len(buf) == MAX_FRAMES and armed:
                frame_count += 1
                if frame_count % PRED_EVERY_N_FRAMES == 0:
                    raw_seq = np.stack(list(buf), axis=0).astype(np.float32)
                    E = motion_energy(raw_seq)

                    hand_ratio = float(np.mean(hand_hist)) if len(hand_hist) else 0.0
                    both_ratio = float(np.mean(both_hist)) if len(both_hist) else 0.0
                    hands_ok = (hand_ratio >= HAND_RATIO_MIN) and (both_ratio >= HAND_RATIO_MIN if REQUIRE_BOTH_HANDS else True)

                    # Unlock logic: must go idle after a word is accepted
                    if E <= MOTION_EPS:
                        idle_count += 1
                        if idle_count >= IDLE_FRAMES_TO_UNLOCK:
                            locked = False
                    else:
                        idle_count = 0

                    if not hands_ok:
                        overlay = f"{overlay} | NO HANDS (ratio={hand_ratio:.2f}) | E={E:.3f} | lock={int(locked)}"
                    elif locked:
                        overlay = f"{overlay} | WAIT IDLE ({idle_count}/{IDLE_FRAMES_TO_UNLOCK}) | E={E:.3f}"
                    else:
                        seq_norm = normalize_seq(raw_seq)

                        # Only compare against the EXPECTED word (this makes the demo reliable)
                        # We still compute DTW to all templates of expected word and take min
                        best_d = 1e18
                        for t in bank[expected]:
                            d = dtw_distance(seq_norm, np.asarray(t, dtype=np.float32))
                            if d < best_d:
                                best_d = d

                        is_match = (best_d < DTW_THRESHOLD) and (E > MOTION_EPS)

                        if is_match:
                            # stability confirm
                            if streak_label == expected:
                                streak_count += 1
                            else:
                                streak_label = expected
                                streak_count = 1

                            overlay = f"{overlay} | MATCH {expected} DTW={best_d:.2f} thr={DTW_THRESHOLD:.2f} streak={streak_count}/{CONFIRM_FRAMES} E={E:.3f}"

                            if streak_count >= CONFIRM_FRAMES:
                                collected.append(expected)
                                print("[WORD]", expected, "->", collected)

                                # Lock until idle
                                locked = True
                                idle_count = 0
                                streak_label = None
                                streak_count = 0

                                # Advance expected word
                                if expected == WORD1:
                                    expected = WORD2
                                else:
                                    # We got THANK then YOU -> speak once and reset
                                    print("[SENTENCE]", FINAL_SENTENCE)
                                    speaker.Speak(FINAL_SENTENCE)
                                    collected = []
                                    expected = WORD1
                        else:
                            streak_label = None
                            streak_count = 0
                            overlay = f"{overlay} | NO MATCH DTW={best_d:.2f} thr={DTW_THRESHOLD:.2f} E={E:.3f}"

            # UI text
            cv2.putText(frame, overlay, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
            cv2.putText(frame, f"L={int(l_ok)} R={int(r_ok)} | R=Record A=Arm Q=Quit", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 0), 2)

            if recording:
                cv2.putText(frame, "REC", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("DEMO: THANK -> YOU -> Speak", frame)

            if recording and writer is not None:
                writer.write(frame)

            k = cv2.waitKey(1) & 0xFF

            if k in [ord('q'), ord('Q')]:
                break

            if k in [ord('a'), ord('A')]:
                armed = True
                expected = WORD1
                collected = []
                locked = False
                idle_count = 0
                streak_label = None
                streak_count = 0
                buf.clear()
                hand_hist.clear()
                both_hist.clear()
                print("[INFO] ARMED & RESET. Start signing THANK now (then pause).")

            if k in [ord('r'), ord('R')]:
                if not recording:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    rec_video_tmp = os.path.join(RECORD_DIR, f"demo_{ts}_video.mp4")
                    rec_audio_wav = os.path.join(RECORD_DIR, f"demo_{ts}_mic.wav")
                    rec_final_mp4 = os.path.join(RECORD_DIR, f"demo_{ts}_FINAL.mp4")

                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(rec_video_tmp, fourcc, 20, (w, h))

                    mic.start()
                    recording = True
                    print("[REC] Started:", rec_final_mp4)
                else:
                    recording = False
                    if writer is not None:
                        writer.release()
                        writer = None
                    mic.stop()
                    mic.save_wav(rec_audio_wav)
                    mux_av(rec_video_tmp, rec_audio_wav, rec_final_mp4)
                    print("[REC] Stopped. Saved:", rec_final_mp4)
                    print("      If FINAL has no audio, confirm ffmpeg is installed: ffmpeg -version")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
