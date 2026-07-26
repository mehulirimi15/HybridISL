"""HybridISL application script.

Adapted from the research prototype for the public v1.0.0 release.
Paths are configurable through HYBRIDISL_* environment variables; see README.md.
"""
import os, json, time
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp

# =========================
# PATHS
# =========================
BASE_DIR = os.environ.get("HYBRIDISL_BASE_DIR", os.getcwd())
OUT_JSON = os.path.join(BASE_DIR, "phrase_templates_dtw.json")

# =========================
# PHRASES (edit here if you want)
# =========================
PHRASES = [
    "good morning",
    "good night",
    "thank you",
    "how are you"
]

# =========================
# SETTINGS
# =========================
SAMPLES_PER_PHRASE = 5
SAMPLE_SECONDS = 1.2
FPS_ASSUMED = 20
MIN_FRAMES_WITH_HANDS = 8

mp_hands = mp.solutions.hands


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


def main():
    os.makedirs(BASE_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    templates = {p: [] for p in PHRASES}
    current_idx = 0
    current_phrase = PHRASES[current_idx]

    print("\n[INFO] MULTI-PHRASE ENROLLMENT")
    print("[INFO] Press 1/2/3/4 to select phrase.")
    print("[INFO] Press R to record ONE sample (~1.2s).")
    print("[INFO] Need", SAMPLES_PER_PHRASE, "samples per phrase.")
    print("[INFO] Press Q to quit.\n")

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

            _, l_ok, r_ok = extract_hands(frame, hands)

            # progress display
            counts = [len(templates[p]) for p in PHRASES]
            progress = " | ".join([f"{i+1}:{PHRASES[i]}={counts[i]}/{SAMPLES_PER_PHRASE}" for i in range(len(PHRASES))])

            overlay = f"Selected: {current_phrase} | L={int(l_ok)} R={int(r_ok)} | (1-4 select) R=record Q=quit"
            cv2.putText(frame, overlay, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(frame, progress, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 0), 2)
            cv2.imshow("ENROLL PHRASES (R=Record)", frame)

            k = cv2.waitKey(1) & 0xFF

            if k in [ord('q'), ord('Q')]:
                break

            # Select phrase 1..4
            if k in [ord('1'), ord('2'), ord('3'), ord('4')]:
                idx = int(chr(k)) - 1
                if idx < len(PHRASES):
                    current_idx = idx
                    current_phrase = PHRASES[current_idx]
                    print(f"[SELECT] {current_phrase}")

            # Record sample
            if k in [ord('r'), ord('R')]:
                if len(templates[current_phrase]) >= SAMPLES_PER_PHRASE:
                    print(f"[INFO] Already have {SAMPLES_PER_PHRASE} samples for: {current_phrase}")
                    continue

                print(f"[INFO] Recording '{current_phrase}' sample {len(templates[current_phrase])+1}/{SAMPLES_PER_PHRASE} in 0.5s...")
                time.sleep(0.5)

                frames_to_capture = int(SAMPLE_SECONDS * FPS_ASSUMED)
                seq = []
                hands_frames = 0

                for _ in range(frames_to_capture):
                    ret2, fr = cap.read()
                    if not ret2:
                        continue
                    fr = cv2.flip(fr, 1)

                    f, l2, r2 = extract_hands(fr, hands)
                    seq.append(f)
                    if (l2 or r2):
                        hands_frames += 1

                    cv2.putText(fr, f"RECORDING: {current_phrase}", (20, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.putText(fr, f"L={int(l2)} R={int(r2)}", (20, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow("ENROLL PHRASES (R=Record)", fr)
                    cv2.waitKey(1)

                if hands_frames < MIN_FRAMES_WITH_HANDS:
                    print("[WARN] Hands not detected enough. Keep hands fully visible and redo.")
                    continue

                seq = normalize_seq(seq)
                templates[current_phrase].append(seq.tolist())
                print(f"[OK] Saved: {current_phrase} ({len(templates[current_phrase])}/{SAMPLES_PER_PHRASE})")

                # auto-finish if all completed
                if all(len(templates[p]) >= SAMPLES_PER_PHRASE for p in PHRASES):
                    print("[OK] All phrases enrolled.")
                    break

    cap.release()
    cv2.destroyAllWindows()

    out = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "phrases": PHRASES,
        "samples_per_phrase": SAMPLES_PER_PHRASE,
        "sample_seconds": SAMPLE_SECONDS,
        "templates": templates
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f)

    print(f"\n[OK] Saved all templates to:\n{OUT_JSON}")


if __name__ == "__main__":
    main()
