"""HybridISL application script.

Adapted from the research prototype for the public v1.0.0 release.
Paths are configurable through HYBRIDISL_* environment variables; see README.md.
"""
import os, json
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp

# =========================
# EDIT THESE PATHS
# =========================
OUT_DIR = os.environ.get("HYBRIDISL_OUTPUT_DIR", os.path.join(os.getcwd(), "data", "templates"))
WORD_DIR = os.environ.get("HYBRIDISL_WORD_DIR", os.path.join(os.getcwd(), "data", "words"))

OUT_JSON = os.path.join(OUT_DIR, "word_templates_dtw.json")

# =========================
# SETTINGS
# =========================
MAX_FRAMES = 32
MIN_HAND_FRAMES = 10
MAX_TEMPLATES_PER_WORD = 30
mp_hands = mp.solutions.hands


def extract_feat(frame, hands):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    left = np.zeros((21, 3), dtype=np.float32)
    right = np.zeros((21, 3), dtype=np.float32)
    has_hand = False

    if res.multi_hand_landmarks and res.multi_handedness:
        for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
            label = handed.classification[0].label
            pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            if label == "Left":
                left = pts
            else:
                right = pts
            has_hand = True

    feat = np.concatenate([left.reshape(-1), right.reshape(-1)], axis=0).astype(np.float32)
    return feat, has_hand


def resample_to_len(seq, out_len):
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) == out_len:
        return seq
    if len(seq) < 2:
        return np.repeat(seq, out_len, axis=0)
    idx = np.linspace(0, len(seq) - 1, out_len)
    idx0 = np.floor(idx).astype(int)
    idx1 = np.clip(idx0 + 1, 0, len(seq) - 1)
    w = (idx - idx0)[:, None].astype(np.float32)
    return (1 - w) * seq[idx0] + w * seq[idx1]


def normalize_seq(seq):
    seq = np.asarray(seq, dtype=np.float32)
    mu = seq.mean(axis=0, keepdims=True)
    std = seq.std(axis=0, keepdims=True) + 1e-6
    return (seq - mu) / std


def list_videos(folder):
    exts = (".mp4", ".mov", ".mkv", ".avi", ".wmv", ".m4v")
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)]
    files.sort()
    return files


def read_video_features(path, hands):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    feats = []
    hand_frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        f, has_hand = extract_feat(frame, hands)
        feats.append(f)
        if has_hand:
            hand_frames += 1
    cap.release()

    if hand_frames < MIN_HAND_FRAMES:
        return None

    feats = resample_to_len(feats, MAX_FRAMES)
    feats = normalize_seq(feats)
    return feats


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    words = [d for d in os.listdir(WORD_DIR) if os.path.isdir(os.path.join(WORD_DIR, d))]
    words.sort()
    print("[INFO] Word folders:", words)

    templates = {}

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:
        for w in words:
            wdir = os.path.join(WORD_DIR, w)
            vids = list_videos(wdir)[:MAX_TEMPLATES_PER_WORD]
            kept = []
            print(f"\n[WORD] {w} | videos={len(vids)}")
            for vp in vids:
                seq = read_video_features(vp, hands)
                if seq is None:
                    print("  [SKIP]", os.path.basename(vp))
                    continue
                kept.append(seq.tolist())
                print("  [OK]  ", os.path.basename(vp))
            if kept:
                templates[w.lower().strip()] = kept
                print(f"  [DONE] kept={len(kept)}")
            else:
                print("  [WARN] no usable samples for", w)

    out = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "max_frames": MAX_FRAMES,
        "feature_dim": 126,
        "words": sorted(list(templates.keys())),
        "templates": templates
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f)

    print("\n[OK] Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
