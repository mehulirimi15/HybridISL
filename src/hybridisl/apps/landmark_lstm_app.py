"""HybridISL application script.

Adapted from the research prototype for the public v1.0.0 release.
Paths are configurable through HYBRIDISL_* environment variables; see README.md.
"""
import os, glob, time, threading, queue
from collections import deque, Counter

import cv2
import numpy as np
import mediapipe as mp

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

import pythoncom
import win32com.client


# ===================== MODE =====================
UI_ONLY = True
# UI_ONLY = False  -> train ONCE if model file doesn't exist
# UI_ONLY = True   -> ALWAYS open camera directly (no training)


# ===================== CONFIG =====================
DATA_ROOT = os.environ.get("HYBRIDISL_DATA_ROOT", os.path.join(os.getcwd(), "data", "videos"))

MODEL_PATH = os.environ.get("HYBRIDISL_MODEL_PATH", os.path.join(os.getcwd(), "models", "model.pth"))

# Training (runs only if MODEL_PATH doesn't exist AND UI_ONLY=False)
MAX_FRAMES = 30
EPOCHS = 60
LR = 1e-3
BATCH_SIZE = 8

# Real-time stability
INFER_EVERY_N_FRAMES = 2
STABLE_COUNT = 7
CONF_THRESHOLD = 0.25          # relaxed threshold for small dataset
SPEAK_COOLDOWN = 0.8           # seconds


# ===================== DEVICE =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)


# ===================== LABEL PRETTIFIER =====================
def prettify_label(label: str) -> str:
    words = label.strip().split()
    words = ["I" if w.lower() == "i" else w.capitalize() for w in words]
    return " ".join(words)


# ===================== MEDIAPIPE HANDS =====================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

FEATURE_DIM = 21 * 3 * 2  # 2 hands * 21 landmarks * (x,y,z) = 126


def extract_hand_landmarks(frame_bgr):
    """
    Returns np.array shape [126] or None if no hands.
    Pads zeros if only 1 hand.
    Wrist-centers both hands to reduce camera drift.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None

    hands_list = res.multi_hand_landmarks[:2]
    feat = []
    for hlm in hands_list:
        for lm in hlm.landmark:
            feat.extend([lm.x, lm.y, lm.z])

    # pad if only one hand
    while len(feat) < FEATURE_DIM:
        feat.extend([0.0] * (FEATURE_DIM - len(feat)))

    feat = np.array(feat, dtype=np.float32)

    # wrist-centering
    w1 = feat[0:3].copy()
    feat[0:63] = feat[0:63] - np.tile(w1, 21)

    w2 = feat[63:66].copy()
    feat[63:126] = feat[63:126] - np.tile(w2, 21)

    return feat


# ===================== VIDEO -> SEQUENCE (TRAINING) =====================
def video_to_sequence(video_path, max_frames=MAX_FRAMES):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[WARN] cannot open:", video_path)
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    idxs = np.linspace(0, total - 1, max_frames).astype(int)

    seq = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, frame = cap.read()
        if not ret:
            continue

        feat = extract_hand_landmarks(frame)
        if feat is None:
            seq.append(np.zeros((FEATURE_DIM,), dtype=np.float32))
        else:
            seq.append(feat)

    cap.release()
    if len(seq) == 0:
        return None

    while len(seq) < max_frames:
        seq.append(seq[-1])

    return np.stack(seq[:max_frames], axis=0)  # [T,126]


# ===================== MODEL =====================
class LSTMLandmarkClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=FEATURE_DIM,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25
        )
        self.fc = nn.Sequential(
            nn.Linear(256 * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        h_last = torch.cat([h[-2], h[-1]], dim=1)  # [B,512]
        return self.fc(h_last)


# ===================== NON-BLOCKING TTS (WINDOWS SAPI) =====================
tts_q = queue.Queue()

def tts_worker():
    pythoncom.CoInitialize()  # <<< FIX for "CoInitialize has not been called"
    speaker = win32com.client.Dispatch("SAPI.SpVoice")
    while True:
        text = tts_q.get()
        if text is None:
            break
        try:
            speaker.Speak(text)
        except Exception as e:
            print("[TTS ERROR]", e)
        finally:
            tts_q.task_done()

threading.Thread(target=tts_worker, daemon=True).start()

_last_spoken_text = ""
_last_spoken_time = 0.0

def speak(text):
    """Speak only when label changes and cooldown passed."""
    global _last_spoken_text, _last_spoken_time
    now = time.time()
    if not text or not text.strip():
        return
    if text == _last_spoken_text:
        return
    if now - _last_spoken_time < SPEAK_COOLDOWN:
        return
    _last_spoken_text = text
    _last_spoken_time = now
    tts_q.put(text)


# ===================== TRAIN OR LOAD =====================
def load_or_train():
    # 1) Load if exists
    if os.path.exists(MODEL_PATH):
        print("Loading existing model:", MODEL_PATH)
        ckpt = torch.load(MODEL_PATH, map_location=device)
        labels = ckpt["labels"]  # idx->label(folder)
        model = LSTMLandmarkClassifier(num_classes=len(labels)).to(device)
        model.load_state_dict(ckpt["state"])
        model.eval()
        return model, labels

    # 2) UI-only: do NOT train
    if UI_ONLY:
        raise RuntimeError(
            f"Model not found at:\n{MODEL_PATH}\n\n"
            "Set UI_ONLY=False once, run to train & create the model file.\n"
            "Then set UI_ONLY=True again."
        )

    # 3) Train if not exists and UI_ONLY=False
    print("Building dataset from:", DATA_ROOT)
    exts = ("*.mp4", "*.avi", "*.mov", "*.mkv")

    X_list, y_list = [], []
    labels = {}
    label_to_idx = {}

    for folder in sorted(os.listdir(DATA_ROOT)):
        fpath = os.path.join(DATA_ROOT, folder)
        if not os.path.isdir(fpath):
            continue

        class_idx = len(label_to_idx)
        label_to_idx[folder] = class_idx
        labels[class_idx] = folder

        vids = []
        for ext in exts:
            vids.extend(glob.glob(os.path.join(fpath, ext)))

        if not vids:
            print("[WARN] no videos in:", fpath)
            continue

        print(f"Label '{folder}' (class {class_idx}) -> {len(vids)} videos")

        for vp in vids:
            seq = video_to_sequence(vp)
            if seq is None:
                continue
            X_list.append(seq)
            y_list.append(class_idx)

    if len(X_list) == 0:
        raise RuntimeError("No data loaded. Check DATA_ROOT and video formats.")

    X = np.stack(X_list, axis=0)  # [N,T,126]
    y = np.array(y_list, dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_val   = torch.tensor(X_val, dtype=torch.float32)
    y_val   = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

    model = LSTMLandmarkClassifier(num_classes=len(labels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_val = 0.0
    print("\nTraining (Landmarks + BiLSTM + Adam)...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_correct, tr_total = 0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

            tr_correct += (logits.argmax(1) == yb).sum().item()
            tr_total += yb.size(0)

        model.eval()
        va_correct, va_total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                va_correct += (logits.argmax(1) == yb).sum().item()
                va_total += yb.size(0)

        tr_acc = 100 * tr_correct / max(tr_total, 1)
        va_acc = 100 * va_correct / max(va_total, 1)
        print(f"Epoch {epoch:02d}/{EPOCHS} | train_acc={tr_acc:.1f}% | val_acc={va_acc:.1f}%")

        if va_acc > best_val:
            best_val = va_acc
            torch.save({"state": model.state_dict(), "labels": labels}, MODEL_PATH)

    print("\nSaved best model to:", MODEL_PATH)
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["labels"]


# ===================== REAL-TIME =====================
def realtime(model, labels):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    seq_buf = deque(maxlen=MAX_FRAMES)
    pred_hist = deque(maxlen=STABLE_COUNT)
    frame_counter = 0

    shown_text = "Show hands..."
    shown_conf = 0.0

    print("\nReal-time started. Press q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        feat = extract_hand_landmarks(frame)

        if feat is None:
            seq_buf.clear()
            pred_hist.clear()
            shown_text = "Show hands..."
            shown_conf = 0.0
        else:
            seq_buf.append(feat)
            frame_counter += 1

            if len(seq_buf) == MAX_FRAMES and frame_counter % INFER_EVERY_N_FRAMES == 0:
                x = torch.tensor(np.stack(seq_buf, axis=0), dtype=torch.float32).unsqueeze(0).to(device)

                with torch.no_grad():
                    logits = model(x)
                    probs = torch.softmax(logits, dim=1)
                    conf, idx = probs.max(dim=1)

                conf = float(conf.item())
                idx = int(idx.item())

                raw = labels.get(idx, f"class_{idx}")
                pretty = prettify_label(raw)

                if conf < CONF_THRESHOLD:
                    pred_hist.clear()
                    shown_text = "Signing..."
                    shown_conf = conf
                else:
                    pred_hist.append(pretty)

                    if len(pred_hist) == STABLE_COUNT:
                        maj, cnt = Counter(pred_hist).most_common(1)[0]
                        if cnt >= STABLE_COUNT - 1:
                            if maj != shown_text:
                                speak(maj)
                            shown_text = maj
                            shown_conf = conf

        display = shown_text if shown_text in ["Show hands...", "Signing..."] else f"{shown_text} ({shown_conf:.2f})"
        cv2.putText(frame, display, (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("ISL Real-time Demo (Landmarks + Audio)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ===================== MAIN =====================
if __name__ == "__main__":
    model, labels = load_or_train()
    realtime(model, labels)
