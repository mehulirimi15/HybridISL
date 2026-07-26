"""HybridISL application script.

Adapted from the research prototype for the public v1.0.0 release.
Paths are configurable through HYBRIDISL_* environment variables; see README.md.
"""
import os
import glob
import time
import threading
import queue
from collections import deque, Counter

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from torchvision import models, transforms

import mediapipe as mp
import pyttsx3


# ============================ CONFIG ============================
DATA_ROOT = os.environ.get("HYBRIDISL_DATA_ROOT", os.path.join(os.getcwd(), "data", "videos"))
MODEL_PATH = os.environ.get("HYBRIDISL_MODEL_PATH", os.path.join(os.getcwd(), "models", "model.pth"))

# Video sampling
MAX_FRAMES = 16

# Training
EPOCHS = 35
LR = 3e-4
BATCH_SIZE = 4

# Real-time stability
INFER_EVERY_N_FRAMES = 2
STABLE_COUNT = 4
CONF_THRESHOLD = 0.35          # LOWER to reduce “low confidence”
SPEAK_COOLDOWN = 0.9

# Hands requirement
MIN_HAND_FRAMES_TRAIN = 10     # training: require hands in most frames
MIN_HAND_FRAMES_RT = 10        # runtime: require hands in most frames
PADDING = 30

# Motion gating (reduce random triggers)
MOTION_THRESH = 0.5            # LOWER makes it easier to accept gestures

# Debug UI overlay
SHOW_DEBUG = True              # shows bbox, top-3 preds, hand frames count


# ============================ DEVICE ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ============================ PRETTIFY ============================
def prettify_label(label: str) -> str:
    words = label.strip().split()
    out = []
    for w in words:
        if w.lower() == "i":
            out.append("I")
        else:
            out.append(w.capitalize())
    return " ".join(out)


# ============================ MEDIAPIPE HANDS ============================
mp_hands = mp.solutions.hands
hand_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def crop_hands(frame_bgr, padding=PADDING):
    """
    Returns (crop, found, bbox).
    bbox = (x1,y1,x2,y2) in original frame coords if found.
    """
    h, w, _ = frame_bgr.shape
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = hand_detector.process(rgb)

    if not res.multi_hand_landmarks:
        return None, False, None

    xs, ys = [], []
    for hand in res.multi_hand_landmarks:
        for lm in hand.landmark:
            xs.append(int(lm.x * w))
            ys.append(int(lm.y * h))

    x1 = max(min(xs) - padding, 0)
    x2 = min(max(xs) + padding, w)
    y1 = max(min(ys) - padding, 0)
    y2 = min(max(ys) + padding, h)

    if x2 <= x1 or y2 <= y1:
        return None, False, None

    crop = frame_bgr[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return None, False, None

    return crop, True, (x1, y1, x2, y2)


# ============================ RESNET FEATURE EXTRACTOR ============================
print("Loading ResNet18 backbone...")
try:
    base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
except Exception:
    base = models.resnet18(pretrained=True)

feature_extractor = nn.Sequential(*list(base.children())[:-1]).to(device)
feature_extractor.eval()
for p in feature_extractor.parameters():
    p.requires_grad = False

img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


@torch.no_grad()
def frame_to_feature_hand_only(frame_bgr):
    """
    HAND-ONLY features: if no hands -> returns None.
    This keeps training and runtime consistent.
    """
    crop, found, bbox = crop_hands(frame_bgr)
    if not found:
        return None, False, None

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    x = img_transform(pil).unsqueeze(0).to(device)
    feat = feature_extractor(x).view(512).cpu()
    return feat, True, bbox


def sample_frame_indices(frame_count, max_frames=MAX_FRAMES):
    if frame_count <= max_frames:
        return list(range(frame_count))
    return np.linspace(0, frame_count - 1, max_frames).astype(int).tolist()


def video_to_seq_hand_only(video_path):
    """
    Build a [T,512] sequence using ONLY hand-cropped frames.
    If not enough hand frames are found -> return None (skip that video).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[WARN] cannot open:", video_path)
        return None

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        print("[WARN] zero frames:", video_path)
        return None

    idxs = sample_frame_indices(frame_count, MAX_FRAMES)

    feats = []
    hand_frames = 0

    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, frame = cap.read()
        if not ret:
            continue

        feat, found, _ = frame_to_feature_hand_only(frame)
        if found and feat is not None:
            feats.append(feat)
            hand_frames += 1

    cap.release()

    if hand_frames < MIN_HAND_FRAMES_TRAIN:
        # Too few usable hand frames -> skip this video
        return None

    # If we have fewer than MAX_FRAMES (because some frames missed), pad by repeating last
    while len(feats) < MAX_FRAMES:
        feats.append(feats[-1])

    return torch.stack(feats[:MAX_FRAMES], dim=0)  # [T,512]


# ============================ LSTM MODEL ============================
class LSTMClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.lstm = nn.LSTM(512, 256, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)          # h: [2,B,256]
        h = torch.cat((h[-2], h[-1]), 1)  # [B,512]
        return self.fc(h)


# ============================ TTS (NON-BLOCKING) ============================
tts_q = queue.Queue()

def tts_worker():
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)
    engine.setProperty("volume", 1.0)
    while True:
        text = tts_q.get()
        if text is None:
            break
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("[TTS ERROR]", e)
        finally:
            tts_q.task_done()

threading.Thread(target=tts_worker, daemon=True).start()

_last_spoken = ""
_last_spoken_time = 0.0

def speak(text: str):
    global _last_spoken, _last_spoken_time
    now = time.time()
    if not text:
        return
    if text == _last_spoken:
        return
    if now - _last_spoken_time < SPEAK_COOLDOWN:
        return
    _last_spoken = text
    _last_spoken_time = now
    tts_q.put(text)


# ============================ TRAIN OR LOAD ============================
def build_dataset():
    if not os.path.isdir(DATA_ROOT):
        raise RuntimeError(f"DATA_ROOT not found: {DATA_ROOT}")

    exts = ("*.mp4", "*.avi", "*.mov", "*.mkv")
    X_list, y_list = [], []
    labels = {}         # idx->label

    folders = [d for d in sorted(os.listdir(DATA_ROOT))
               if os.path.isdir(os.path.join(DATA_ROOT, d))]
    if not folders:
        raise RuntimeError(f"No label folders found inside: {DATA_ROOT}")

    print("\nBuilding dataset (HAND-ONLY) from:", DATA_ROOT)

    label_to_idx = {}
    for folder in folders:
        label_to_idx[folder] = len(label_to_idx)
        labels[label_to_idx[folder]] = folder

    for folder in folders:
        fpath = os.path.join(DATA_ROOT, folder)
        cls = label_to_idx[folder]

        video_files = []
        for ext in exts:
            video_files.extend(glob.glob(os.path.join(fpath, ext)))

        kept = 0
        for vp in video_files:
            seq = video_to_seq_hand_only(vp)
            if seq is None:
                continue
            X_list.append(seq)
            y_list.append(cls)
            kept += 1

        print(f"  Label '{folder}' -> total {len(video_files)} videos, kept {kept} (hand-frames OK)")

    if not X_list:
        raise RuntimeError("No videos usable after hand-only filtering. (Hands not detected in videos)")

    X = torch.stack(X_list, dim=0)  # [N,T,512]
    y = torch.tensor(y_list, dtype=torch.long)
    return X, y, labels


def load_or_train():
    if os.path.exists(MODEL_PATH):
        print("\nLoading existing model:", MODEL_PATH)
        ckpt = torch.load(MODEL_PATH, map_location=device)
        labels = ckpt["labels"]
        model = LSTMClassifier(len(labels)).to(device)
        model.load_state_dict(ckpt["state"])
        model.eval()
        return model, labels

    X, y, labels = build_dataset()

    stratify = y if len(set(y.tolist())) > 1 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify
    )

    train_loader = DataLoader(TensorDataset(X_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val),
                            batch_size=BATCH_SIZE, shuffle=False)

    model = LSTMClassifier(len(labels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()

    print("\nTraining (Adam)...")
    best_val = -1.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_correct, tr_total, tr_loss = 0, 0, 0.0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

            tr_loss += loss.item() * xb.size(0)
            tr_correct += (logits.argmax(1) == yb).sum().item()
            tr_total += yb.size(0)

        model.eval()
        va_correct, va_total, va_loss = 0, 0, 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = crit(logits, yb)
                va_loss += loss.item() * xb.size(0)
                va_correct += (logits.argmax(1) == yb).sum().item()
                va_total += yb.size(0)

        tr_acc = 100 * tr_correct / max(tr_total, 1)
        va_acc = 100 * va_correct / max(va_total, 1)
        print(f"Epoch {epoch:02d}/{EPOCHS} | train_acc={tr_acc:.1f}% | val_acc={va_acc:.1f}%")

        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    print("\nSaving model to:", MODEL_PATH)
    torch.save({"state": best_state, "labels": labels}, MODEL_PATH)
    model.load_state_dict(best_state)
    model.eval()
    return model, labels


# ============================ MOTION SCORE ============================
def avg_motion(feat_buffer):
    if len(feat_buffer) < 2:
        return 0.0
    diffs = []
    for i in range(1, len(feat_buffer)):
        diffs.append((feat_buffer[i] - feat_buffer[i-1]).abs().mean().item() * 255.0)
    return float(np.mean(diffs))


# ============================ REALTIME ============================
def realtime(model, labels):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam (camera 0).")

    feat_buffer = deque(maxlen=MAX_FRAMES)
    hand_buffer = deque(maxlen=MAX_FRAMES)
    pred_hist = deque(maxlen=STABLE_COUNT)

    shown_text = "Show hands..."
    shown_conf = 0.0
    frame_counter = 0
    last_bbox = None
    top3_text = ""

    print("\nReal-time started. Press q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        feat, hand_found, bbox = frame_to_feature_hand_only(frame)

        if feat is None:
            feat_buffer.clear()
            hand_buffer.clear()
            pred_hist.clear()
            shown_text = "Show hands..."
            shown_conf = 0.0
            top3_text = ""
            last_bbox = None
        else:
            feat_buffer.append(feat)
            hand_buffer.append(hand_found)
            frame_counter += 1
            last_bbox = bbox

            if len(feat_buffer) == MAX_FRAMES and frame_counter % INFER_EVERY_N_FRAMES == 0:
                if sum(hand_buffer) < MIN_HAND_FRAMES_RT:
                    pred_hist.clear()
                    shown_text = "Show hands clearly..."
                    shown_conf = 0.0
                else:
                    m = avg_motion(feat_buffer)
                    if m < MOTION_THRESH:
                        pred_hist.clear()
                        shown_text = "Signing..."
                        shown_conf = 0.0
                    else:
                        seq = torch.stack(list(feat_buffer), dim=0).unsqueeze(0).to(device)
                        with torch.no_grad():
                            probs = torch.softmax(model(seq), dim=1)[0].detach().cpu().numpy()

                        idx = int(np.argmax(probs))
                        conf = float(probs[idx])

                        # top-3 debug
                        top3 = np.argsort(-probs)[:3]
                        if SHOW_DEBUG:
                            top3_text = " | ".join(
                                [f"{prettify_label(labels[i])}:{probs[i]:.2f}" for i in top3]
                            )

                        label_pretty = prettify_label(labels[idx])

                        if conf < CONF_THRESHOLD:
                            pred_hist.clear()
                            shown_text = "Unknown / Low confidence"
                            shown_conf = conf
                        else:
                            pred_hist.append(label_pretty)
                            if len(pred_hist) == STABLE_COUNT:
                                maj_label, maj_count = Counter(pred_hist).most_common(1)[0]
                                if maj_count >= STABLE_COUNT - 1:
                                    if maj_label != shown_text:
                                        speak(maj_label)
                                    shown_text = maj_label
                                    shown_conf = conf

        # draw bbox
        if SHOW_DEBUG and last_bbox is not None:
            x1, y1, x2, y2 = last_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # overlay main text
        if "Unknown" in shown_text or "Show hands" in shown_text or "Signing" in shown_text:
            overlay = shown_text
        else:
            overlay = f"{shown_text} ({shown_conf:.2f})"
        cv2.putText(frame, overlay, (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # overlay debug line
        if SHOW_DEBUG and top3_text:
            cv2.putText(frame, top3_text, (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

        cv2.imshow("ISL ResNet+LSTM Demo (Hand-only)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ============================ MAIN ============================
if __name__ == "__main__":
    # IMPORTANT: Delete isl_lstm_model.pth once to retrain with fixed HAND-ONLY pipeline
    model, labels = load_or_train()
    realtime(model, labels)
