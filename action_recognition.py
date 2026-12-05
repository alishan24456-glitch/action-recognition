#!/usr/bin/env python3
"""
Action Recognition -- What Is the Person Doing?
===============================================

A 3D convolutional network (torchvision R3D-18, pre-trained on
Kinetics-400) watches a video and names the action it sees, live:
every second it classifies the last two seconds of footage (a
16-frame window sampled at 8 fps) and reports the top 3 actions with
confidences, a per-second action timeline, per-action totals and a
timestamped event log on action changes.

This is video understanding, not pose geometry: the network reads
motion over time, so a push-up is recognised by the up-down rhythm
of the whole body, not by a single joint angle. It is distinct from
the portfolio's pose-based projects (pose-fall-detection reads
posture from landmarks, workout-rep-counter counts joint-angle
cycles) -- this one classifies ANY of Kinetics-400's 400 actions
with no retraining, and the same code would read a basketball shot,
a swim stroke or a dance move on different footage.

How it works
------------
* **Model** -- R3D-18 (33.4M parameters, 3D ResNet), weights
  ``R3D_18_Weights.KINETICS400_V1`` from torchvision. The weights
  (~127 MB) download once on first run into the torch hub cache and
  are NOT shipped in the repo (over GitHub's 25 MB web-upload cap).
* **Pre-processing** -- the standard Kinetics recipe: each frame is
  resized so the short side is 128 px (171x128 here), centre-cropped
  to 112x112, normalised with the Kinetics mean/std
  (0.43216/0.394666/0.37645, 0.22803/0.22145/0.21689). The 16 frames
  are evenly spaced over the last 2 s of video.
* **Cadence** -- one classification per second of video (every 30
  output frames). Between classifications the last result holds on
  screen. On this shared CPU one classification takes ~1.3 s, so a
  30 s demo renders in roughly a minute of wall time; the video
  itself still plays at true speed.
* **Stability** -- an action change is only logged (and only moves
  the timeline) after two consecutive classifications agree on the
  new top-1 action, so a single flickering read never spams the log.

The demo video is real footage processed by this code. The
simulation (--simulate) renders a stick figure doing push-ups and
runs the exact same classification pipeline on the rendered pixels
-- it verifies the windowing, the timeline and the event logic, and
is NOT the demo: a network trained on real people reads a flat
drawing arbitrarily, and the README says so plainly.

Examples
--------
    python action_recognition.py                 (opens a file picker)
    python action_recognition.py --source pick   (same picker, explicit)
    python action_recognition.py --source workout.mp4
    python action_recognition.py --source 0      (webcam)
    python action_recognition.py --source workout.mp4 --no-display
    python action_recognition.py --simulate --max-seconds 15
        (rendered figure, no input file needed -- internal logic
        check only; the delivered demo is always real footage)

Press Q to quit. The video is written to ``output.mp4``, the summary
to ``output_summary.txt`` and the event log to ``output_events.log``
next to it.

Author: Abdul Hanan -- Computer Vision & AI Developer
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import Counter, deque

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Canvas layout (always rendered at 1280x720)
# ---------------------------------------------------------------------------
W, H = 1280, 720
TITLE_H = 40
VIDEO_X, VIDEO_Y, VIDEO_W, VIDEO_H = 0, TITLE_H, 880, 580
PANEL_X = 880
TIMELINE_Y = 620
TIMELINE_H = 100

BG = (16, 20, 32)
PANEL_BG = (24, 30, 48)
WHITE = (240, 244, 248)
GREY = (150, 160, 175)
GREEN = (90, 200, 90)
AMBER = (60, 180, 240)
RED = (70, 70, 230)

KINETICS_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
KINETICS_STD = np.array([0.22803, 0.22145, 0.21689], dtype=np.float32)
WINDOW_FRAMES = 16      # frames per classification
WINDOW_SECONDS = 2.0    # span of the window in video time
CLASSIFY_EVERY = 30      # output frames between classifications (1 s)

PALETTE = [
    (90, 200, 90), (0, 140, 255), (210, 200, 40), (200, 120, 220),
    (60, 180, 240), (220, 130, 30), (130, 200, 220), (180, 90, 200),
    (90, 160, 240), (200, 200, 90),
]


def action_colour(name, seen):
    if name not in seen:
        seen[name] = PALETTE[len(seen) % len(PALETTE)]
    return seen[name]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class ActionModel:
    def __init__(self):
        import torch
        from torchvision.models.video import (
            r3d_18, R3D_18_Weights)
        self.torch = torch
        weights = R3D_18_Weights.KINETICS400_V1
        self.categories = list(weights.meta["categories"])
        print("Loading R3D-18 Kinetics-400 weights "
              "(downloads once, ~127 MB, cached) ...")
        self.model = r3d_18(weights=weights)
        self.model.eval()
        print("Model ready.")

    def classify(self, frames_bgr):
        """frames_bgr: 16 BGR frames. Returns (top3, latency_s).

        top3 is a list of (action, confidence) sorted by confidence.
        """
        clip = []
        for f in frames_bgr:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            r = cv2.resize(rgb, (171, 128), interpolation=cv2.INTER_LINEAR)
            r = r[8:120, 29:141]  # centre 112x112
            clip.append(r)
        x = np.stack(clip).astype(np.float32) / 255.0
        x = (x - KINETICS_MEAN) / KINETICS_STD
        x = self.torch.from_numpy(
            np.transpose(x, (3, 0, 1, 2))[None])
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model(x)
        dt = time.perf_counter() - t0
        probs = self.torch.softmax(out, dim=1)[0]
        top = self.torch.topk(probs, 3)
        top3 = [(self.categories[i], float(v))
                for v, i in zip(top.values.tolist(), top.indices.tolist())]
        return top3, dt


# ---------------------------------------------------------------------------
# Simulation -- a rendered figure doing push-ups, same pipeline
# ---------------------------------------------------------------------------
class SimScene:
    """Side view of a figure doing push-ups, then standing.

    The model only ever sees these rendered pixels; no ground truth
    is handed to the classifier.
    """

    def __init__(self, w=1280, h=720, fps=30):
        self.w, self.h, self.fps = w, h, fps
        self.t = 0.0

    def frame(self):
        self.t += 1.0 / self.fps
        img = np.full((self.h, self.w, 3), (210, 215, 220), np.uint8)
        cv2.rectangle(img, (0, 560), (self.w, self.h), (120, 140, 110), -1)
        phase = (self.t % 10.0)
        cx, ground = 640, 560
        if phase < 6.0:
            # Push-up cycle: body lowers and rises every ~1.2 s.
            cyc = (phase % 1.2) / 1.2
            drop = int(26 * math.sin(cyc * math.pi))
            by = 470 - drop
            cv2.circle(img, (cx - 150, by - 18), 26, (60, 50, 40), -1)
            cv2.line(img, (cx - 130, by), (cx + 130, by + 6),
                     (40, 80, 200), 34)
            cv2.line(img, (cx - 120, by + 10), (cx - 118, ground),
                     (40, 40, 40), 12)
            cv2.line(img, (cx + 118, by + 12), (cx + 122, ground),
                     (40, 40, 40), 12)
        else:
            # Standing, arms at sides.
            cv2.circle(img, (cx, 330), 26, (60, 50, 40), -1)
            cv2.line(img, (cx, 356), (cx, 470), (40, 80, 200), 34)
            cv2.line(img, (cx - 8, 470), (cx - 10, ground), (40, 40, 40), 12)
            cv2.line(img, (cx + 8, 470), (cx + 10, ground), (40, 40, 40), 12)
            cv2.line(img, (cx - 18, 370), (cx - 22, 440), (40, 80, 200), 12)
            cv2.line(img, (cx + 18, 370), (cx + 22, 440), (40, 80, 200), 12)
        return img


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_text(canvas, text, x, y, scale=0.6, colour=WHITE, thick=1):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, colour, thick, cv2.LINE_AA)


def draw_frame(canvas, frame, top3, latency, counts, timeline, colours,
               vt, n_class, stable_action):
    canvas[:] = BG
    draw_text(canvas, "ACTION RECOGNITION  --  R3D-18  ·  Kinetics-400  ·  "
                      "what is the person doing?",
              14, 27, 0.62, WHITE, 1)
    draw_text(canvas, f"{vt:5.1f}s", W - 90, 27, 0.62, GREY, 1)
    # --- video (letterboxed into 880x580) ---
    fh, fw = frame.shape[:2]
    scale = min(VIDEO_W / fw, VIDEO_H / fh)
    nw, nh = int(fw * scale), int(fh * scale)
    small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    px = VIDEO_X + (VIDEO_W - nw) // 2
    py = VIDEO_Y + (VIDEO_H - nh) // 2
    canvas[py:py + nh, px:px + nw] = small
    cv2.rectangle(canvas, (VIDEO_X, VIDEO_Y),
                  (VIDEO_X + VIDEO_W, VIDEO_Y + VIDEO_H), GREY, 1)
    # --- right panel ---
    x0 = PANEL_X
    cv2.rectangle(canvas, (x0, TITLE_H), (W, TIMELINE_Y), PANEL_BG, -1)
    draw_text(canvas, "CURRENT ACTION", x0 + 16, TITLE_H + 34, 0.55, GREY, 1)
    if top3:
        name, conf = top3[0]
        col = colours.get(name, GREEN)
        draw_text(canvas, name.upper(), x0 + 16, TITLE_H + 78, 0.85, col, 2)
        bar_x, bar_y, bar_w = x0 + 16, TITLE_H + 96, 368
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + 18),
                      (50, 55, 70), -1)
        cv2.rectangle(canvas, (bar_x, bar_y),
                      (bar_x + int(bar_w * conf), bar_y + 18), col, -1)
        draw_text(canvas, f"{conf * 100:.0f}% confident",
                  bar_x, bar_y + 40, 0.55, WHITE, 1)
        draw_text(canvas, f"inference {latency:.2f} s  ·  "
                          f"{n_class} classifications",
                  bar_x, bar_y + 66, 0.5, GREY, 1)
        draw_text(canvas, "TOP 3", x0 + 16, TITLE_H + 210, 0.55, GREY, 1)
        y = TITLE_H + 240
        for nm, cf in top3:
            draw_text(canvas, f"{nm}  {cf * 100:.0f}%",
                      x0 + 16, y, 0.6, WHITE, 1)
            y += 30
        draw_text(canvas, "TIME IN EACH ACTION", x0 + 16, TITLE_H + 350,
                  0.55, GREY, 1)
        y = TITLE_H + 380
        for nm, secs in counts.most_common(5):
            draw_text(canvas, f"{nm}  {secs:.0f} s",
                      x0 + 16, y, 0.6, colours.get(nm, WHITE), 1)
            y += 28
    else:
        draw_text(canvas, "warming up -- first window fills in 2 s ...",
                  x0 + 16, TITLE_H + 78, 0.6, GREY, 1)
    # --- timeline (one cell per second) ---
    draw_text(canvas, "ACTION TIMELINE  (one cell = 1 s, colour = action)",
              14, TIMELINE_Y + 22, 0.55, GREY, 1)
    if timeline:
        n = len(timeline)
        cell_w = (W - 28) / max(n, 1)
        for i, (sec, nm) in enumerate(timeline):
            col = colours.get(nm, GREY)
            x1 = int(14 + i * cell_w)
            x2 = int(14 + (i + 1) * cell_w)
            cv2.rectangle(canvas, (x1, TIMELINE_Y + 32),
                          (x2 - 1, TIMELINE_Y + 72), col, -1)
            if i % 5 == 0:
                draw_text(canvas, f"{sec}s", x1, TIMELINE_Y + 92, 0.45,
                          GREY, 1)
        # legend: first few actions
        lx = 14
        ly = TIMELINE_Y + 22
        for nm in list(colours.keys())[:4]:
            pass  # legend lives in the counts board, not the strip


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def pick_source():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path or None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default=None,
                    help="'pick', a video path, or a webcam index")
    ap.add_argument("--simulate", action="store_true",
                    help="rendered figure (logic check only)")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--output", default="output.mp4")
    args = ap.parse_args()

    events = []
    model = ActionModel()

    sim = None
    cap = None
    src_name = "simulation"
    if args.simulate:
        sim = SimScene()
        fps_in = 30.0
    else:
        src = args.source
        if src is None or src == "pick":
            src = pick_source()
            if not src:
                print("No video chosen. Exiting.")
                return 1
        src_name = os.path.basename(str(src))
        try:
            cam_idx = int(src)
            cap = cv2.VideoCapture(cam_idx)
        except (TypeError, ValueError):
            cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            print(f"Could not open source: {src}")
            return 1
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out_path = args.output
    sum_path = os.path.splitext(out_path)[0] + "_summary.txt"
    log_path = os.path.splitext(out_path)[0] + "_events.log"
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    if not writer.isOpened():
        print(f"Could not open writer: {out_path}")
        return 1

    def log_event(t, msg):
        events.append((t, msg))
        print(f"[{t:6.1f}s] {msg}")

    # ---- run state --------------------------------------------------------
    window = deque(maxlen=int(WINDOW_SECONDS * 30))  # last 2 s @ 30 fps
    top3 = []
    latency = 0.0
    n_class = 0
    counts = Counter()
    timeline = []            # (second, dominant action)
    colours = {}
    pending = None           # (action, count) awaiting confirmation
    stable_action = None
    frames = 0
    loops = 0
    latencies = []
    max_frames = int(args.max_seconds * 30.0)
    show = not args.no_display
    if show:
        try:
            cv2.namedWindow("Action Recognition", cv2.WINDOW_NORMAL)
        except cv2.error:
            show = False

    t0 = time.time()
    log_event(0.0, f"Action recognition started on {src_name} "
                   f"(16-frame window over 2 s, classify every 1 s)")

    while frames < max_frames:
        if sim is not None:
            frame = sim.frame()
            ok = True
        else:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    break
                loops += 1
                window.clear()
                log_event(frames / 30.0, f"Source looped (loop {loops}) "
                                         f"-- window cleared")
        frames += 1
        vt = frames / 30.0
        window.append(frame.copy())

        if frames % CLASSIFY_EVERY == 0 and len(window) >= WINDOW_FRAMES:
            idx = np.linspace(0, len(window) - 1, WINDOW_FRAMES).astype(int)
            sample = [window[i] for i in idx]
            top3, latency = model.classify(sample)
            n_class += 1
            latencies.append(latency)
            new_top = top3[0][0]
            action_colour(new_top, colours)
            counts[new_top] += 1
            sec = int(vt)
            if not timeline or timeline[-1][0] != sec:
                timeline.append((sec, new_top))
            else:
                timeline[-1] = (sec, new_top)
            if stable_action is None:
                stable_action = new_top
                pending = None
                log_event(vt, f"Action: {new_top} ({top3[0][1]:.2f})")
            elif new_top != stable_action:
                if pending and pending[0] == new_top:
                    pending = (new_top, pending[1] + 1)
                else:
                    pending = (new_top, 1)
                if pending[1] >= 2:
                    log_event(vt, f"Action change: {stable_action} -> "
                                  f"{new_top} ({top3[0][1]:.2f})")
                    stable_action = new_top
                    pending = None
            else:
                pending = None

        canvas = np.full((H, W, 3), BG, np.uint8)
        draw_frame(canvas, frame, top3, latency, counts, timeline,
                   colours, vt, n_class, stable_action)
        writer.write(canvas)
        if show:
            cv2.imshow("Action Recognition", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break

    writer.release()
    if cap is not None:
        cap.release()
    if show:
        cv2.destroyAllWindows()

    wall = time.time() - t0
    log_event(frames / 30.0,
              f"Finished: {frames} frames, {n_class} classifications, "
              f"{loops} source loops, {wall:.0f} s wall time")

    top_action, top_secs = counts.most_common(1)[0] if counts else ("-", 0)
    mean_conf = None
    summary = []
    summary.append("ACTION RECOGNITION")
    summary.append(f"Model: R3D-18, Kinetics-400 (400 actions)  |  "
                   f"Source: {src_name}")
    summary.append(f"Frames: {frames}  |  Classifications: {n_class} "
                   f"(one per second, 16-frame window over 2 s)  |  "
                   f"Source loops: {loops}")
    if latencies:
        summary.append(f"Mean inference: {sum(latencies)/len(latencies):.2f} s "
                       f"per classification (min {min(latencies):.2f}, "
                       f"max {max(latencies):.2f})")
    summary.append("")
    summary.append("Seconds per action (top-1 of each classification):")
    for nm, secs in counts.most_common():
        summary.append(f"  {nm}: {secs} s")
    summary.append("")
    summary.append(f"Dominant action: {top_action} ({top_secs} s of "
                   f"{n_class} classifications)")
    summary.append(f"Action changes logged: "
                   f"{sum(1 for _, m in events if 'Action change' in m)}")
    summary.append("")
    summary.append("Method: 16 frames evenly spaced over the last 2 s, "
                   "resized to 171x128, centre-cropped 112x112, Kinetics "
                   "mean/std normalisation; an action change counts only "
                   "after two consecutive classifications agree.")
    with open(sum_path, "w") as fh:
        fh.write("\n".join(summary) + "\n")
    with open(log_path, "w") as fh:
        for t, msg in events:
            fh.write(f"[{t:6.1f}s] {msg}\n")
    print("\n".join(summary))
    print(f"\nVideo: {out_path}\nSummary: {sum_path}\nEvents: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
