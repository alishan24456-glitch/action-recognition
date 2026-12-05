# Action Recognition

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
cycles) — this one classifies ANY of Kinetics-400's 400 actions
with no retraining, and the same code would read a basketball shot,
a swim stroke or a dance move on different footage.

## How it works

- **Model** — R3D-18 (33.4M parameters, 3D ResNet), weights
  `R3D_18_Weights.KINETICS400_V1` from torchvision. The weights
  (~127 MB) download once on first run into the torch hub cache and
  are NOT shipped in the repo (over GitHub's 25 MB web-upload cap).
- **Pre-processing** — the standard Kinetics recipe: each frame is
  resized so the short side is 128 px (171x128 here), centre-cropped
  to 112x112, normalised with the Kinetics mean/std
  (0.43216/0.394666/0.37645, 0.22803/0.22145/0.21689). The 16 frames
  are evenly spaced over the last 2 s of video.
- **Cadence** — one classification per second of video (every 30
  output frames). Between classifications the last result holds on
  screen. On this shared CPU one classification takes ~1.2 s, so a
  30 s demo renders in roughly a minute of wall time; the video
  itself still plays at true speed.
- **Stability** — an action change is only logged (and only moves
  the timeline) after two consecutive classifications agree on the
  new top-1 action, so a single flickering read never spams the log.

## Demo — real footage (the delivered demo)

Free-license Pexels clip 4964650, a man doing push-ups at an outdoor
calisthenics park, side view, fixed camera, 1920x1080 @ 25 fps,
20.6 s resampled to a 1280x720 @ 30 fps working copy and looped to
30 s (loop at 20.6 s, logged). Fresh for this build under the
14 Nov fresh-video rule — never used by any earlier project. The
demo video is `files/project-demos/action-recognition-demo.mp4`
(H.264 copy in `linkedin-h264/`, codec-verified h264).

- 900 frames, 29 classifications, 1 source loop, 55 s wall time.
- **push up: 29 s of 29 classifications** — top-1 on every window,
  confidence 0.94–1.00 (top-3: push up, pull ups, exercising arm).
- 0 action changes logged — the action never changes on this clip,
  so the change path is verified in simulation instead (see below).
- Mean inference 1.18 s per classification (min 0.89 s, max 1.64 s)
  on this shared CPU.

Second real check, same session, different angle (Pexels 4964649,
15.7 s): five 16-frame windows, all read **push up at 1.00**. A
third clip from the same series (Pexels 6893306, older man in a gym)
reads push up at 0.14–0.83 mixed with "exercising arm" — not shipped
as the demo.

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a stick figure doing push-ups for 6 s, then
standing, and runs the exact same classification pipeline on the
rendered pixels. Verified 5 Dec 2026 (6 s, 180 frames, 6
classifications): the pipeline runs end to end — windows fill, the
timeline fills, the event log writes — but the network reads the
flat drawing as **"exercising arm" (0.28)**, not "push up". A
network trained on real people reads a drawing arbitrarily, exactly
as FER+ did on drawn faces in the emotion-recognition build; the
simulation verifies the windowing, timeline and event logic, never
the model's accuracy on drawings.

## Honest limits

- Kinetics-400 has **no "jumping jacks" class**. Three jumping-jacks
  clips were tested first and all read wrong: a single woman against
  a white wall reads "side kick" 0.42 / "dancing ballet" 0.26 /
  "zumba" 0.36; two people together read "skipping rope" 0.92; a
  park clip reads "zumba" 0.21 / "squat" 0.14. The demo therefore
  uses a push-up clip, which the model names correctly — the README
  states plainly which actions the model does and does not name,
  and the clip was chosen by testing, not assumed.
- A classification is one label for the whole frame: two people
  doing different actions would still get a single label.
- ~1.2 s per classification on this shared CPU means the demo is
  not real-time on a weak CPU; on a GPU the same model classifies
  in tens of milliseconds.
- The clip loops at 20.6 s; the window is cleared at the loop so no
  classification ever spans the loop point (logged).

## Run it

```bash
pip install -r requirements.txt
python action_recognition.py                 # file picker
python action_recognition.py --source workout.mp4
python action_recognition.py --source 0      # webcam
python action_recognition.py --simulate --max-seconds 15
```

First run downloads the R3D-18 Kinetics-400 weights (~127 MB) once
into the torch hub cache. Press Q to quit. Outputs next to the
video: `output_summary.txt`, `output_events.log`.
