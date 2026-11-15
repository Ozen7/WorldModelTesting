"""Write action scripts for the second round of Matrix-Game 2.0 input calibration.

The first round (calibrate_matrix_game.py) measured the mouse one axis at a time. This one
asks what else the model can follow, for a finer and more faithful head mapping:

  keys-forward   W at 1, 0.5 and 0.25, W switched on and off every latent frame (50% duty),
                 then S at 1: can movement speed be set between "off" and "on"?
  keys-strafe    D at 1 and 0.5, A at 1 and 0.5, then W+D
  diag-dr/dl     turn and tilt down together (pitch -v, yaw +-v) for v = 0.03 ... 0.1
  diag-ur/ul     turn and tilt up together for v = 0.02, 0.03, 0.05
  out-and-back   yaw +0.1 for 6 steps, then -0.1 for 6: a fast head turn slowed to a rate the
                 model can follow (what generating extra frames during fast turns would send)
  keys-w.5, keys-w.25, keys-a1, keys-pwm-2on2off, keys-pwm-1on3off
                 round 2, one fresh session each: fractional W, A alone, and W switched on and
                 off every 2 frames (50%) or on 1 frame in 4 (25%)

Every value is held for two steps (24 frames) and followed by one still step. Each script
starts from a still step and is meant for a fresh session. Measure the videos with
measure_camera.py and summarise with analyze_sweeps.py.

  apptainer/run.sh worldmirror python - < docker/phone/plan_sweeps.py
  for s in keys-forward keys-strafe diag-dr diag-dl diag-ur diag-ul out-and-back; do
    apptainer/run.sh matrix-game-2 python - --actions /phone/sweeps/$s/actions.json \
      --out /phone/sweeps/$s < docker/matrix-game-2/benchmark.py
    apptainer/run.sh worldmirror python - --video /phone/sweeps/$s/0000.png.mp4 \
      --out /phone/sweeps/$s/camera_wm.json < docker/phone/measure_camera.py
  done
  apptainer/run.sh worldmirror python - < docker/phone/analyze_sweeps.py
"""
import argparse
import json
import os

p = argparse.ArgumentParser()
p.add_argument("--dir", default="/phone/sweeps")
args = p.parse_args()

STILL = {"label": "still", "mouse": [0, 0], "keyboard": [0, 0, 0, 0]}


def hold(label, mouse=(0, 0), keys=(0, 0, 0, 0), steps=2):
    return [{"label": label, "mouse": list(mouse), "keyboard": list(keys)}] * steps + [STILL]


def duty(label, keys, on=4, off=4, steps=2):
    """Keys pressed for `on` frames, released for `off`, repeating (12 frames per step)."""
    frames = [list(keys) if (i % (on + off)) < on else [0, 0, 0, 0] for i in range(12)]
    return [{"label": label, "mouse": [0, 0], "keyboard": frames}] * steps + [STILL]


plans = {
    "keys-forward": [STILL] + hold("W1", keys=(1, 0, 0, 0)) + hold("W.5", keys=(0.5, 0, 0, 0))
    + hold("W.25", keys=(0.25, 0, 0, 0)) + duty("W1@50%", (1, 0, 0, 0)) + hold("S1", keys=(0, 1, 0, 0)),
    "keys-strafe": [STILL] + hold("D1", keys=(0, 0, 0, 1)) + hold("D.5", keys=(0, 0, 0, 0.5))
    + hold("A1", keys=(0, 0, 1, 0)) + hold("A.5", keys=(0, 0, 0.5, 0)) + hold("WD1", keys=(1, 0, 0, 1)),
    "out-and-back": [STILL] + [{"label": "yaw+.1", "mouse": [0, 0.1], "keyboard": [0, 0, 0, 0]}] * 6
    + [{"label": "yaw-.1", "mouse": [0, -0.1], "keyboard": [0, 0, 0, 0]}] * 6 + [STILL],
}
# Round 2 (fresh session each): in keys-forward the W1 steps walk up to the haystack, and in
# keys-strafe the haystack sits at the left edge after D, so later steps may be blocked
# (the model learned collisions from game footage). Each of these starts from the start image.
plans.update({
    "keys-w.5": [STILL] + hold("W.5", keys=(0.5, 0, 0, 0), steps=3),
    "keys-w.25": [STILL] + hold("W.25", keys=(0.25, 0, 0, 0), steps=3),
    "keys-a1": [STILL] + hold("A1", keys=(0, 0, 1, 0), steps=3),
    "keys-pwm-2on2off": [STILL] + duty("W1@50%f", (1, 0, 0, 0), on=2, off=2, steps=3),
    "keys-pwm-1on3off": [STILL] + duty("W1@25%f", (1, 0, 0, 0), on=1, off=3, steps=3),
})
for name, (ps, ys, values) in {"diag-dr": (-1, 1, [0.03, 0.05, 0.07, 0.1]), "diag-dl": (-1, -1, [0.03, 0.05, 0.07, 0.1]),
                               "diag-ur": (1, 1, [0.02, 0.03, 0.05]), "diag-ul": (1, -1, [0.02, 0.03, 0.05])}.items():
    plans[name] = [STILL]
    for v in values:
        plans[name] += hold(f"p{ps * v:+g}y{ys * v:+g}", mouse=(ps * v, ys * v))

for name, steps in plans.items():
    os.makedirs(f"{args.dir}/{name}", exist_ok=True)
    with open(f"{args.dir}/{name}/actions.json", "w") as f:
        json.dump({"purpose": f"Matrix-Game input sweep: {name}", "steps": steps}, f, indent=2)
    print(f"wrote {args.dir}/{name}/actions.json ({len(steps)} steps: {' '.join(s['label'] for s in steps)})")
