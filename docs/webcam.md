# Webcam input

Goal: play rock-paper-scissors against the FPGA with the laptop webcam as the camera. The board
side already exists (`docs/microblaze.md`): the laptop sends a 32x32 grayscale image over UART and
the accelerator classifies it. This page covers the laptop side and retraining the model on
webcam frames. Run everything from `python/` (`pip install opencv-python` on top of the usual
packages).

## 1. Preview: what the CNN sees

```
python webcam_preview.py
```

Shows the webcam with a square guide box, the 32x32 image the CNN receives, its four logits, and
the vote over the last 15 frames. The prediction comes from the bit-exact INT8 reference
(`fpga_client.reference()`), so it is what the board would answer for the same image; no board is
needed. Preprocessing is `fpga_client.to_gray32()`, the same as `prep_data.py` and
`fpga_client.py classify`: grayscale, then a BOX resize of the box crop to 32x32.

Keys: `+`/`-` box size, `i j k l` move the box, `m` mirror the view (the CNN always gets the
unmirrored crop), space save a snapshot to `webcam_snaps/`, `q` quit.

The original model does poorly on webcam frames. The training photos explain why: scissors are
almost all horizontal hands on a plain gray background, rock and paper are mostly webcam-style
shots with a face and room behind the hand, and "none" is synthetic dark noise. A fist on a plain
background reads as scissors.

## Play the game

```
python webcam_game.py              # against the board (the MicroBlaze app must be running)
python webcam_game.py --offline    # no board: simulated FPGA
```

Space starts a round: "rock... paper... scissors... SHOOT!". When the countdown starts the laptop
sends `G` alone; `main.c` picks its move from your history right then and waits for the image,
so the FPGA has committed before your hand exists. 0.2 s after "SHOOT!" the box crop goes to the
board, which classifies it and replies with both moves, the outcome and the scores (the HDMI
screen shows the round too). The window shows the 32x32 image the CNN saw, both moves, what the
FPGA expected you to play, and the last rounds. Each round on the board is also checked against
the laptop's INT8 reference, and a mismatch is printed. Keys: space play, `n` new game, `m`
mirror, `+`/`-` and `i j k l` move the box, `q` quit (a round in progress is finished first,
because the board is waiting for its image).

`--offline` plays against `rps_game.py`, a line-for-line Python port of the strategy in
`main.c` (`test_rps_game.py`), with the INT8 reference model as the classifier. The two
behave the same apart from the random first move.

## 2. Collect labeled webcam frames

```
python webcam_preview.py --collect srivarsh
```

Hold a pose, press `r` `p` `s` or `n`, and put the hand back in the box during the 2 s countdown.
It then saves 40 frames, one every 0.15 s; move the hand around the box (position, distance, tilt)
while it records. For `n`, leave the box empty. `x` stops a burst, `u` cancels or deletes the last
burst. While recording, the screen shows how often the current model agrees with the label.

Each run is one session: `data/webcam/<name>_<date>_<time>/<class>/NNN_MMM.png`, the exact 32x32
CNN input, plus a 128x128 color `_crop.jpg` for reviewing (ignored by git). Delete a PNG to drop a
bad frame. Options: `--frames`, `--interval`, `--delay`.

Record several short sessions rather than one long one, since the test set is whole sessions:
both people, different rooms and lighting, 2-3 bursts per class per session.

Keep the hand filling most of the box for the whole burst, and the box empty for `n`. The
default box (half the frame height, beside the face) is sized for that. A first session recorded
with a larger box centered on the face taught the model faces, bodies and backgrounds instead of
hands: on its own held-out bursts the retrained model scored 25% (the old model 54%). Bursts where
the hand drifts out of the box are mislabeled; delete them (`u` right away, or the PNGs later).

## 3. Build the webcam dataset

```
python prep_webcam.py
```

Writes `data/webcam32.npz` and `data/webcam/splits.json`. Train/test is split by session, so
near-duplicate frames from one burst never end up on both sides. The split is sticky: sessions
keep their side once assigned, and new sessions (oldest first) go to test while fewer than a
quarter of the sessions are test sessions. There is no test session until there are two. Edit
`splits.json` to move a session (for example to hold out a person or a room), then rerun. Set a
session to `"exclude"` to leave it out of both sides without deleting it.

## 4. Retrain and check

```
python train.py            # original + webcam training data, about 4x the original time
python evaluate.py         # every test set, plus a check that no test image is in training
```

Training uses the original dataset plus the webcam training sessions whenever
`data/webcam32.npz` exists (`--no-webcam` for the original only). The original 216-image test set
and the webcam test sessions are scored separately; `model/metrics.json` keeps the original-set
numbers at the top level and both under `tests`, and `model/confusion.png` has one matrix per set.
Then check the new model live with `python webcam_preview.py`.

`train.py` trains the 8/16 network the hardware runs; `--widths 4 8` trains the original size.
The widths must match the RTL's `CONV1_CHANNELS`/`CONV2_CHANNELS` (defaults 8/16 in
`rtl/conv1_pool1.sv` and the wrappers); the exported ROM sizes follow the model. Scores on the
original test set may drop a little as the model shifts toward webcam frames; the webcam score is
the one that matters for the game.

### What worked

The CNN learns the background as much as the hand, so frames from a new room or a box framed
around the face fail regardless of network size (leave-one-session-out across three scenes: about
41%). What fixed it was training for the setup the game is played in:

1. Play against one plain, evenly lit wall, hand sideways and filling the box.
2. Record three sessions there (`--collect wall`, small changes between them); the second becomes
   the test session. Mark older sessions from other scenes `"exclude"`.
3. Train on the original data plus those sessions.

| Model | Wall test session (440 frames, never trained on) | Original test |
|---|---|---|
| 4/8, original + other scenes (old board model) | 33.4% | 94.0% |
| 4/8, original + wall | 80.9% | 89.4% |
| **8/16, original + wall (board now)** | **91.8%** | **97.2%** |

(INT8, bit-exact with the board.) Within one scene the wider network helps: the 4/8 net could not
fit its own training data (91.6% train accuracy). The main remaining error is paper read as
scissors; more paper bursts with spread fingers are the next thing to try.

## 5. Put the model on the board

From the repository root:

```
python python/quantize.py > quantize_report.json   # optional: INT8 scores for both test sets
python python/export_mem.py                         # mem/milestone_2a ROMs and golden vectors
python -m unittest discover -s python -p test_milestone_2a.py
python python/export_c_model.py                     # sw/rps_app/src/model_data.h
vivado -mode batch -source scripts/build_mb.tcl     # the weights are BRAM init data: rebuild
xsct scripts/build_sw.tcl
xsct scripts/run_sw.tcl
```

Calibration uses all training images (original and webcam). `export_mem.py` stops if the
calibrated input peak is not 255, because `quantize_upload` in `sw/rps_app/src/main.c` and
`fpga_client.reference()` assume it. The eight ROM demo images still come from the original test
set, so the RTL simulations keep working with the regenerated golden files. Run them with
`sim_xsim.bat` (or `./sim.sh`) after exporting: they check every tensor against the new files.

On the board:

```
python fpga_client.py eval            # original test set: accuracy and bit-exact logits
python fpga_client.py eval --webcam   # webcam test sessions
```

Update the accuracy tables in `README.md` and `docs/accuracy.md` with the new numbers.
