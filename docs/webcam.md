# Webcam input

Goal: play rock-paper-scissors against the FPGA with the laptop webcam as the camera. The board
side already exists (`docs/microblaze.md`): the laptop sends a 32x32 grayscale image over UART and
the accelerator classifies it. This page covers the laptop side and retraining the model on
webcam frames. Run everything from `python/` (`pip install opencv-python` on top of the usual
packages).

## Choosing the input: held-out comparison

All the classification (both conv layers, pooling, FC, argmax) runs on the board. The laptop
only does a fixed, non-learned step that turns the box into the 1x32x32 image. Several such
steps were compared with one protocol:
- **Data:** the five usable sessions. Three are at the same wall: `wall_174249` (cool white
  balance), `wall_174838` and `wall_175256`. Two are in a room: `room_190331` (dark and backlit,
  auto exposure whitening the box) and `room_192847` (cleaner light).
- **LOSO:** train on four sessions, test on the fifth.
- **Unseen room:** train on the three wall sessions only, test on both room sessions.
- **Scoring:** the 8/16 network, 80 epochs, scored with the bit-exact INT8 reference
  (`quantize.calibrate` + `int8_reference.infer`).
- **Training data:** the original photos are added where the input can be made from them.

| Input (fixed preprocessing) | Training augmentation | LOSO mean | Unseen room: dark / clean | Note |
|---|---|---|---|---|
| Raw grayscale | brightness/contrast | 81.8% | 61.6 / 61.7% | learns the background |
| Raw, without the original photos | brightness/contrast | 80.3% | 42.0 / 31.9% | |
| Raw, contrast-stretched | brightness/contrast | 79.5% | 51.6 / 81.5% | an empty dark box becomes noise ("none" 1%) |
| Outline (gray difference, current) | brightness/contrast | 77.4% | 67.1 / 80.2% | fragments on bright walls; dark room "none" ~65% |
| Outline cropped to its bounding box | brightness/contrast | 78.4% | 68.4 / 81.2% | |
| Outline centered and scaled by moments | brightness/contrast | 78.4% | 68.9 / 89.4% | |
| Color-difference outline, bounding box | brightness/contrast | 79.1% | 62.7 / 88.5% | |
| Gray texture inside the outline, bounding box | brightness/contrast | 80.8% | 64.1 / 89.0% | |
| Skin color, after gray-world white balance | brightness/contrast | 80.0% | 70.0 / 84.6% | white balance hurts |
| Skin color or background difference | brightness/contrast | 79.9% | 66.2 / 73.3% | the difference brings the washed-out box back |
| Skin color, bounding box | geometry + mask noise | 84.9% | 80.3 / 87.0% | 2 seeds |
| **Skin color (YCrCb threshold)** | **geometry + mask noise** | **83.0%** | **79.6 / 93.0%** | **chosen**, 2 seeds |

Findings:
- **Without background removal the CNN reads the room, not the hand.** Raw input falls to about
  60% in a room it never saw (32–42% without the original photos). Every hand-mask input does
  better there.
- **The skin mask is the most robust cue.** It needs no empty-box background, so it does not
  break when auto exposure re-brightens the box or the camera moves. In a room it never saw it
  beats the current outline here:
  - dark room: scissors 41% → 83% and "none" 78% → 100% (an empty box has no skin);
  - clean room: rock 52% → 92%.

  Paper in the dark room is still the weakest class (64%).
- **Its weak spot is a strong color cast.** In `wall_174249` (cool white balance), shadowed fists
  fall below the Cr threshold: rock scores 27%, and that session scores 62% against 80–86% for
  the outline variants. Gray-world white balance and a lower Cr limit (130) both made the average
  worse, because the wall then counts as skin. So record in neutral or warm light.
- **Normalizing position and scale helps little.** The bounding-box and moment versions trade a
  few points between sessions but do not beat the plain mask. The augmentation (scale 0.85–1.15,
  speckle, holes, edge white-out) is worth about 1 point; stronger scale jitter (0.6–1.4) hurts.
- **The original photos can't be used.** They exist only as grayscale, so they have no skin
  version. The skin model is trained on webcam sessions only.

The harness lives outside the repository. Each number above comes from a single run (two seeds
where noted), so differences of 1–2 points are noise.

## Skin input (default)

`skin.py` converts the color box to YCrCb at 64x64. A pixel counts as skin when Y >= 40,
135 <= Cr <= 180 and 80 <= Cb <= 130. A 3x3 open removes speckle and a 3x3 close fills pinholes.
Then each 2x2 block becomes one pixel of the 32x32 image: 255 if at least half of it is skin,
0 otherwise. No setup is needed, so there is no `b` key. It is per-pixel integer arithmetic,
compares, two 3x3 morphology passes and a box downsample, which would fit in RTL if the board
were ever sent color pixels.

Rules for using it:
- **Keep faces and bare forearms out of the box.** Anything skin-colored counts as hand. The
  default box beside the face already does this. Long sleeves help.
- **Avoid wood, beige or orange backgrounds and strongly colored light.** They fall into the skin
  range, or push the hand out of it.
- **The thresholds come from one person's hand.** Other skin tones must be recorded and checked
  (see below) before trusting the numbers.

`train.py --input skin` (now the default) trains on `data/skin32.npz` only, with `augment_mask`.
`prep_webcam.py --convert` builds `data/skin/<session>/` from the saved color crops of every raw
and outline session that its own `splits.json` does not exclude. `data/skin/splits.json` holds
out `wall_174838` and the dark `room_190331`, so the model's webcam score includes a room.
Because this input has no original test set, `quantize.py` and `export_mem.py` report on the
webcam test sessions and take the eight ROM demo images from them. `fpga_client.py eval` uses
them too.

A full `train.py --input skin` (300 epochs, trained on `wall_174249`, `wall_175256` and
`room_192847`) scores 84.1% INT8 (identical to float) on the 1,000 held-out frames:

| Held-out session | Accuracy | Rock | Paper | Scissors | None |
|---|---|---|---|---|---|
| `wall_174838` | 95.0% | 97% | 90% | 92% | 100% |
| `room_190331` (dark, backlit) | 75.5% | 86% | 60% | 71% | 100% |

This is the model on the board now (programmed 2026-12-10). The FPGA scores 841 of the 1,000
frames (84.10%), with all 1,000 logit sets identical to the INT8 reference
(`fpga_client.py eval --webcam`). Timing is unchanged: 0.655 ms per image, 44.8x the MicroBlaze
software, with WNS +0.915 ns. The previous raw-grayscale model is in git history (commit 8d2cc05).

### What to record next

The comparison has one person, one wall and one room. That is the main limit now, not the
network. To make the next numbers mean something:
1. **More locations.** At least three more (another wall, a desk with clutter, a window-lit
   spot), with **two sessions each** on different days or at different times of day. That allows
   a real leave-one-location-out test.
2. **Hand distance.** In every session, record one burst per class close (hand fills the box)
   and one at arm's length.
3. **"none" as real empty boxes** at each location, plus a few with a sleeve or an object in the
   box but no hand.
4. **Other people,** if possible: the skin range must be checked on other skin tones.
5. **Neutral white balance.** Avoid cool or blue light where you can. Sessions like
   `wall_174249` are the failure case, so keep one or two of them as test sessions.

```
python webcam_preview.py --collect desk     # records skin masks and the color crops
python prep_webcam.py                       # rebuild data/skin32.npz
```

The color crops are kept, so any later preprocessing can be rebuilt from them without
re-recording.

## Outline input (background subtraction)

A model trained on the raw box learns the wall behind the hand as much as the hand: the wall-trained
model scored 91.8% at the wall but 33-54% in a darker room. The outline input removes the background
before the CNN sees it. With the hand out of the box you press `b`: the laptop locks the camera's
exposure and stores that view as the background. Every frame then becomes a 32x32 image that is
255 where it differs from the background by more than 18 gray levels (the hand) and 0 elsewhere
(`outline.py`). That is a fixed per-pixel filter, with no learning on the laptop. It is small enough
to move into the FPGA later. All of the classification (both conv layers, pooling, FC, argmax)
still runs on the board, which receives the same 1x32x32 image format as before.

Two details make it work:
- **Exposure lock, when the camera allows it.** With auto exposure, a hand entering the box can
  make the camera re-brighten the whole picture so everything "differs". `lock_exposure()` tries
  manual exposure and keeps it only if it is as fast (20+ fps) and nearly as bright as auto. This
  laptop's camera fails that test. In auto mode it also raises the sensor gain. Manual mode turns
  the gain off, so a manual setting is either about 4x darker or drops to 8-16 fps (at -1 it took
  about 0.5 s per frame, and the preview lagged and the hand smeared white). On such cameras auto
  exposure stays on, and gain compensation (below) handles the brightness changes. Auto
  exposure is restored on exit either way.
- **Gain compensation.** Any remaining global brightness change is divided out. The ratio is the
  histogram peak of frame/background, which the background pixels share and the hand's don't.

The input kind is part of the model. `train.py --input outline` trains on
`data/rps32_outline.npz` plus `data/outline32.npz`, and `metrics.json` records it. Export writes it
into `mem/milestone_2a/manifest.json`. `webcam_preview.py`, `webcam_game.py` and `fpga_client.py
eval` read it there, so the board always gets the input it was trained on. Raw and skin models
work the same way (`--input raw`, `--input skin`).

Data:
- The original photos are kept only as 32x32 grayscale on a flat background, so their outline
  takes the background level from the image border (`outline_plain32`).
- Recordings made with `--collect --input outline` go to `data/outline/<session>/`. Each frame
  has its outline PNG, the color crop and the background crop (`_bg.jpg`); the JPEGs are not
  committed.
- `prep_webcam.py --input outline --convert` turns the earlier raw sessions into outline sessions. It uses the
  median of each session's empty-box frames as the background, so sessions without empty frames
  (the face-centered ones, the first game) are skipped.

First result (8/16 network, trained on the original data plus two wall sessions; the room session
is held out completely):

| Test session | Raw input | Outline input |
|---|---|---|
| Wall, held out | 91.8% | 87.7% |
| Room, never trained on | 33-54% | 67.5% (rock 89%, paper 70%, scissors 26%, none 80%) |

The room session was recorded with auto exposure. In it, scissors often whited out the whole box,
which explains the 26%. Recording in brighter, even light should reduce this. The next step is two
short sessions per room recorded with the lock, then retrain, then check cross-room accuracy
before rebuilding the board.

## 1. Preview: what the CNN sees

```
python webcam_preview.py
```

Shows the webcam with a square guide box, the 32x32 image the CNN receives, its four logits, and
the vote over the last 15 frames. The prediction comes from the bit-exact INT8 reference
(`fpga_client.reference()`), so it is what the board would answer for the same image; no board is
needed. The image is made for the exported model's input kind (`webcam_preview.cnn_input`): the
skin mask (`skin.py`), the outline (after `b`), or for raw input `fpga_client.to_gray32()`, the
same as `prep_data.py` and `fpga_client.py classify` (grayscale, then a BOX resize to 32x32).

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

### Correcting misreads (game frames become training data)

Every round's 32x32 frame and a 128x128 color crop are saved to
`data/<input>/game_<date>_<time>/<class>/NNN.png` (`skin`, `outline` or `webcam`), filed under what the CNN saw. If it misread
you, press what you actually threw right after the round, before the next one: `r` rock, `p`
paper, `s` scissors, `e` empty (no hand). The files move to that class; pressing again fixes a
wrong correction. The score and the FPGA's move history keep the CNN's reading (the board has
already used it). Blank camera frames are not saved, and `--no-save` turns saving off.

At the end the game prints how many rounds the CNN misread and which hand it took for which
(uncorrected rounds count as read correctly, so correct every misread you notice), and writes
`log.csv` next to the frames. A game session is an ordinary session to `prep_webcam.py`: it gets a
train or test side in `splits.json` like a recorded one, so the next retrain learns from the exact
frames and timing of real play.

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

Each run is one session: `data/skin/<name>_<date>_<time>/<class>/NNN_MMM.png` (`data/outline/` or
`data/webcam/` with `--input outline` or `raw`), the exact 32x32 CNN input, plus a 128x128 color
`_crop.jpg` (ignored by git) from which `prep_webcam.py --convert` can rebuild any input. Delete a PNG to drop a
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

Writes `data/skin32.npz` and `data/skin/splits.json` (`--input outline` or `--input raw` for the
other inputs; `--convert` first makes skin sessions from the color crops of the raw and outline
recordings). Train/test is split by session, so
near-duplicate frames from one burst never end up on both sides. The split is sticky: sessions
keep their side once assigned, and new sessions (oldest first) go to test while fewer than a
quarter of the sessions are test sessions. There is no test session until there are two. Edit
`splits.json` to move a session (for example to hold out a person or a room), then rerun. Set a
session to `"exclude"` to leave it out of both sides without deleting it.

## 4. Retrain and check

```
python train.py            # skin input: webcam training sessions (--input outline|raw: + original)
python evaluate.py         # every test set, plus a check that no test image is in training
```

For raw and outline input, training uses the original dataset plus the webcam training sessions
whenever the webcam dataset exists (`--no-webcam` for the original only); skin input has only the
webcam sessions. Each test set is scored separately; `model/metrics.json` keeps the main test set's
numbers at the top level (the original one, or the webcam one for skin; `main_test` says which)
and all of them under `tests`, and `model/confusion.png` has one matrix per set.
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
`fpga_client.reference()` assume it. The eight ROM demo images come from the main test set (the
original one, or the webcam test sessions for a skin model), and the golden files are regenerated
with them, so the RTL simulations keep working. Run them with
`sim_xsim.bat` (or `./sim.sh`) after exporting: they check every tensor against the new files.

On the board:

```
python fpga_client.py eval            # original test set (webcam test sessions for skin)
python fpga_client.py eval --webcam   # webcam test sessions
```

Update the accuracy tables in `README.md` and `docs/accuracy.md` with the new numbers.
