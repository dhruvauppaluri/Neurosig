# Talk notes, Friday 7pm (about 10 minutes)

Open `demo/replay.html` in a browser before you start. It is one file and works offline.
Keys: left/right change trial, up/down change calibration, space plays.

## 1. The problem (1 min)
Every brain gives you different neurons, so a decoder normally has to be recalibrated for each one. Calibration takes the subject's time. How little can we get away with?

## 2. The replay (3 min)
1. Trial 1, calibration at 1. Press space. "These are 396 real neurons over 250 ms, from a mouse the model was not pretrained on."
2. When the window ends: "Open square is the truth, filled square is the guess." Pretrained misses by 10 degrees, from scratch by 82.
3. Press up to go from 1 to 20. Watch the two rows of 40 trials fill in. The from-scratch row catches up slowly.
4. Click a trial the pretrained decoder gets wrong, and say so. The trials are a random draw, with the misses left in.

This mouse is a little better than average for the pretrained decoder: 42% at 1 trial, against 37% averaged over the tuning mice. Use the locked chart for the claim, not this mouse.

## 3. The evidence (3 min): scroll down
- 16 locked mice, evaluated once, settings fixed beforehand.
- 1 trial per position: **16% from scratch, 40% pretrained**. Guessing is about 1%.
- 20 trials per position: 42% and 52%. The ceiling is 55%.
- Pretrained was better in all 16 mice at every calibration size.
- Source: `reports/phase17/scale-results.md`.
- Phase 18 (unseen positions, second seed, data scaling): add only if its locked evaluation is finished. Until then, say "running now".

## Optional: two simpler readouts (1 min), bottom of the page
These are not the transformer. Each is a logistic regression trained within one recording session. Source: `reports/phase13/phase13-validation.md`.
- **Natural images:** "Across 5 mice I can tell which of 118 natural images was shown 71 to 84% of the time; guessing is under 1%. It picks the image from a known set, it does not reconstruct it." It needs about 40 showings of each image in that mouse, and carried over to a new mouse without calibration it drops to about 5% (Phase 15).
- **Which side:** "Left or right, I get 58 to 64% on average, against 50% chance. On the 6 final sessions, never used for tuning, it is 64%, but 3 of the 6 carry it and the others are near chance. On still trials it is 56 to 60%. Part of it may be the mouse's choice, which I can decode at 61% in those final sessions."
- Do not say 72 to 84% for images: one mouse is at 71%. Do not say 58 to 64% is the range across mice: single sessions run from 41 to 79%.

## 4. The hardware (2 min)
- One **simulated** recording (MEArec), 32 channels, 1 second: Python, Verilator and the Cyclone V board report the same 9 spikes, each within one sample of the true time. Say "simulated" out loud.
- The better detector, the localization and this decoder are software only.
- Source: `SHOWCASE.md` on `main`.

## 5. The limits (1 min): say them first
- New mice, but the same 81 positions as in pretraining.
- On 8 natural images the from-scratch decoder is slightly ahead with 1 trial (85% against 81%), then they tie.
- Mouse visual cortex with sorted spikes. Not human, not motor, not live.

## Likely questions
- **Is this live?** No. Recorded data, with predictions computed beforehand.
- **Does it just memorise the stimuli?** Phase 17 cannot rule that out. Phase 18 removes 27 of the 81 positions from pretraining to test it.
- **Could it run on an implant?** Not as it is: 14.4 million shared parameters and 15 ms per window on one CPU thread in INT8. About 20 thousand numbers are fitted per mouse.
- **How does it compare with published decoders?** I have not benchmarked against them. The baseline here is logistic regression on spike counts.
