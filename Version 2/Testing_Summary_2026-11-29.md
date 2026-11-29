# IMU position tracking: issues found and fixes (29 November 2026)

## What we were testing

Each test pushes the left MetaWear board 15 cm along the table in the x direction, stops, and pushes it back to where it started. A correct result shows two 15 cm moves and ends back at the starting point. We ran the test at slow and quick speeds.

All "after" numbers below come from re-processing the saved recordings on the computer with the updated code.

## Summary

| # | What we saw | Why it happened | What we changed | Status |
|---|---|---|---|---|
| 1 | Slow pushes measured 6–9 cm instead of 15 cm | The software mistook part of a slow push for the board tilting, and decided the board had stopped while it was still moving | Adjusted three settings | Fixed |
| 2 | Large spikes on the gyroscope's z axis | The board really does twist a little as it slides, only a few degrees in total | Nothing needed | Not a problem |
| 3 | Quick tests showed no movement at all | The software wanted a full second of stillness at the start. If you moved sooner, it threw the pushes away | It now accepts as little as 0.3 s of stillness and warns when it's short | Fixed |
| 4 | Slow pushes drifted sideways, up to 14 cm off at the end | A tiny tilt error that adds up quickly during long moves | The software measures that error each time the board stops and removes it | Improved |
| 5 | One recording showed a 39 m path | A few samples from the previous recording at the start of the file stretched the timeline | Those samples are now removed automatically, with a warning | Fixed |
| 6 | Some recordings came back much shorter than recorded | The board's memory seems to fill up after about 35 s of total recording | A warning now appears. Reconnecting the board clears the memory | Workaround only |
| 7 | Some runs saved no position results | A bug in the impact-detection step | Fixed (one line) | Fixed |

## The issues in more detail

### 1. Slow pushes came out short

The first slow tests measured 8.3 cm out and 10.3 cm back for a real 15 cm push. Two settings caused this:

- While the board moves, the software keeps checking which way is down. A slow, steady push looks a lot like a slight tilt, so the software cancelled part of the real movement.
- The rule for deciding "the board has stopped" was too loose. Near the end of a push, while the board was still creeping, the software decided it had stopped and threw away the rest of the movement.

After tightening both, the same recording measured 13.8 cm out and 15.6 cm back.

### 2. Gyroscope z-axis spikes

The gyroscope showed spikes of 60–90 degrees per second around the vertical (z) axis while the board slid. That's real: the board twitches back and forth as it catches and slips on the table. Added up, it never turned more than about 3.5 degrees, which barely affects the measured distance. Nothing needed fixing.

### 3. Quick pushes recorded nothing

The software uses the first moments of a recording, while the board sits still, to calibrate itself. It insisted on a full second of stillness, and skipped ahead to the first full second it could find. In quick_2 you started pushing after about half a second, so that first full second came after both pushes and everything was thrown away. In quick_3 you waited 0.93 seconds, so only the first push was lost. The data was recorded fine in both cases. It was thrown away during processing.

Now it accepts as little as 0.3 s of stillness and prints a warning when you waited less than a second. All three quick tests now measure close to 15 cm.

### 4. Sideways drift on slow pushes

The software's idea of "level" ends up off by a tiny amount after each move, about 0.1 to 0.3 degrees. Quick pushes have the same tiny error, but it does much more damage during a long move: from the same tilt error, a 5 second push collects roughly 125 times the position error of a 1 second push. That's why slow pushes drifted sideways while quick ones didn't.

When the board comes to rest, the size of that error can be measured. The software now does this at every stop and removes the error from the move that just ended. It skips a move if the pause after it is too short to measure, or if the error looks unrealistically large.

### 5. A 39 m path from a 15 cm test

The slow_2 file started with 13 samples left over from the end of the previous recording, followed by a 59 second jump in time. The software spreads the samples evenly from the first timestamp to the last, so it treated a 15.6 second recording as 74.6 seconds long and every movement became about five times bigger. These leftover samples are now removed automatically, with a warning in the log.

### 6. Recordings cut short

slow_3 was recorded for 18.8 seconds, but only 4.3 seconds of data came back. V2 quick_6 had the same problem: 7.5 seconds recorded, 4.5 seconds returned. In both cases the board stopped saving data once the recordings since the last reconnect added up to about 35 seconds. It looks like the board's memory isn't erased between recordings while the GUI stays connected, so it fills up and the board quietly stops saving.

The software now warns you when much less data comes back than you recorded. The real fix would be to erase the board's memory before every recording. That needs testing with the boards, so it hasn't been done yet. Until then, reconnect the board regularly (see the checklist below).

### 7. Missing position results

The impact-detection step crashed whenever it found a sudden jolt. When that happened, no position results were saved for the run (V2 quick_5, for example). This is fixed.

## Results before and after

Each result shows the out push and the back push. A correct result is 15 cm each way.

| Test | Before | After all of today's changes |
|---|---|---|
| quick_1 | 11.5 / 13.6 cm | 15.1 / 15.4 cm |
| quick_2 | no movement | 15.1 / 15.8 cm |
| quick_3 | first push lost / 14.7 cm | 15.5 / 15.2 cm |
| V2 quick tests (5 runs) | already good after the first fixes | 14.5 to 16.6 cm, each ends within 1.5 cm of the start |
| V2 slow_1 | 14.8 / 16.3 cm, ends 5 cm off to the side | 16.5 / 14.8 cm, ends 2.3 cm off to the side |
| V2 slow_2 | 39 m path | 16.3 / 16.4 cm, ends 0.2 cm from the start |
| V2 slow_3 | recording cut short | can't be recovered |

Quick pushes are accurate to within about 1.5 cm. Slow pushes are much better than before but still less accurate than quick ones.

## Checklist for recording a good test

- Restart the GUI after any code update so it uses the new code.
- After recording starts, hold the board still for about 2 seconds before the first push.
- Pause for at least half a second between pushes.
- Disconnect and reconnect the board before you reach about 30 seconds of total recording.
- Pushes that take 1 to 2 seconds give better results than slow 4 to 5 second pushes.
- Check the log for lines containing "WARNING". They now flag short stillness, leftover samples and cut-off recordings.

## Still open

- **Board memory:** the board's memory isn't erased between recordings. Erasing it automatically would mean rebooting the board before each recording, which adds about 10 to 20 seconds per board and needs testing with the boards.
- **Untested warning:** the new short-recording warning hasn't been tried with the boards yet.
- **Limited testing:** all tests so far used the left board pushed in a straight line along a table. The right board, both boards together, lifting, and long continuous movement haven't been tested.
- **Slow pushes:** these are still less accurate. For example, slow_1's first push reads 16.5 cm.
- **Git:** some compiled cache files (`.pyc` files in `__pycache__`) are tracked in Git and change every time the scripts run. Leave them out of commits.

## For reference: what changed in the code

- `process_position.py`
  - Stricter rules for deciding the board has stopped.
  - Weaker tilt correction while the board is moving.
  - New correction for the tilt error at each stop (`TILT_FIX`, can be switched off).
  - Fix for the impact-detection crash.
- `process_orientation.py`
  - Accepts a shorter still period at the start (minimum 0.3 s).
  - Removes leftover samples from the previous recording.
- `record_two_metawear.py`
  - Warns when the downloaded data is much shorter than the recording.
