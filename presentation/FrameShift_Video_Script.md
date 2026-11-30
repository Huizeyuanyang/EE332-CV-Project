# Frame Shift: Hand-Framed Region Filters (20-minute video)

Recorded video, at most 20 minutes. Requirements covered: goal (slides 3–5), approach and design (6–14), result sequences (15–19), one more month (20–21). Keep your faces visible in a corner of the recording, as the assignment requires.

**Total speaking time: about 19:05.** Speaker A = Taiyu, Speaker B = partner (swap freely).

| Slide | Title | Speaker | Time |
|---|---|---|---|
| 1 | Title | Speaker A (Taiyu) | 0:00 – 0:25 |
| 2 | Outline | Speaker A (Taiyu) | 0:25 – 0:45 |
| 3 | Section 01: Goal | Speaker A (Taiyu) | 0:45 – 0:50 |
| 4 | Goal | Speaker A (Taiyu) | 0:50 – 1:55 |
| 5 | Problem statement | Speaker A (Taiyu) | 1:55 – 2:40 |
| 6 | Section 02: Approach | Speaker A (Taiyu) | 2:40 – 2:45 |
| 7 | Five steps on every frame | Speaker A (Taiyu) | 2:45 – 3:50 |
| 8 | Step 1: hand landmarks | Speaker A (Taiyu) | 3:50 – 5:10 |
| 9 | Step 2: keeping corner identity | Speaker A (Taiyu) | 5:10 – 6:15 |
| 10 | Step 2: One Euro smoothing | Speaker A (Taiyu) | 6:15 – 7:35 |
| 11 | Step 3: connect by finger identity | Speaker A (Taiyu) | 7:35 – 8:55 |
| 12 | Step 4: mask and blend | Speaker B (Partner) | 8:55 – 10:25 |
| 13 | Step 5: filters | Speaker B (Partner) | 10:25 – 12:05 |
| 14 | Section 03: Results | Speaker B (Partner) | 12:05 – 12:10 |
| 15 | Demo recording | Speaker B (Partner) | 12:10 – 14:00 |
| 16 | Result sequence | Speaker B (Partner) | 14:00 – 14:40 |
| 17 | Speed | Speaker B (Partner) | 14:40 – 15:40 |
| 18 | Limitations | Speaker B (Partner) | 15:40 – 16:25 |
| 19 | Section 04: Next steps | Speaker B (Partner) | 16:25 – 16:30 |
| 20 | With one more month | Speaker B (Partner) | 16:30 – 17:40 |
| 21 | What we used from ECE 332 | Speaker A (Taiyu) | 17:40 – 18:25 |
| 22 | What we learned | Speaker A (Taiyu) | 18:25 – 18:55 |
| 23 | Thank you | Speaker A (Taiyu) | 18:55 – 19:05 |

---

## Slide 1: Title

*Speaker A (Taiyu) · 0:00 – 0:25 · about 46 words*

Hi everyone, we are Taiyu and [partner's name], and this is our ECE 332 final project, Frame Shift.

You make a frame with your two hands, the way a photographer frames a shot, and the computer restyles only what is inside that frame, in real time.

## Slide 2: Outline

*Speaker A (Taiyu) · 0:25 – 0:45 · about 38 words*

The talk has four parts. First, the goal and the problem we set ourselves. Second, our approach, step by step. Third, our results: a demo, speed and limitations. And last, what we would do with one more month.

## Slide 3: Section 01: Goal

*Speaker A (Taiyu) · 0:45 – 0:50 · about 5 words*

Let's start with the goal.

## Slide 4: Goal

*Speaker A (Taiyu) · 0:50 – 1:55 · about 127 words*

Photographers and filmmakers often make a rectangle with their thumbs and index fingers to frame a shot. We wanted to turn that gesture into a computer vision interface.

When both hands are in view, the four fingertips, the two thumb tips and the two index fingertips, become the corners of a region. Everything inside that region gets a visual filter, and everything outside stays untouched. On the right, the hacker filter is applied only inside the four corners.

The frame moves, stretches and rotates with your hands, so the region of interest is controlled entirely by gesture, with no mouse and no keyboard. It is in the spirit of the FingerCursor project from the project list, but instead of moving a cursor, our fingertips define a region.

## Slide 5: Problem statement

*Speaker A (Taiyu) · 1:55 – 2:40 · about 81 words*

More formally: given a live webcam stream, locate the thumb tip and index fingertip of both hands in every frame, connect them into a polygon, and composite a filtered image inside it.

We set four requirements. Real time on a laptop CPU. Stability, so the corners don't jitter even though detections are noisy. Following the user's intent, even when the hands rotate or cross. And clean edges between filtered and unfiltered pixels. Every step of our pipeline serves one of these.

## Slide 6: Section 02: Approach

*Speaker A (Taiyu) · 2:40 – 2:45 · about 3 words*

Now, our approach.

## Slide 7: Five steps on every frame

*Speaker A (Taiyu) · 2:45 – 3:50 · about 102 words*

Here is the system at a glance. Each webcam frame is mirrored and resized to 1280 pixels wide. Then five steps run on every frame.

One: MediaPipe finds both hands and gives us 21 keypoints per hand.
Two: our tracker keeps the four fingertips consistent over time and smooths them with a One Euro filter.
Three: we decide how to connect the four points into a polygon.
Four: we turn the polygon into a soft, anti-aliased mask.
Five: we filter only the region of interest and blend it back.

It is about 650 lines of Python using only OpenCV, NumPy and MediaPipe.

## Slide 8: Step 1: hand landmarks

*Speaker A (Taiyu) · 3:50 – 5:10 · about 123 words*

Step one is hand landmark detection with Google's MediaPipe Hand Landmarker, a two-stage pipeline.

The first stage is a palm detector, a single-shot detector that finds hand boxes. Palms are easier to detect than whole hands, because a palm is rigid and compact, while fingers can take almost any shape.

The second stage crops each hand and regresses 21 keypoints: the wrist plus four points along each finger. In video mode, MediaPipe predicts the hand box from the previous frame's landmarks, so the palm detector rarely needs to run. That is why it is fast enough for real time.

We only need two points per hand: point 4, the thumb tip, and point 8, the index fingertip. Two hands give exactly four corners.

## Slide 9: Step 2: keeping corner identity

*Speaker A (Taiyu) · 5:10 – 6:15 · about 144 words*

Step two is tracking, and the first problem is identity. MediaPipe returns hands in no particular order, so we sort them left to right and arrange the tips as: hand A thumb, hand A index, hand B index, hand B thumb.

But when the hands cross, the left-right order flips and the corners would suddenly swap. So the tracker compares the new detection with the previous frame under two hypotheses, keep the order or swap the two hands, and picks the one with the smaller total distance. Thumb versus index comes from MediaPipe, so we never swap those.

If a hand drops out, we hold the last frame for up to 6 frames while the effect fades out, instead of flickering. And if the corners jump by more than a quarter of the image diagonal, we treat it as a new appearance and reset.

## Slide 10: Step 2: One Euro smoothing

*Speaker A (Taiyu) · 6:15 – 7:35 · about 155 words*

The second tracking problem is jitter. Raw fingertip detections shake by a few pixels even when your hands are still.

Our first version used an exponential moving average with a fixed weight. That has a basic trade-off: strong smoothing means lag, light smoothing means jitter.

So we switched to the One Euro filter from Casiez and colleagues. It is a low-pass filter whose cutoff frequency rises with speed: cutoff equals a minimum cutoff plus beta times the smoothed speed. When the hand is still, the cutoff is low and jitter is removed. When it moves fast, the cutoff goes up and lag stays small.

The chart is a simulation with our actual parameters on a synthetic trajectory with 3 pixels of noise. Compared with the moving average, the One Euro filter has less than half the jitter when still, 0.6 versus 1.4 pixels per frame, and about 30 percent less error during a fast move.

## Slide 11: Step 3: connect by finger identity

*Speaker A (Taiyu) · 7:35 – 8:55 · about 145 words*

Step three decides how to connect the four points.

Our first version sorted them by angle around the center. That always gives a simple quadrilateral, on the right, but it ignores which finger is which. When the user flips one hand, the corners get silently rearranged, and the frame no longer matches the hands.

Now we connect them by finger identity: thumb A, index A, index B, thumb B. With mirrored hands that is a normal quadrilateral. With one hand flipped, two edges cross and we get a bowtie, on the left, which is exactly what the hands are drawing.

One subtle bug: we skip tiny regions with an area threshold, but OpenCV's contourArea of a bowtie is nearly zero, because the two triangles' signed areas cancel. So we count the filled mask pixels instead.

Now [partner's name] will explain how we render the filter.

## Slide 12: Step 4: mask and blend

*Speaker B (Partner) · 8:55 – 10:25 · about 137 words*

Thanks. Step four turns the polygon into a mask.

A plain binary mask gives jagged, stair-step edges, as in the left zoom, and because corners snap to whole pixels, the edge also shimmers from frame to frame. So we rasterize the polygon with anti-aliasing at sub-pixel precision, four extra bits per coordinate, and then feather it with a 9 by 9 Gaussian. The middle zoom shows the result.

The output is a per-pixel alpha blend: alpha times the filtered pixel plus one minus alpha times the original. Alpha is also scaled by the tracker's visibility, which is how the effect fades out when a hand drops out.

For speed, everything happens inside the frame's padded bounding box, the yellow rectangle on the right. The mask, the filter and the blend never touch the rest of the image.

## Slide 13: Step 5: filters

*Speaker B (Partner) · 10:25 – 12:05 · about 154 words*

Step five is the filters. Each one takes an image patch plus the patch's position on screen, and returns a patch of the same size. Keys 1 to 4 switch between them live.

Invert is our baseline.

Hacker uses CLAHE, local histogram equalization, for contrast, turns the patch green, adds glowing Canny edges, falling character rain and scanlines.

Cyberpunk maps brightness through a custom lookup table from deep blue to magenta to cyan, adds neon edge glow that blends from cyan to magenta, a chromatic aberration shift and random glitch bands.

Comic flattens colors with a bilateral filter and soft posterization, tints the shadows, adds 45-degree halftone dots, draws ink lines with a difference of Gaussians, and offsets the red and blue channels like a misprinted comic.

One detail: the rain, scanlines and halftone dots are anchored to screen coordinates, not to the patch. Otherwise the patterns would swim along whenever the hands move.

## Slide 14: Section 03: Results

*Speaker B (Partner) · 12:05 – 12:10 · about 5 words*

Let's look at the results.

## Slide 15: Demo recording

*Speaker B (Partner) · 12:10 – 14:00 · about 163 words*

[Start the demo recording here and narrate over it.]

Both hands come into view and form a frame. As soon as both are detected, the filter appears inside the four fingertips, and the rest of the image stays normal.

Now we move the frame, make it bigger and smaller, and rotate it. The corners follow the fingertips smoothly, steady when the hands are still and responsive when they move.

Here we flip one hand, and the frame turns into a bowtie instead of jumping to a different shape.

Next we switch filters with the number keys: invert, hacker, cyberpunk, and comic. Notice that the rain and halftone dots stay fixed on the screen while the frame moves.

Here one hand leaves the view. The effect fades out over a few frames instead of flickering.

Finally, the debug view, toggled with D, shows all 21 landmarks per hand and the frame rate. On our laptop it runs at about [fill in] frames per second.

## Slide 16: Result sequence

*Speaker B (Partner) · 14:00 – 14:40 · about 47 words*

This strip summarizes the states you just saw, rendered by our compositing code on a test image: a small frame with the hacker filter, a large frame with cyberpunk, the bowtie when one hand is flipped, and the fade-out after the hands disappear, here at half visibility.

## Slide 17: Speed

*Speaker B (Partner) · 14:40 – 15:40 · about 86 words*

Speed. The chart compares the time to filter and composite one 1280 by 720 frame if we processed the whole frame, versus our region-of-interest approach. Here the box covers about 40 percent of the image. These were measured on a test machine, so absolute numbers are indicative.

Processing only the box makes every filter faster: from about 1.7 times for comic, whose bilateral step already runs on a downscaled copy, up to 3.5 times for hacker and cyberpunk. Cyberpunk drops from about 95 to 27 milliseconds.

## Slide 18: Limitations

*Speaker B (Partner) · 15:40 – 16:25 · about 50 words*

Our system has limitations. When the hands overlap, one hides the other and landmarks degrade. Fast motion causes blur, and detection itself adds some latency. The frame needs both hands. Heavy filters still cost tens of milliseconds. Dim light lowers detection confidence. And our evaluation so far is mostly qualitative.

## Slide 19: Section 04: Next steps

*Speaker B (Partner) · 16:25 – 16:30 · about 3 words*

Finally, what's next.

## Slide 20: With one more month

*Speaker B (Partner) · 16:30 – 17:40 · about 131 words*

With one more month, our top priority is an AI style-transfer filter: a small feed-forward network, like Johnson and colleagues' fast neural style, applied only inside the frame. Since it only runs on the region of interest, a compact model exported to ONNX or Core ML could stay close to real time.

Second, latency compensation: predict where the fingertips will be one frame ahead, using the speed the One Euro filter already estimates.

Third, gesture commands, like a pinch to switch filters or to freeze and save what is inside the frame.

Fourth, speed: run hand detection asynchronously and move filters to the GPU.

And fifth, a quantitative evaluation: label fingertips in recorded videos, then measure fingertip error, mask IoU, detection rate in different conditions, and ablations of each design choice.

## Slide 21: What we used from ECE 332

*Speaker A (Taiyu) · 17:40 – 18:25 · about 44 words*

This table maps what we built to what we learned in this course. Detection and keypoints, tracking and temporal filtering, linear and edge-preserving smoothing, histogram processing, edge detection, color spaces, and masking and compositing. Almost every line of our code uses something from class.

## Slide 22: What we learned

*Speaker A (Taiyu) · 18:25 – 18:55 · about 37 words*

Three takeaways. A learned detector and classical image processing work very well together. Small details, like identity, smoothing, anti-aliasing and fading, decide whether an interface feels good. And this course gave us the toolbox to build it.

## Slide 23: Thank you

*Speaker A (Taiyu) · 18:55 – 19:05 · about 12 words*

Thank you for watching. We are happy to answer questions in class.

