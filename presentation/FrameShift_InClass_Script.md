# Frame Shift: Hand-Framed Region Filters (7-minute in-class talk)

In-class talk, 7 minutes including Q&A. Finish speaking by about 5:00 to leave time for questions. If the room allows, replace the clip on slide 5 with a live demo.

**Total speaking time: about 4:50.** Speaker A = Taiyu, Speaker B = partner (swap freely).

| Slide | Title | Speaker | Time |
|---|---|---|---|
| 1 | Title | Speaker A (Taiyu) | 0:00 – 0:20 |
| 2 | Goal | Speaker A (Taiyu) | 0:20 – 1:00 |
| 3 | How it works | Speaker A (Taiyu) | 1:00 – 2:15 |
| 4 | Three details that mattered | Speaker B (Partner) | 2:15 – 3:20 |
| 5 | Four filters, live | Speaker B (Partner) | 3:20 – 4:20 |
| 6 | Next steps + thanks | Speaker B (Partner) | 4:20 – 4:50 |

---

## Slide 1: Title

*Speaker A (Taiyu) · 0:00 – 0:20 · about 31 words*

Hi, we are Taiyu and [partner's name]. Our project is Frame Shift: you frame part of the scene with your fingers, and only that part gets a filter, in real time.

## Slide 2: Goal

*Speaker A (Taiyu) · 0:20 – 1:00 · about 60 words*

We wanted to turn the photographer's framing gesture into an interface. The thumb tips and index fingertips of both hands become the four corners of a region. Inside, we apply a filter; outside, we leave the image alone. The frame moves, stretches and rotates with your hands. Our requirements were real time on a laptop, stable corners, and clean edges.

## Slide 3: How it works

*Speaker A (Taiyu) · 1:00 – 2:15 · about 103 words*

Every frame goes through five steps.

First, MediaPipe's hand landmarker, a palm detector followed by a landmark network, gives 21 keypoints per hand. We keep the thumb tip and index tip.

Second, our tracker keeps the four corners consistent: when the hands cross, it compares "keep" versus "swap the hands" against the previous frame. Then a One Euro filter smooths the corners.

Third, we connect the corners by finger identity, so flipping a hand gives a bowtie that matches what your hands draw.

Fourth and fifth, we build a soft mask, filter only the bounding box, and blend the result over the original.

## Slide 4: Three details that mattered

*Speaker B (Partner) · 2:15 – 3:20 · about 73 words*

Three details made a big difference.

First, smoothing. A One Euro filter adapts its cutoff to the hand's speed: in our simulation it has less than half the jitter of a moving average when still, and less lag when moving.

Second, clean edges. An anti-aliased, sub-pixel mask with Gaussian feathering removes the jagged, shimmering border.

Third, speed. We only filter the frame's bounding box, which made our filters 1.7 to 3.5 times faster.

## Slide 5: Four filters, live

*Speaker B (Partner) · 3:20 – 4:20 · about 59 words*

Here are our four filters: invert, hacker, cyberpunk and comic, built from CLAHE, Canny and difference-of-Gaussians edges, lookup tables, bilateral filtering and halftoning.

[Play a 30-second clip, or do the live demo: frame, move, flip a hand into a bowtie, switch filters with keys 1 to 4.]

It runs at about [fill in] frames per second on our laptop.

## Slide 6: Next steps + thanks

*Speaker B (Partner) · 4:20 – 4:50 · about 46 words*

With one more month, we would add an AI style-transfer filter that runs only inside the frame, predict fingertips ahead to hide latency, add gestures to switch filters or capture the frame, and evaluate accuracy and robustness quantitatively. Thank you, we are happy to take questions.

---

## Likely questions (about 2 minutes of Q&A)

**Q: Why MediaPipe instead of skin-color segmentation or contours?**

We wanted robustness to background, lighting and pose. Skin-color segmentation fails on skin-colored backgrounds and cannot tell fingers apart; the landmark model gives each fingertip an identity, which we need to connect the corners correctly.

**Q: How do you handle the two hands swapping?**

The tracker compares two hypotheses against the previous frame, keep or swap the hands, and picks the smaller total distance. Thumb versus index identity comes from MediaPipe, so it is never swapped.

**Q: Why a One Euro filter and not a Kalman filter?**

The One Euro filter has two intuitive parameters and adapts to speed, which is exactly the jitter-versus-lag trade-off we had. A Kalman filter with a motion model could also predict ahead, which is on our future-work list.

**Q: How fast is it?**

[Fill in your laptop's FPS.] Filtering only the bounding box makes the filters 1.7 to 3.5 times faster than processing the whole frame.

**Q: What happens with one hand?**

The frame needs four corners, so there is no frame with one hand. Short dropouts of up to 6 frames are bridged, and the effect fades out instead of flickering.
