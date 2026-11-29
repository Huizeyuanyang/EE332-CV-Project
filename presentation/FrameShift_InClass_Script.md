# Frame Shift: Hand-Framed Region Filters (7-minute in-class talk)

In-class talk, 7 minutes including Q&A. Aim to finish speaking by about 5:00 to leave time for questions. If the room allows, replace the clip on slide 5 with a live demo.

**Total speaking time: about 4:50.** Speaker A = Taiyu, Speaker B = partner (swap freely).

| Slide | Title | Speaker | Time |
|---|---|---|---|
| 1 | Title | Speaker A (Taiyu) | 0:00 – 0:20 |
| 2 | Goal | Speaker A (Taiyu) | 0:20 – 1:00 |
| 3 | How it works | Speaker A (Taiyu) | 1:00 – 2:20 |
| 4 | Two details that mattered | Speaker B (Partner) | 2:20 – 3:20 |
| 5 | Results: four filters, live | Speaker B (Partner) | 3:20 – 4:20 |
| 6 | One more month + thanks | Speaker B (Partner) | 4:20 – 4:50 |

---

## Slide 1: Title

*Speaker A (Taiyu) · 0:00 – 0:20 · about 31 words*

Hi, we are Taiyu and [partner's name]. Our project is Frame Shift: you frame part of the scene with your fingers, and only that part gets a filter, in real time.

## Slide 2: Goal

*Speaker A (Taiyu) · 0:20 – 1:00 · about 63 words*

Our goal was to turn the photographer's framing gesture into an interface. The thumb tips and index fingertips of both hands become the four corners of a region. Inside the region we apply a filter, outside we leave the image alone. The frame moves, stretches and rotates with your hands. The requirements were: real time on a laptop, stable corners, and clean edges.

## Slide 3: How it works

*Speaker A (Taiyu) · 1:00 – 2:20 · about 134 words*

Here is how it works, on every frame.

First, MediaPipe's hand landmarker, a palm detector followed by a landmark network, gives us 21 keypoints per hand. We keep point 4, the thumb tip, and point 8, the index tip.

Second, our tracker keeps the four corners consistent. When the hands cross, we compare "keep" versus "swap the hands" against the previous frame and pick the closer one. Then we smooth with an exponential moving average and hold the last position for up to 8 frames if a hand drops out.

Third, we connect the corners by finger identity, so if you flip a hand, you get a bowtie, which matches what your hands are drawing.

Fourth, we fill the polygon, feather it with a Gaussian blur, and alpha-blend the filtered region over the original.

## Slide 4: Two details that mattered

*Speaker B (Partner) · 2:20 – 3:20 · about 75 words*

Two design details made a big difference.

First, soft edges. A hard mask gives jagged edges, on the left. Blurring the mask gives the smooth transition in the middle.

Second, speed. We only run the filter inside the bounding box of the frame. For our heavier filters that roughly halves the cost. One bug worth mentioning: OpenCV reports almost zero area for a bowtie, because the two triangles cancel, so we count mask pixels instead.

## Slide 5: Results: four filters, live

*Speaker B (Partner) · 3:20 – 4:20 · about 58 words*

Here are our four filters: invert, hacker, cyberpunk and comic, built from histogram equalization, Canny edges, lookup tables, bilateral filtering and halftoning.

[Play a 30-second clip, or do the live demo: frame, move, flip a hand into a bowtie, switch filters with keys 1 to 4.]

It runs at about [fill in] frames per second on our laptop.

## Slide 6: One more month + thanks

*Speaker B (Partner) · 4:20 – 4:50 · about 50 words*

With one more month, we would add an AI style-transfer filter that runs only inside the frame, replace our smoothing with a One Euro or Kalman filter, add gestures to switch filters or capture the frame, and measure accuracy and jitter quantitatively. Thank you, we are happy to take questions.

---

## Likely questions (about 2 minutes of Q&A)

**Q: Why MediaPipe instead of skin-color segmentation or contours?**

We wanted robustness to background, lighting and hand pose. Skin-color segmentation fails on skin-colored backgrounds and cannot tell fingers apart; the landmark model gives each fingertip an identity, which we need to connect the corners correctly.

**Q: How do you handle the two hands swapping?**

The tracker compares two hypotheses against the previous frame, keep or swap the hands, and picks the smaller total distance. Thumb versus index identity comes from MediaPipe, so it is never swapped.

**Q: Why not a Kalman filter?**

An exponential moving average was the simplest thing that removed jitter. Its fixed lag is a known limitation, so a One Euro or Kalman filter is our first smoothing upgrade.

**Q: How fast is it?**

[Fill in your laptop's FPS.] Filtering only the bounding box roughly halves the cost of the heavy filters.

**Q: What happens with one hand?**

The frame needs all four corners, so with one hand there is no frame. A short dropout of up to 8 frames is bridged by holding the last position.
