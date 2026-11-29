# Frame Shift: Hand-Framed Region Filters (20-minute video)

Recorded video, at most 20 minutes. Requirements covered: goal (slides 2–3), approach and design (4–9), result sequences (10–12), one more month (13). Keep your faces visible in a corner of the recording, as the assignment requires.

**Total speaking time: about 19:15.** Speaker A = Taiyu, Speaker B = partner (swap freely).

| Slide | Title | Speaker | Time |
|---|---|---|---|
| 1 | Title | Speaker A (Taiyu) | 0:00 – 0:30 |
| 2 | Goal | Speaker A (Taiyu) | 0:30 – 1:45 |
| 3 | Problem statement and requirements | Speaker A (Taiyu) | 1:45 – 2:45 |
| 4 | System overview | Speaker A (Taiyu) | 2:45 – 4:00 |
| 5 | Step 1: hand landmarks | Speaker A (Taiyu) | 4:00 – 5:45 |
| 6 | Step 2: tracking | Speaker A (Taiyu) | 5:45 – 7:30 |
| 7 | Step 3: corner order and bowtie | Speaker A (Taiyu) | 7:30 – 9:00 |
| 8 | Step 4: soft mask and ROI compositing | Speaker B (Partner) | 9:00 – 10:45 |
| 9 | Step 5: filters | Speaker B (Partner) | 10:45 – 12:30 |
| 10 | Results: demo sequences | Speaker B (Partner) | 12:30 – 15:00 |
| 11 | Speed | Speaker B (Partner) | 15:00 – 16:15 |
| 12 | Limitations | Speaker B (Partner) | 16:15 – 17:15 |
| 13 | With one more month | Speaker B (Partner) | 17:15 – 18:30 |
| 14 | What we learned | Speaker A (Taiyu) | 18:30 – 19:00 |
| 15 | Thank you | Speaker A (Taiyu) | 19:00 – 19:15 |

---

## Slide 1: Title

*Speaker A (Taiyu) · 0:00 – 0:30 · about 75 words*

Hi everyone, we are Taiyu and [partner's name], and this is our ECE 332 final project, Frame Shift.

The idea is simple. You make a frame with your two hands, the way a photographer frames a shot, and the computer restyles only what is inside that frame, in real time.

In this video we will walk you through our goal, our approach and design, our results, and what we would do with one more month.

## Slide 2: Goal

*Speaker A (Taiyu) · 0:30 – 1:45 · about 150 words*

Let's start with the goal.

Photographers and filmmakers often make a rectangle with their thumbs and index fingers to frame a shot. We wanted to turn that gesture into a computer vision interface.

When both hands are in view, the four fingertips, that is the two thumb tips and the two index fingertips, become the corners of a region. Everything inside that region gets a visual filter, and everything outside stays untouched. On the right you can see an example: the cyberpunk filter is applied only inside the four corners.

The frame moves, stretches and rotates with your hands, so the region of interest is controlled entirely by gesture, with no mouse and no keyboard.

This is in the spirit of the FingerCursor project from the project list, where fingertips are detected and tracked to control something. But instead of moving a cursor, our fingertips define a region of interest.

## Slide 3: Problem statement and requirements

*Speaker A (Taiyu) · 1:45 – 2:45 · about 120 words*

More formally, our problem is this: given a live webcam stream, locate the thumb tip and index fingertip of both hands in every frame, connect them into a polygon, and composite a filtered version of the image inside that polygon.

To make it feel good to use, we set four requirements.
First, real time: it has to run smoothly on a normal laptop CPU.
Second, stability: the corners should not jitter or flicker, even though detections are noisy.
Third, it should follow the user's intent, including when the hands rotate or cross.
And fourth, clean edges: the border between filtered and unfiltered pixels should look smooth, not jagged.

Each step of our pipeline exists to serve one of these requirements.

## Slide 4: System overview

*Speaker A (Taiyu) · 2:45 – 4:00 · about 129 words*

Here is the whole system at a glance.

Each webcam frame is mirrored, so it feels like a mirror, and resized to 1280 pixels wide. Then five steps run on every frame.

One: MediaPipe's hand landmarker finds both hands and gives us 21 keypoints per hand.
Two: a small tracker keeps the four fingertips consistent from frame to frame and smooths them.
Three: we decide the order in which to connect the four points, which defines the polygon.
Four: we turn the polygon into a soft mask.
Five: we run the selected filter on that region and blend it back into the frame using the mask.

The whole program is about 300 lines of Python, using only OpenCV, NumPy and MediaPipe. Let's go through the steps one by one.

## Slide 5: Step 1: hand landmarks

*Speaker A (Taiyu) · 4:00 – 5:45 · about 190 words*

Step one is hand landmark detection. We use Google's MediaPipe Hand Landmarker, which is a two-stage pipeline.

The first stage is a palm detector, a single-shot detector that finds hand bounding boxes. Detecting palms instead of whole hands is easier, because a palm is roughly rigid and compact, while fingers can take almost any shape.

The second stage crops each hand and runs a landmark regression network that outputs 21 keypoints: the wrist plus four points along each finger.

In video mode, MediaPipe uses the landmarks from the previous frame to predict where the hand is now, so it does not need to run the palm detector on every frame. That is a big part of why it is fast enough for real time.

Out of the 21 points, we only need two per hand: point 4, the thumb tip, and point 8, the index fingertip, shown in pink. So two hands give us exactly four corners.

We ask for at most two hands and use a confidence threshold of 0.5 for detection, presence and tracking. The model file is about 7.5 megabytes and downloads automatically on the first run.

## Slide 6: Step 2: tracking

*Speaker A (Taiyu) · 5:45 – 7:30 · about 221 words*

Step two is tracking. MediaPipe returns the hands in no particular order, so first we sort the two hands left to right and arrange the four tips as: hand A thumb, hand A index, hand B index, hand B thumb.

But sorting alone is not enough. When the hands cross, the left-right order flips, and the corners would suddenly swap. So our tracker compares the new detection with the previous frame under two hypotheses: keep the order, or swap the two hands. We choose whichever gives the smaller total distance. Within one hand, which point is the thumb and which is the index comes from MediaPipe, so we never swap those.

Next we smooth each corner with an exponential moving average: the new position is 0.5 times the old position plus 0.5 times the detection. The chart shows the idea on a simulated fingertip trajectory. The gray line is the noisy detection and the cyan line is our smoothed output. Smoothing removes jitter, at the cost of a small lag.

Two more rules make it robust. If a hand disappears for up to 8 frames, we keep the last position instead of flickering. And if the corners jump by more than a quarter of the image diagonal, we treat it as a new appearance and reset instead of slowly sliding over.

## Slide 7: Step 3: corner order and bowtie

*Speaker A (Taiyu) · 7:30 – 9:00 · about 195 words*

Step three decides how to connect the four points.

Our first version sorted the points by their angle around the center. That always gives a simple, non-crossing quadrilateral, which you see on the right. But it ignores which finger is which. When the user flips or crosses one hand, the angle sort silently rearranges the corners, and the frame no longer matches what the hands are doing.

So in our current version we connect the points by finger identity: thumb A, index A, index B, thumb B, and back. When the two hands mirror each other, this is a normal quadrilateral. When one hand is flipped, two edges cross and we get a bowtie, two triangles meeting at a point, shown on the left. That is exactly what the hands are drawing.

One subtle bug we hit here: we skip regions that are too small, using an area threshold. But OpenCV's contourArea of a bowtie is close to zero, because the two triangles have opposite orientation and their signed areas cancel. So we measure the area by counting the filled pixels in the mask instead.

Now [partner's name] will explain how we render the filter.

## Slide 8: Step 4: soft mask and ROI compositing

*Speaker B (Partner) · 9:00 – 10:45 · about 166 words*

Thanks. Step four turns the polygon into pixels.

We rasterize the polygon with cv2.fillPoly, which correctly fills both triangles of a bowtie. But a hard binary mask gives a jagged, stair-step edge, which you can see in the zoom on the left.

So we blur the mask with a Gaussian whose sigma is half the feather width. The default feather width is 9 pixels. That gives a soft alpha mask between 0 and 1, and the output is a per-pixel alpha blend: alpha times the filtered pixel, plus one minus alpha times the original pixel. The middle zoom shows the feathered edge, which looks much more natural.

For efficiency, we do not filter the whole frame. We take the bounding rectangle of the polygon, pad it by twice the feather width so the blurred edge is not cut off, and run the filter only on that region of interest, the yellow box on the right. Expensive filters only pay for the pixels they can actually affect.

## Slide 9: Step 5: filters

*Speaker B (Partner) · 10:45 – 12:30 · about 203 words*

Step five is the filters themselves. Every filter has the same interface: it takes an image patch and returns a patch of the same size. So all filters plug into the compositing step in the same way, and the number keys 1 to 4 switch between them live.

Filter 1 is a simple color inversion, our baseline.

Filter 2, Hacker, equalizes the histogram, turns the patch into a dark green monochrome, draws Canny edges in bright green, and adds falling "digital rain" characters and scanlines.

Filter 3, Cyberpunk, maps brightness through a custom color lookup table from deep blue to magenta to cyan, makes edges glow by blurring colored Canny edges, shifts the red and blue channels for a chromatic aberration effect, and adds random glitch bands.

Filter 4, Comic, flattens textures with a bilateral filter, quantizes brightness into a few levels, adds halftone dots whose size grows with darkness, and draws thick black outlines with adaptive thresholding.

The animations, like the rain and the glitches, are computed from the current time, so the filters need no state. And most of what you see is built from techniques we covered in class: histogram equalization, edge detection, morphology, smoothing filters, color spaces and thresholding.

## Slide 10: Results: demo sequences

*Speaker B (Partner) · 12:30 – 15:00 · about 185 words*

Now let's look at the results. [Start the demo recording here and narrate over it.]

First, both hands come into view and form a frame. As soon as both hands are detected, the filter appears inside the four fingertips, and the rest of the image stays normal.

Now we move the frame around, make it bigger and smaller, and rotate it. The corners follow the fingertips smoothly, without jitter.

Here we flip one hand. Because we connect the corners by finger identity, the frame turns into a bowtie instead of jumping into a different shape.

Next we switch filters with the number keys: invert, hacker, cyberpunk, and comic. Notice the animated rain and glitch effects inside the frame.

Here one hand briefly leaves the view. The frame holds for a few frames, then disappears cleanly instead of flickering.

Finally, this is the debug view, toggled with the D key. It shows all 21 landmarks per hand, with the thumb and index tips in red, and the status bar shows the frame rate. On our laptop the program runs at about [fill in] frames per second.

## Slide 11: Speed

*Speaker B (Partner) · 15:00 – 16:15 · about 158 words*

Let's look at speed. This chart compares the time to filter and composite one 1280 by 720 frame when we filter the whole frame versus only the region of interest. In this test the frame's bounding box covers about 47 percent of the image. These numbers were measured on a test machine, not our laptop, so the absolute values are only indicative.

For the heavier filters, processing only the region of interest roughly halves the cost, which matches the area of the box. The comic filter goes from 88 to 42 milliseconds, for example.

There is an interesting exception. For inversion, the region-of-interest path is actually slower, about 9 milliseconds instead of under one. The filter itself is nearly free, so the cost is dominated by compositing: building and blurring a full-frame mask and blending in floating point. That tells us the next optimization: build and blur the mask only inside the box, not over the whole frame.

## Slide 12: Limitations

*Speaker B (Partner) · 16:15 – 17:15 · about 94 words*

Our system also has limitations.

When the hands overlap, one hand hides parts of the other, and the landmarks become less reliable.
Fast movements cause motion blur, and the smoothing adds a little lag, so there is a trade-off between stability and responsiveness.
The frame only exists when both hands are visible.
The heavier filters, like comic, take tens of milliseconds and lower the frame rate.
Lighting matters too: in dim light, detection confidence drops.
And so far our evaluation is qualitative. We have not yet measured fingertip error or jitter against ground truth.

## Slide 13: With one more month

*Speaker B (Partner) · 17:15 – 18:30 · about 140 words*

So, what would we do with one more month?

Our top priority is an AI style-transfer filter: a small feed-forward style transfer network, like Johnson and colleagues' fast neural style, applied only inside the frame. Because it runs only on the region of interest, a compact model exported to ONNX or Core ML could stay close to real time.

Second, better smoothing. A One Euro filter or a Kalman filter would smooth strongly when the hands are still and react quickly when they move, which fixes our lag-versus-jitter trade-off.

Third, gesture commands: for example, a pinch to switch filters or to freeze and save what is inside the frame.

Fourth, speed: build the mask only inside the box, and run hand detection asynchronously.

And fifth, a quantitative evaluation: label fingertips in recorded videos and measure error, jitter and frame rate.

## Slide 14: What we learned

*Speaker A (Taiyu) · 18:30 – 19:00 · about 67 words*

To wrap up, three things we learned.
First, a learned detector and classical image processing work very well together: the network finds the hands, and simple, well-understood operations do the rest.
Second, small details decide whether an interface feels good: correspondence, smoothing, holding through dropouts, and soft edges.
And third, the course gave us the toolbox: almost every filter is built from operations we studied this quarter.

## Slide 15: Thank you

*Speaker A (Taiyu) · 19:00 – 19:15 · about 20 words*

Thank you for watching. Our code is in the project submission, and we are happy to answer questions in class.

