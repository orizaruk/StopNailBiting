# Nail-Biting Detector Rewrite Ideas

## Goal

Detect nail-biting events from a webcam with high sensitivity and few false alerts. Treat this as an event-detection problem over a short time window, rather than an independent decision for every frame.

## Proposed Pipeline

1. Run MediaPipe face and hand tracking on the webcam stream.
2. Use inexpensive geometry to identify candidate hand-near-mouth moments.
3. Keep a rolling buffer of roughly 1-3 seconds around each candidate.
4. Classify the buffered sequence using landmark motion, an RGB mouth-and-hand crop, or both.
5. Smooth predictions over time and apply hysteresis before starting or ending an event.

## Better Geometric Features

The current mouth-polygon intersection can become one feature rather than the final decision. Useful measurements include:

- Distance from each fingertip to the mouth boundary, normalized by face size.
- Whether the fingertip or distal finger segment intersects an expanded mouth region.
- Finger direction and whether the fingertip is pointing toward the mouth.
- Fingertip movement toward and away from the mouth.
- Time spent close to the mouth.
- Which finger is involved and the orientation of the hand.
- Mouth opening or movement while the finger is present.
- Landmark confidence, missing landmarks, and short occlusions.

Smooth noisy landmarks and preserve brief tracking failures instead of immediately ending an event.

## Learned Temporal Classifier

Start with a lightweight model over short sequences of MediaPipe-derived features:

- A simple baseline using aggregated features with logistic regression, Random Forest, or XGBoost.
- A 1D CNN or GRU if frame-by-frame motion provides a meaningful improvement.
- A sequence length around 1-3 seconds, sampled at a modest frame rate.

This should be fast on CPU and require less labeled data than an end-to-end video model.

## RGB Model

For candidate moments, crop a region containing the mouth and relevant fingers. A pretrained image backbone can encode each crop, followed by a small temporal classifier. This can capture details MediaPipe misses, including nail contact, finger pose, mouth shape, and partial occlusion.

The eventual strongest design may fuse:

- MediaPipe landmark and motion features.
- Visual features from the mouth-and-hand crop.

Do not train a visual backbone from scratch; fine-tune a pretrained model.

## Dataset Collection

Record continuous webcam sessions and label event intervals. Include real biting events as well as deliberately collected hard negatives:

- Touching or scratching the lips.
- Resting the chin on a hand.
- Eating or drinking.
- Touching the nose or face.
- Holding a pen near the mouth.
- Picking teeth.
- Covering a cough or yawn.
- Examining a fingernail.
- Keeping a finger near the mouth without biting.

Store uncertain cases separately rather than forcing every example into a positive or negative class.

Keep training, validation, and test sets separated by recording session. Do not randomly split neighboring frames, because that would leak nearly identical images into every set and exaggerate performance.

An active-learning workflow could save uncertain candidate clips locally for later review and labeling.

## Evaluation

Evaluate complete events rather than relying on per-frame accuracy:

- Percentage of real biting events detected.
- False alerts per hour.
- Precision of alerts.
- Detection delay.
- Performance on held-out days, lighting conditions, clothing, camera positions, and rooms.

## Suggested Development Order

1. Build a clean webcam, tracking, rolling-buffer, and event-state architecture.
2. Improve the geometry with normalized distances, finger direction, dwell time, and smoothing.
3. Add recording and labeling tools.
4. Establish a fixed held-out test set from different days.
5. Train a lightweight temporal landmark classifier.
6. Train a personalized image classifier on mouth-and-hand crops as a separate experiment.
7. Add RGB temporal features if the single-image or landmark models plateau.
8. Compare geometry-only, landmark-learning, image-only, and fused models on the same test sessions.

## Privacy

Prefer local processing and local storage. If possible, retain only candidate clips or cropped regions needed for training, and make retention/deletion behavior explicit.
