# Synthetic crossing

[GlideMOT](../README.md) · [Static view](comparison.png) · [Generate the coordinates](../examples/trace.py)

![Two parcels cross. The same detections drive ByteTrack, ByteTrack with an EMA and ByteTrack with GlideMOT.](comparison.gif)

The outline shows parcel A. The chart shows its horizontal center minus the true center in pixels. Negative values put the estimate to the left. These 77 synthetic frames play at reduced speed, and all three rows share the same clock and main detections.

To reproduce the animation data, run `python examples/trace.py` from the repository root. It prints CSV rows for both objects. The EMA uses a new-measurement weight of 0.767 on the host output, selected on MOT17. This synthetic scene illustrates the interface and is not a benchmark sequence.
