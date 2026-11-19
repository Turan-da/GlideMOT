# GlideMOT

Official implementation of the paper

**GlideMOT: Selective Measurement-Noise Scaling for Steadier Kalman Outputs in Multi-Object Tracking**

Jinpeng Zhang, Nanlin Kuang, and Quan Liang
School of Computer and Data Science, Fujian University of Technology

GlideMOT is a plug-in for tracking-by-detection multi-object trackers. It changes only the measurement-noise covariance of the tracker's Kalman filter, enlarging it for each matched detection from three signals: candidate-cluster dispersion, consistency-gated detection confidence, and overlap with neighbouring boxes. It has no trainable parameters.

## Status

The paper is under review. The code will be released here upon acceptance.

## Release plan

- [ ] GlideMOT plug-in for the BoxMOT implementations of ByteTrack, BoT-SORT and OC-SORT
- [ ] RJ / Lag evaluation scripts
- [ ] Pre-exported detection pools used in the experiments
- [ ] Result files and run commands for MOT17, MOT20 and DanceTrack

For questions, please open an issue.
