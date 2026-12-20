"""GlideMOT: selective measurement-noise scaling for steadier Kalman outputs in multi-object tracking."""

# The settings of the paper. They were set on MOT17 half-val and used unchanged on all
# hosts and datasets. The paper runs use these settings through experiments/_shared/.
# Applying them is opt-in: the Gated*Track classes default to all gains 0 (the host
# tracker); see glidemot.config and configs/glidemot_paper.yaml.
PAPER_GAINS = {"disp_gain": 6.4, "ovl_gain": 1.0, "r_gain": 2.2}     # λ (signal ①), μ (signal ③), k (signal ②)
PAPER_BYTETRACK_KWARGS = {"min_conf": 0.1, "track_thresh": 0.45,     # ByteTrack host parameters of the paper
                          "match_thresh": 0.8, "track_buffer": 25}
PAPER_CLUSTER_MODE = "owned"                                           # cluster definition of signal ①
PAPER_PROXY = "ioi"                                                    # overlap measure of signal ③
