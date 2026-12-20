"""Paper settings shared by the experiment drivers. Importing them needs no tracker or dataset."""

from glidemot import PAPER_BYTETRACK_KWARGS, PAPER_CLUSTER_MODE, PAPER_GAINS

# Experimental overrides must leave the package defaults intact.
TRACKER_KWARGS = PAPER_BYTETRACK_KWARGS.copy()
CLUSTER_MODE = PAPER_CLUSTER_MODE
WORK_POINT = PAPER_GAINS.copy()
