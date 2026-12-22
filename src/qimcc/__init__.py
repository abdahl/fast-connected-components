"""qimcc: exact, scalable connected-component labelling and region properties for 3-D volumes.

    import qimcc
    res = qimcc.label(mask)                                   # numpy in, numpy labels + table out
    res = qimcc.label("mask.zarr", "labels.zarr", properties="full", intensity="grey.zarr")
    df  = qimcc.regionprops("labels.zarr", intensity="grey.zarr")
    res = qimcc.label("scan.ome.zarr", "labels.zarr", threshold=120)     # or label_value=3; no stored mask
    qimcc.export_ome_zarr("scan.ome.zarr", volume)            # same data type at every pyramid level
    est = qimcc.estimate("mask.zarr")                         # time / memory / disk before running

The same blockwise engine runs in one process (threads) or as cluster array jobs (qimcc run ...).
"""
__version__ = "0.1.0"

from ._api import LabelResult, estimate, label, regionprops  # noqa: E402
from ._export import export_ome_zarr  # noqa: E402
from .verify import same_partition  # noqa: E402

__all__ = ["label", "regionprops", "estimate", "export_ome_zarr", "same_partition", "LabelResult", "__version__"]
