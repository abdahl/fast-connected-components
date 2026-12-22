# Agent instructions for qimcc

Tested recipes for using qimcc from an agent or a script. Each recipe below is covered by a test in `tests/`.

## Choose the call
- If the volume fits in RAM and you want labels as an array: `qimcc.label(mask)` returns `res.labels` (numpy, uint32) and `res.table` (pandas).
- If the volume is on disk (Zarr or OME-Zarr), write the labels next to it: `qimcc.label(src, "<image>.ome.zarr/labels/<name>")`. With no `out`, only the table is computed.
- To label a grey image or one label of a segmentation, pass `threshold=` or `label_value=`. Do not write a mask first.
- To convert a volume to OME-Zarr, use `qimcc.export_ome_zarr(path, data)`. For segmentations and label images always pass `order=0`.
- For properties of an existing label image, use `qimcc.regionprops(labels, intensity=...)`.
- Before a large run, call `qimcc.estimate(src, threads=N)`. It gives time, peak memory (GiB), run-folder and label sizes (GB). Its constants come from one Mac, so treat the numbers as rough until they are refitted.

## Settings that matter
- `connectivity`: 26 is the default (scipy's `np.ones((3,3,3))`). 6 is face-connected.
- `block=256` is a good default. Peak memory is about `threads × block³ × 16 bytes + 1.1 kB per object`.
- `properties`: `"basic"` is fast. `"full"` adds moments, intensity statistics, surface faces and the Euler number. For the Euler number at 6-connectivity, run `regionprops` on the label image afterwards.
- `run_dir=<folder>` makes a run restartable: call `label` again with the same arguments after a crash. With the default temporary folder, an interrupted run starts over.

## Checking results
- Compare two label images (different block sizes or tools) with `qimcc.same_partition(a, b)["same"]`. Do not compare ids directly: the numbering depends on the block size.
- In memory, `scipy.ndimage.label(mask, np.ones((3,3,3)))` must give the same partition. With one block covering the volume it gives identical numbering too.

## Cluster
- Split a run with `qimcc run init`, then `pass1 --part i/k` (array job), `merge` (one job), then `pass3 --part i/k`.
- `qimcc run status RUN` shows progress. Resubmitting a pass skips the blocks it has already done.
- The merge refuses to start until pass 1 is complete.
- Never submit cluster jobs yourself: the user submits.

## Do not
- Do not pass a grey image without `threshold`: any nonzero value is foreground. `threshold=t` means `data > t`, `(low, high)` means `low < data <= high`.
- Do not expect more than 2³² − 1 objects (uint32 labels).
