# Third-party notices

- [ByteTrack](https://github.com/FoundationVision/ByteTrack): local tracker subset and GatingNet modifications in `ByteTrack-main/`. The source snapshot retains its [MIT license](ByteTrack-main/LICENSE).
- [OC-SORT](https://github.com/noahcao/OC_SORT): local tracker subset and GatingNet modifications in `OC_SORT-master/`. The snapshot retains its [MIT license](OC_SORT-master/LICENSE) and in-file attributions, including the FilterPy-derived Kalman filter. See [FilterPy notice](OC_SORT-master/FILTERPY_LICENSE).
- TrackEval, FilterPy, PyTorch and other dependencies are installed separately and are governed by their own licenses. No dataset, detector checkpoint, or third-party Python wheel is distributed here.

The local tracker copies are snapshots, not pristine upstream repositories. The workspace does not identify their upstream commit IDs; do not replace the adapters or tracker files with unpinned upstream code and expect identical results.
