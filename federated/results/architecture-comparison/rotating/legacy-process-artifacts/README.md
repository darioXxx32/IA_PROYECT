# Archived rotating-process artifacts

These checkpoints and node journals were generated during implementation before artifact output was separated from the prepared data directory. They were moved here without deletion so `prepared/` now contains only the reproducible manifests and partitions.

The journal for run `d1be3408098e` is an incomplete first attempt interrupted while diagnosing a lock held across round handoff. Do not use it as a completed result. The completed smoke results have corresponding JSON files in the parent `rotating/` directory (`baef0171ff6b`, `73e0a233df4b`, and `1f3322a17490`). The final matched comparison is run `b5445fee97c9`; its checkpoints and journals are now stored directly under `rotating/global-checkpoints/`, `rotating/worker-checkpoints/`, and `rotating/node-events/`.
