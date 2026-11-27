# Rotating node process logs

Each timestamped directory stores the health response and stdout log from one local smoke attempt. Some directories precede the final matched comparison. `20261121-091028` is the incomplete run stopped during the lock-deadlock investigation and has no completed result JSON; its partial files are retained in `legacy-process-artifacts/`. Completed runs have corresponding `rotating-*.json` result files in the parent directory. The final matched comparison is `b5445fee97c9` with logs under `20261121-092558`.
