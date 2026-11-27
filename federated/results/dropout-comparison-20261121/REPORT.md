# Planned worker-dropout comparison

The same local fail-stop schedule was used for both HTTP coordination paths.

| Architecture | Failed farm | Aborted round | Last committed version | Outcome |
|---|---|---:|---:|---|
| Fixed | farm-3 | 2 | 1 | farm-3 returned HTTP 503 on Fit round 2 |
| Rotating | farm-3 | 2 | 1 | farm-3 returned HTTP 503 on Fit round 2 |

## Interpretation

This is a controlled process-failure test on one workstation using loopback HTTP. It checks whether the round barrier prevents a partial worker response from being committed. It does not measure recovery, retries, leader election, consensus, multi-host networking, or model quality. The rotating path requires all farms and has no re-election; the fixed path also aborts when its required worker response is missing. A last committed version of 0 means the failure occurred before any round was committed.

## Reproduction artifacts

- [Fixed run JSON](fixed/dropout-fixed-f5723f0e6dc4.json)
- [Rotating run JSON](rotating/dropout-rotating-8ae1fa75f97c.json)
- [Launcher logs](driver-logs/20261121-104439)
- [Combined JSON](dropout-comparison-latest.json)
