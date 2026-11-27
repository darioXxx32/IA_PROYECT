# Peer-to-peer ring gossip simulation

- Status: complete, one run; **simulation only** (all farms executed in one Python process).
- Topology: directed ring with `3` farms; each farm sends its local model state to its successor.
- Round rule: each farm averages its own locally trained weights with the state received from its predecessor (0.5/0.5). The mixing matrix is doubly stochastic for the synchronous ring.
- Matched source partition: `iid`, seed `20261118`, 4 rounds, 2 local epoch(s), shared validation/test manifests.
- Final mean node test accuracy: 0.0342; macro-F1: 0.0140.
- Messages: 12 directed state transfers; estimated raw tensor payload 1,001,808 bytes.
- Final edge RMS parameter disagreement: 0.0016625899.
- Runtime: 26.36 s for this single local run; not a network benchmark.

## Interpretation limits

This prototype demonstrates neighbor-only synchronous model mixing without a central aggregator in the update loop. It is not a networked peer-to-peer service: messages are passed in memory, every farm is assumed available, and stale versions, node churn, timeouts, and recovery are not tested. The final per-farm test evaluations are read by the local experiment runner after training; that post-hoc evaluation does not participate in aggregation. One run is a protocol demonstration, not comparative evidence that ring gossip improves model quality.

## Files

- `gossip-ring-results.json`: configuration, per-round metrics, and endpoint measurements.
- `messages.csv`: directed sender/receiver/version records and estimated payload.
- `checkpoints/`: each farm's local model state after every gossip round.
