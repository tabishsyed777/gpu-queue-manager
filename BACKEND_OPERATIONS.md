# GPU Queue Manager backend operations

Simulation only. Verify workload units and checkpoint storage before large runs. Check queue times, failed jobs and wasted GPU time together. Do not use the simulator as a live cluster controller.

## Release checks

Run the repository test suite on an isolated staging copy. Confirm startup with the intended environment, exercise the changed path and inspect logs for failures. Record the deployed revision and monitor errors, latency and storage usage. Keep the public sample site separate from private data.

## Recovery

Stop new writes, preserve logs and snapshot persistent state. Restore the previous application revision and configuration in staging. Reconcile writes since the snapshot before restoring data or accepting traffic. Verify the original failing case before retrying the release.
