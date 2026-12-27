# Wildfire timings

The paper reports the mean time for a full regularization path over five runs on one core. For NPDHG and forward-backward splitting, the timing includes the matrix norm used to set the step size.

The [fit scripts](../1_fits/) compute those norms before starting their timers. The times printed by [reproduce_results](../../reproduce_results.m) therefore exclude that work. The benchmark drivers and timing table remain unimplemented.
