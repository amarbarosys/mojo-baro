# Kernel amar_moe_down_q6k

Source kernels/moe.mojo. Registry roles: serve/registry.mojo, bench/bench_moe_q6k_rows.mojo, kernels/test_moe_rows.mojo. Default path: in registry.
Callers: . Tests naming it: 0.
ISA, max over instances in 4 receipts: vgpr 33, sgpr 24, vgpr spills 0, sgpr spills 0, LDS bytes 0, scratch bytes 0.
Spills: none measured.
Measured in docs/BASELINE.md:
781:random Q6_K bytes): 0 differing bytes against `amar_moe_down_q6k`, **20856 -> 4674 us per launch (0.22x)**; `kernels/test_moe_rows.mojo`
Recent commits on the file:
7f2740a mojo-baro: initial public snapshot
