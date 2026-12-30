Run stopped after 6 of 210 jobs on 2026-12-23, before any of its results was analysed.

Reason (code review, confirmed by an independent calculation):
1. the r=1 grid of the first submission covers beta in [0, pi/2] and gamma in [0, 2 pi]. With linear terms in the cost, beta has period pi, and the half left out is the one in which the cost falls for small gamma; gamma also stops before the optimum gets a relative phase of pi. The second protocol drew its starts from the same box.
2. the FakeKyoto snapshot has error >= 0.5 on all 144 couplers; FakeSherbrooke has 9 such couplers and the level-1 layout used one of them at 8 qubits.
3. the 35 instances contain 20 distinct Hamiltonians, which the analysis treated as 35 replicates.

Replaced by the current `03_configs/E10.json`.
