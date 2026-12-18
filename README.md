# GaussTrace core method code

This directory contains the core method modules for **GaussTrace: Persistent 3D Trajectories for Dynamic Gaussian Reconstruction from Monocular Video**.
It exposes the method-specific operations used in the paper, not a runnable end-to-end release or a package that independently reproduces the paper tables.

## Paper-to-code map

| Paper module | Equations | File | Main interfaces |
| --- | --- | --- | --- |
| Trajectory-Basis Motion Modeling (TBMM) | (5)--(7) | `gausstrace/tbmm.py` | `group_trajectory_bases`, `TrajectoryBasisMotion` |
| Motion-Aware Routing and Temporal Coreset (MRTC) | (8)--(11) | `gausstrace/mrtc.py` | `compile_tristate_routing`, `dominant_basis_component`, `select_temporal_coreset`, `project_temporal_controls` |
| Progressive Gaussian Optimization (PGO) | (12)--(15) | `gausstrace/pgo.py` | `ProgressiveSchedule`, `stage_a_loss`, `stage_b_loss` |

The released OmniX checkpoint supplies `K=516` frozen trajectory bases.  The reported configuration fixes `G=32` correction groups, tri-state thresholds `0.10/0.65`, a five-tap binomial smoother, and PCA retaining `99.5%` of descriptor variance.  The compact modules keep dimensions explicit at their interfaces so the tensor contracts can be inspected independently of a checkpoint.

The reported optimization schedule uses 4,000 Stage-A and 3,000 Stage-B updates.  The temporal-selector noise multiplier is $\eta=1.0$; its fixed-camera complete-sequence sweep on NVIDIA Balloon1 is reported in the appendix.  The reconstruction mixture uses $\lambda_{\ell_1}=0.8$ and $\lambda_{\mathrm{ssim}}=0.2$; the remaining reported weights are $\lambda_{\mathrm{shape}}=10^{-2}$, $\lambda_{\mathrm{opacity}}=\lambda_{\mathrm{cam}}=10^{-3}$, $\lambda_{\mathrm{smooth}}=10^{-2}$, $\lambda_{\mathrm{reg}}=\lambda_{\mathrm{motion}}=10^{-4}$, $\eta_{\mathrm{shared}}=0.5$, and $\varepsilon_q=10^{-6}$.  This code supplement exposes the corresponding release contract and losses, while the training loop, renderer, and dataset adapters remain outside its intended scope.

## Scope

The supplied modules show how frozen feed-forward priors are compiled into the three paper contributions: fixed trajectory-basis grouping and residual motion decoding (TBMM), tri-state motion gates and temporal coreset selection (MRTC), and the Stage-A/Stage-B loss and parameter-release logic (PGO).  In the reported order, Stage A first stabilizes topology; the caller then associates current Gaussians with frozen canonical priors, compiles routing and basis groups, and constructs the coreset for long videos before Stage B.

The following infrastructure is deliberately omitted: data preparation, OmniX inference/export, the Gaussian renderer, topology adaptation, the full optimizer loop, datasets, checkpoints, evaluation scripts, training records, machine configuration, and third-party baselines.
Those pieces are outside the compact method supplement.
Consequently, these files are for code inspection and method verification, not for end-to-end execution.

## Tensor conventions

`T` denotes timestamps, `N` persistent Gaussians, `K` frozen trajectory bases, and `G` fixed correction groups.
Points and translations use world coordinates; rotations act on column-vector points, consistent with $\mu_{t,i}=A_{t,i}\mu_{0,i}+b_{t,i}$ in the paper.

- `basis_rotation_6d`: `[T, K, 6]`; `basis_translation`: `[T, K, 3]`; `basis_token`: `[K, D]` or `[T, K, D]` frozen token descriptors used only during TBMM grouping.  TBMM forms its grouping descriptor from rotations and translations relative to canonical frame 0.
- `interpolation_weight`: `[N, K]`, non-negative and row-normalized; the frozen sparse interpolation matrix $a_{i,k}$.
- `reference_center`: `[N, 3]`; `prior_center`: `[T, N, 3]`.
- `point_group_weight`: `[N, G]`, non-negative and row-normalized; the compiled group weight $\rho_{i,g}$.
- `point_dynamic_score` and `motion_gate`: `[N]`, with values in `[0,1]`; `component_id` is the dominant native-basis assignment derived from `interpolation_weight` for MATC.
- `local_residual`: `[T, N, 3]`; `group_translation`: `[T, G, 3]`; and `confidence`: `[T, N]`.

## Reading order

Begin with `tbmm.py` for the frozen trajectory prior and grouped translation correction.  Call `group_trajectory_bases` only after Stage-A association, passing the fixed dynamic-state support from tri-state routing.
Then read `mrtc.py` for three-state routing, the descriptor used to select representative timestamps, and the post-update interpolation projection that leaves only representative timestamps independently controllable.
Finally, `pgo.py` states the Stage-A release of appearance, shape, opacity, and camera parameters, and the additional motion corrections and regularizers used in Stage B.
Inline docstrings name the corresponding paper equations and distinguish frozen priors from learnable corrections.

`requirements.txt` records the tensor-library dependencies used by these standalone modules; it is informational and does not imply an end-to-end training command.
