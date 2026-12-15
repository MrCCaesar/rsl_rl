# Enforce mirror symmetry across the full policy distribution

SWAP specifies how the policy mean transforms, but independently learned exploration scales can still give mirrored actions different probabilities. SE models must preserve the full action distribution under task-defined reflections, including after normalization and parameter updates, without relying on data augmentation or a mirror loss.

## Consequences

For diagonal Gaussians, the mean follows the signed action permutation and the standard deviation follows its unsigned permutation. PPO values must be invariant under observation reflection, and SAC action values must be invariant when both observations and actions are reflected. See [issue #1, D01](https://github.com/MrCCaesar/rsl_rl/issues/1#d01).

Even a symmetric sampling distribution can yield asymmetric empirical statistics in a finite batch, as shown in [E04](https://github.com/MrCCaesar/rsl_rl/issues/1/artifacts/6). When observation normalization is enabled, SE models will combine the moments of each batch and its reflection without duplicating samples. Tests will compare against explicitly paired batches, as agreed in [D02](https://github.com/MrCCaesar/rsl_rl/issues/1/artifacts/5).
