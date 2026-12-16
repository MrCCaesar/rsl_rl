# GPU checks

RTX A5000, FP32, seed 23, batch 4. Maximum absolute mirror errors at 75c5449:

- SECNN with a 2x2 kernel and stride 2, configured for 6x6, produced 36 features
  for widths 6 and 7. Errors were 5.96e-8 and 1.72 respectively.
- SEMLPModel with paired input and action dimensions 8 and 2 and hidden width 8
  gave 3.73e-8 for actor and 1.18 for policy. The policy invariance error was 5.96e-8.

All applicable pre-commit hooks passed.

After the fix, the same GPU inputs gave 5.96e-8 at width 6 and ValueError at
width 7. Actor and policy errors were both 3.73e-8. TorchScript and the ONNX
wrapper matched the eager CNN on valid inputs and rejected width 7. No exported
ONNX runtime check was performed for the malformed input.

Full pytest on the single GPU passed 330 tests, skipped one and reported 103
warnings. All applicable pre-commit hooks passed.

After the review follow-up, 331 tests passed in 26.59s with 103 warnings.
The NCCL test requires two GPUs and was skipped. Custom value invariance and
TorchScript width rejection both passed. All applicable pre-commit hooks passed.

Final single-GPU run on the same changes passed 331 tests in 26.44s with
103 warnings and the same multi-GPU skip. All applicable pre-commit hooks passed.

Pre-push validation passed 49 CNN and PPO tests, 33 MLP tests and the full
suite (331 passed, one multi-GPU skip in 26.64s). Pre-commit passed each round.
