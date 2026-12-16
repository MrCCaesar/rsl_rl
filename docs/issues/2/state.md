# PR 2 mirror equivariance

Both issues reproduced and fixed locally on top of 75c5449. Added custom value
guidance and regression tests for deterministic outputs and CNN width checks.
Final review found no blocking defects. Full suite passed 331 tests with one
multi-GPU skip. All applicable pre-commit hooks passed. See experiments.md for
coverage and decisions.md for custom output semantics. Both fixes are committed. Verify PR 2 checks on the pushed revision.
