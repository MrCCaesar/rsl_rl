# Materialize mirror-equivariant weights for deployment

During training, SE layers derive their weights from shared parameters so every optimizer step preserves the mirror constraints. TorchScript and ONNX export will freeze the expanded weights in standard operators so deployment does not require the training implementation or its weight expansion logic.

Deployment tests must check numerical agreement with the trained model and mirror symmetry, including recurrent state transitions. See [D03](https://github.com/MrCCaesar/rsl_rl/issues/1/artifacts/8).
