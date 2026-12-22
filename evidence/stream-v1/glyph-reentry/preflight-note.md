# Photograph training on the 4090 D

The first disposable hardware check completed four detector updates. On the fifth, PyTorch rejected an operation during backward inside CUDA graph capture. The service exited with code 1 after 23.61 CPU seconds, peak host allocation 9.8 GiB and zero swap. Its private log has SHA-256 `93f1a104bdbfd83569dd48169c535c11bf309d0ca86bba517b3c00873dae3910`. No checkpoint or held answer was produced.

The next check and the fits use eager execution on the same CUDA stream. The [objective, architecture, plan and admission criteria](method.md) remain fixed. The new checks start both models from their initial seeds and discard both states.
