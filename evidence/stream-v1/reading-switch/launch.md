# Workstation launch

The three model runs used Python modules in one resident process. The first independent application command exited before loading a reader. The isolated Python process could not find the workstation installation of safetensors. The failure log has SHA-256 `44cb09e7cdafa07f34e6db65ee1dfe9eba21a319205e0461b5e57e8c900e23d4`.

The updated `tools/ilm-ask` and `tools/ilm-open --quick` add the configured user package directory explicitly. They retain isolated mode and do not add the caller's directory to imports. The command-line check from outside the checkout now imports the application.

The [measurement](emit.json) also records the historical, unused shell launcher. Its [exact version](https://github.com/lachlanchen/EquiSymbol/blob/5d193cb32d6ce23255a78746a7a7f5d726cb1c1a/tools/ilm-ask) has SHA-256 `0c12330938023532dc94e903b144b2ca2442fc5dd8002573ed9d8c3c7bc0d559`. The application check binds the revised file separately. No earlier receipt, prediction or score was changed.

The next isolated call reached the optical reader, which opened a relative weight path from a temporary directory (log SHA-256 `33c3fb7ac472884617c3ed26cd9783d39ebb8ca17049d973312349e3ce0b9b56`). The launchers now set the model directory before restoration. File arguments supplied by the caller keep their original working directory. Both startup failures preceded the first answer.

An additional startup attempt exposed a mismatch between two installed tokenizers versions (log SHA-256 `ce4c6a55c441553ea9b3556aa91e4a2bf4f23ab41854711fc280dc46a3921d83`). The explicit site directory now precedes the environment site packages, after the standard library. This restores the original evaluation environment's tokenizers 0.22.2 without changing installed dependencies. It also preceded any predictions.

The first live browser check stopped after the listener opened, before any user requests (log SHA-256 `0297885c54a543e7ec44e03cb5acf186c5356e3958231d3bb1ddcfd7765b3851`). The server was still in the directory used to load optical weights. It now restores the caller's working directory before serving. The unchanged live check requires the server to run from the original, empty directory.

After restoration, the browser saved results for both notices, an article and a printed line. A later download timed out while the browser was saving a series of glyph files (log SHA-256 `dac8cbf7f847b36e49820322101e13eb5ffd18d8f5245d789070be230ff7fa91`). Subsequent tests hold each click for 230 ms and report its case name. The links, content checks and timeout are unchanged.
