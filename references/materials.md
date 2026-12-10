# Research materials

The [original release asset](https://github.com/lachlanchen/RadialSpacesLearning/releases/tag/source-archive-2026-12-08) contains one complete radial archive. Its SHA-256 is `22f35ec6085ff1cdb6e317a181ba7836c3a4e2288847ca164d068de2d9d8c013`. The combined research bundles and the partial download contain matching copies of the radial files. The Git submodule carries the trained deployment model and the audit manifests.

| Archive directory | Material |
|---|---|
| `hub_sig` | Integer switching, binary routing, trained toy model and ablations |
| `radial_state_lab` | State-space models, open-symbol tests, figures and Lean source |
| `radial_paper` | First research article, LaTeX, figures and proofs |
| `finite_radial` | Finite symbol models, Python and Wikipedia comparisons, weights and analyses |
| `ilm_radial_pilot` | Pilot experiments on grouping using visual and contextual features |
| `minimal_intelligence` | Predictive sufficiency, architecture and formal statements |
| `radial_ilm_v3` | Copy, empirical residuals, normalized hierarchy, tokenizers and trained models |
| `PDFs_updated_affiliations`, `original_manuscripts`, `original_release_differences` | Research editions and historical differences |

All 725 archive members passed ZIP readback. All 724 entries in the publisher checksum list matched. The other member is the list itself. All 43 PDFs (349 pages) were parsed, 48 Python files passed syntax parsing, 230 JSON files were read, 61 NumPy archives were opened without arbitrary object loading, and all 169 historical checkpoint containers were read with PyTorch's restricted weight loader. The original v3 verification script ran successfully on CPU. These checks establish file integrity and selected executable behavior. Reproduction of every historical training run is a separate undertaking. [File inventory](../evidence/archive-files.json) · [Original v3 numerical verification](../evidence/v3-original-checks.json)

The conversation names three subsequent sandbox attachments: `Radial_ILM_v4_Source.zip`, `Radial_ILM_v4_code_Checkpoints.zip`, and `Radial_ILM_v4_wiki_Checkpoints.zip`. The supplied all-versions archive predates these files. Their historical numerical claims remain attributed to the conversation. [Turn 29 and the surrounding discussion](conversation.md)

The eight Lean files contain four distinct source payloads. The original packages request Lean and mathlib 4.19.0. A compatibility check against the available 4.12.0 installation accepted the v3 sparse-evidence file and reported errors in the three other distinct sources. This comparison cannot decide whether those scripts compile on their requested toolchain. [File-level compiler diagnostics](../evidence/lean-compatibility.json)
