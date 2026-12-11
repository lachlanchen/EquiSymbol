#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${EQUISYMBOL_PYTHON:-$HOME/miniconda3/bin/python}"
read -r step weights stage < <("$py" - <<'PY'
import hashlib,json
from pathlib import Path
p=Path("models/native-glyph")
evaluation=json.loads(Path("evidence/native-glyph-v1/terminal/release-evaluation.json").read_bytes())
state=json.loads((p/"release.json").read_bytes())
if hashlib.sha256((p/"model.safetensors").read_bytes()).hexdigest() != state["weights"] or state["weights"]!=evaluation["weights"]:
    raise SystemExit("Evaluated and installed model must match")
for path, expected in evaluation["bindings"].items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise SystemExit(f"Release evidence changed: {path}")
print(state["step"],state["weights"],state["stage"])
PY
)
[[ "$(git branch --show-current)" == main ]]
key="$step"
arc="step-$step"
if [[ "$stage" == balanced ]]; then key="midpoint-$step"; arc="$key"; fi
files=(models/native-glyph/model.safetensors models/native-glyph/release.json
    evidence/native-glyph-v1/terminal evidence/native-glyph-v1/source-copy
    evidence/native-glyph-v1/arc-challenge/"$arc"
    evidence/native-glyph-v1/browser-"$key"/parity.json evidence/native-parallel-v1)
if [[ -f evidence/native-balanced-v1/selection.json ]]; then files+=(evidence/native-balanced-v1); fi
git add -- "${files[@]}"
if ! git diff --cached --quiet -- "${files[@]}"; then
    git commit --only -m "feat(model): publish evaluated native checkpoint at $step updates" -- "${files[@]}"
fi
git push origin main
# A retry can reuse a published immutable pin even if main advanced since then.
if ! "$py" - <<'PY'
import hashlib,json,sys
from pathlib import Path
release=json.loads(Path("docs/chat/native/checkpoint.json").read_bytes())
assets=Path("models/native-glyph")
files=("model.safetensors","release.json","tokenizer.json")
sys.exit(0 if all(release["files"].get(k)==hashlib.sha256((assets/k).read_bytes()).hexdigest() for k in files) else 1)
PY
then
    "$py" -m research.pin_browser_native
    git add -- docs/chat/native/checkpoint.json
    git commit --only -m "feat(chat): serve native weights at $step updates" -- docs/chat/native/checkpoint.json
fi
git push origin main
