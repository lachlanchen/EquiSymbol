"""Check the original and maintained sources with the requested Lean/mathlib."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mathlib", type=Path)
    parser.add_argument("archive_tree", type=Path)
    parser.add_argument("--lake", default="lake")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    archive = args.archive_tree.resolve()
    mathlib = args.mathlib.resolve()
    revision = subprocess.check_output(["git", "-C", mathlib, "rev-parse", "HEAD"], text=True).strip()
    if revision != "c44e0c8ee63ca166450922a373c7409c5d26b00b":
        raise ValueError("Use mathlib v4.19.0")
    version = subprocess.check_output([args.lake, "env", "lean", "--version"], cwd=mathlib, text=True).strip()
    if "version 4.19.0," not in version:
        raise ValueError(version)
    original = sorted(archive.rglob("*.lean"))
    if len(original) != 8:
        raise ValueError("Expected the eight archived Lean files")
    paths = [root/"research/checks.lean", *sorted((root/"research/formal").glob("*.lean")), *original]
    files, results = [], {}
    with tempfile.TemporaryDirectory() as temp:
        probe = Path(temp) / "Audit.lean"
        for path in paths:
            from_archive = path.is_relative_to(archive)
            name = str(path.relative_to(archive if from_archive else root))
            source = path.read_text()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append(dict(source=name, sha256=digest, archived=from_archive))
            if digest in results:
                continue
            # The shipped sources use one namespace, sections and no nested namespaces.
            namespace, = re.findall(r"^namespace (\w+)\s*$", source, re.M)
            theorems = re.findall(r"^(?:@\[[^\n]*?\]\s*)?(?:theorem|lemma)\s+(\w+)", source, re.M)
            if not theorems:
                raise ValueError(f"No declarations in {name}")
            probe.write_text(source + "\n" + "".join(f"#print axioms {namespace}.{th}\n" for th in theorems))
            proc = subprocess.run([args.lake, "env", "lean", "-j", "1", probe], cwd=mathlib,
                                  text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
            diag = proc.stdout.replace(str(probe), name)
            printed = {m[0]: m[1] for m in re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", diag)}
            no_axioms = re.findall(r"'([^']+)' does not depend on any axioms", diag)
            missing = [th for th in theorems if namespace+"."+th not in printed and namespace+"."+th not in no_axioms]
            supported = proc.returncode == 0 and "sorryAx" not in diag and not missing
            results[digest] = dict(exit=proc.returncode, passes=supported, theorem_count=len(theorems),
                                   missing=missing, diagnostics=diag)
            print(name, len(theorems), supported, flush=True)
            if not from_archive and not supported:
                raise ValueError(diag[-3200:])
    (root/"evidence/formal-audit.json").write_text(json.dumps(dict(lean=version, mathlib=revision,
        files=files, unique=results),indent=2)+"\n")


if __name__ == "__main__":
    main()
