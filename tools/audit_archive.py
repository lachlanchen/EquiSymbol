"""Verify the radial archive against its inventory without executing its payloads."""
import argparse
import ast
from collections import Counter
import hashlib
import io
import json
import pickle
from pathlib import Path, PurePosixPath
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit(archive, output):
    import fitz
    import numpy as np
    import torch
    root = "Yuniverse_Radial_ILM/"
    rows = []
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or any(not n.startswith(root) or ".." in PurePosixPath(n).parts for n in names):
            raise ValueError("Invalid archive layout")
        checksum_file = root + "SHA256SUMS.txt"
        expected = {root+line[66:]:line[:64] for line in z.read(checksum_file).decode().splitlines()}
        if set(expected) != set(names) - {checksum_file}:
            raise ValueError("Incomplete upstream checksum list")
        for name in names:
            raw = z.read(name)
            digest = sha(raw)
            if name in expected and digest != expected[name]:
                raise ValueError(name)
            suffix = PurePosixPath(name).suffix
            entry = dict(path=name[len(root):],sha256=digest,bytes=len(raw))
            if suffix == ".pdf":
                with fitz.open(stream=raw,filetype="pdf") as pdf:
                    entry["pages"] = len(pdf)
                    for page in pdf:
                        page.get_displaylist()
            elif suffix == ".py":
                ast.parse(raw,filename=entry["path"])
            elif suffix == ".json":
                json.loads(raw)
            elif suffix == ".npz":
                with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
                    entry["arrays"] = len(arrays.files)
                    for key in arrays.files:
                        arrays[key]
            elif suffix == ".pt":
                allowed = [bytes, np._core.multiarray._reconstruct, np.ndarray, np.dtype,
                           *{type(np.dtype(t)) for t in ("f2","f4","f8","i4","i8","u1","bool")}]
                try:
                    with torch.serialization.safe_globals(allowed):
                        state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
                    entry["checkpoint_type"] = type(state).__name__
                except pickle.UnpicklingError:
                    entry["checkpoint_type"] = "checksum only; restricted tensor reader declined metadata"
            rows.append(entry)
    output.mkdir(exist_ok=True)
    (output/"archive-files.json").write_text(json.dumps(rows,indent=1)+"\n")
    report = {"sha256":sha(archive.read_bytes()),"name":archive.name,
              "members":len(rows),"verified_by_publisher_checksum":len(expected),
              "extensions":dict(Counter(Path(r["path"]).suffix for r in rows)),
              "total_bytes":sum(r["bytes"] for r in rows),
              "pdf_pages_parsed":sum(r.get("pages",0) for r in rows)}
    (output/"archive.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("zip",type=Path)
    p.add_argument("--output",type=Path,default=Path("evidence"))
    a=p.parse_args()
    audit(a.zip,a.output)
