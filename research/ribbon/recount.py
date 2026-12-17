from hashlib import sha256
from pathlib import Path
import json
import gzip
import statistics

r = Path("evidence/stream-v1/ribbon")
p = r / "training.json"
assert (
    sha256(p.read_bytes()).hexdigest()
    == "aa99120aaebf4060303c33b9334c1936093e14f1c4c2cbb414deaca07f154437"
)
x = json.loads(p.read_text())
a = Path(".local/stream-v1/ribbon/training.gz")
assert sha256(a.read_bytes()).hexdigest() == x["ledger"]
b = [json.loads(item) for item in gzip.open(a)]
assert len(b) == len(set((item["view"], item["number"]) for item in b)) == 64
c = {}
for view in ("clean", "jpeg"):
    z = [item for item in b if item["view"] == view]
    row = x["measurements"][view]
    r0 = {}
    for key in ("flow", "ribbon"):
        vals = [v[key] for item in z for v in item["times"]]
        assert (
            len(vals) == 160
            and sum(vals) == row[key]["ns"]
            and statistics.median(vals) == row[key]["median_ns"]
        )
        r0[key] = dict(total_ns=sum(vals), count=len(vals), median_ns=statistics.median(vals))
    w = sum(item["old"] == item["new"] for item in z)
    assert w == row["matched"] and all(item["repeatable"] for item in z)
    dif = {k: sum(not item["profile"][k] for item in z) for k in ("boxes", "choices")}
    c[view] = dict(
        times=r0,
        answers_equal=w,
        fields_changed=dif,
        answer_max_abs_error=max(item["drift"] for item in z),
    )
    assert c[view]["answer_max_abs_error"] == row["drift"]
assert c["jpeg"]["fields_changed"]["boxes"] == 7 and not x["admitted"]
out = {
    "training": sha256(p.read_bytes()).hexdigest(),
    "recount_file": sha256(Path(__file__).read_bytes()).hexdigest(),
    "checks": c,
}
print(json.dumps(out, indent=2))
