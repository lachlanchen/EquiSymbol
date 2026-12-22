"""Hold the question's period fixed and challenge every period-only return rule."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

A = Path('evidence/stream-v1/unavailable-forms')
PROTOCOL = 'bd9ee2364e29ada82d373607ade1d6f75e539648c2c0f22858e05e942b7dd7bf'
STAGES = ('oracle', 'bronze', 'seal')
METHODS = ('raw', 'decline', 'strongest', 'pooled')
SEED = 1200460


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cube(rows, labels, size, language, damage):
    """Columns count the two conditions, then successes in each condition."""
    hist = np.zeros((size, len(STAGES), 2, len(METHODS)+1), np.int32)
    for row, goal in zip(rows, labels, strict=True):
        assert all(row[k] == goal[k] for k in ('language', 'entry', 'slot', 'damage'))
        assert (goal['source'] is not None) == row['available']
        if row['language'] != language or bool(row['damage']) != damage:
            continue
        if goal['role'] not in STAGES:
            assert not row['available']
            continue
        present = row['available']
        assert row['correct']['decline'] == (row['opened'] and not present)
        assert present or not row['correct']['raw']
        t = hist[row['entry'], STAGES.index(goal['role']), int(not present)]
        assert t[0] == 0
        t[:] = [1] + [int(row['correct'][k]) for k in METHODS]
    assert np.all(hist[:, :, :, 0].sum(axis=2) == 1)
    return hist


def compute(totals):
    """Each sample gets its own optimal gate, even when captions have unequal counts."""
    population = totals[..., 0].sum(axis=1)
    valid = (population > 0).all(axis=-1)
    p = totals[valid, :, :, 1:] / population[valid, None, :, None]
    scores = p.sum(axis=2) / 2
    envelope = scores[..., :2].max(axis=2).sum(axis=1)
    return scores.sum(axis=1), envelope, scores[..., :2], valid


def exact(hist, names):
    raw = hist.sum(axis=0, keepdims=True)
    rates, oracle, controls, ok = compute(raw)
    counts = raw.sum(axis=1)[0].T.tolist()
    out = dict(population=counts[0], correct=dict(zip(METHODS, counts[1:])))
    if not bool(ok[0]):
        return out
    values = dict(zip(METHODS, rates[0].tolist()))
    opt = dict(zip(names, (METHODS[i] for i in np.argmax(controls[0], axis=-1))))
    out.update(balanced=values, actions=opt, envelope=float(oracle[0]),
               against_raw={k: values[k]-values['raw'] for k in METHODS[2:]},
               above={k: values[k]-float(oracle[0]) for k in METHODS[2:]})
    return out

def interval(hist):
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(hist)
    values = []
    for _ in range(50):
        indices = rng.integers(0, n, (200, n))
        bins = np.arange(200)[:, None] * n + indices
        w = np.bincount(bins.ravel(), minlength=200*n).reshape(200, n)
        totals = (w.astype(float) @ hist.reshape(n, -1)).reshape(200, *hist.shape[1:])
        v, base, control, valid = compute(totals)
        assert (v[:, :2] <= base[:, None]+1e-12).all()
        values.append(v[:, 2:]-base[:, None])
    values = np.concatenate(values)
    return dict(effective=len(values), skipped=10000-len(values),
                bounds=dict(zip(METHODS[2:], np.percentile(values, [2.5, 97.5], axis=0).T.tolist())))


def run(result_sha, recount_sha):
    start = perf_counter()
    assert len(os.sched_getaffinity(0)) == 1
    paths = [A/k for k in ('within-protocol.md', 'source.json','result.json','recount.json',
                            'decisions.jsonl.gz','goals.jsonl.gz')]
    binds = {str(p):digest(p) for p in paths+[Path(__file__).resolve().relative_to(Path.cwd())]}
    source, result, recount = [json.loads(p.read_bytes()) for p in paths[1:4]]
    assert binds[str(paths[0])] == PROTOCOL
    assert binds[str(paths[1])] == 'e585137a534d75f604d35fd4290ef5d386d7faacd61ac95bfee777b94879fbd4'
    assert binds[str(paths[2])] == result_sha
    assert binds[str(paths[3])] == recount_sha and recount['result'] == result_sha
    assert binds[str(paths[4])] == result['decisions']
    assert binds[str(paths[5])] == source['files']['answers']
    assert set(source['inventory']['pictures']) == set(STAGES)
    rows, goals = [[json.loads(line) for line in gzip.decompress(p.read_bytes()).splitlines()]
                   for p in paths[4:]]
    assert len(rows)==len(goals)==20304
    out = {}
    for cohort, n in [('main', 1628), ('second', 64)]:
        out[cohort] = {}
        for lang in ('en', 'zh'):
            hist = cube(rows, goals, n, lang, cohort=='second')
            cases = {name:exact(hist[:, k:k+1], [name]) for k,name in enumerate(STAGES)}
            all_three = exact(hist, STAGES)
            assert all_three['population'][0] == result['by'][cohort][lang]['present']
            assert sum(all_three['population']) == n*3
            out[cohort][lang] = dict(by_caption=cases, together=all_three, bootstrap=interval(hist))
    receipt = A/'within.json'
    record = dict(bindings=binds, seed=SEED, layout=['present','missing'], tables=out,
                  seconds=perf_counter()-start)
    body = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+'\n'
    with receipt.open('x') as f:
        f.write(body)
    print(digest(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('result')
    p.add_argument('recount')
    args=p.parse_args()
    run(args.result, args.recount)
