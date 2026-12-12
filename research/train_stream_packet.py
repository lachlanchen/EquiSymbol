"""One shared window predictor for single and multiple sources."""
from collections import Counter
import hashlib
import os
import resource
import time

import torch

from research.stream_packet_data import dataset, PUBDIR, SOURCES, sha, read, write
from research.train_stream_structure import (
    inputs, prepare, Point, train, SEED, EPOCHS, StreamCodec, ASSETS, Structure,
    describe, geometry, STEP, REPORT, FILES
)

SOURCE_PIN = 'b8d8d4e45c33035b80169cb12a328967a2b921f4f30f5996696b31ac2edc6acc'
FIT = PUBDIR/'fit.json'
WEIGHTS = ASSETS/'packet.safetensors'


def authenticated():
    if sha(SOURCES) != SOURCE_PIN:
        raise ValueError('Unexpected page selection')
    deps = {**inputs(), **read(SOURCES)['inputs'],
            str(SOURCES):SOURCE_PIN,
            'research/train_stream_packet.py':sha('research/train_stream_packet.py')}
    if any(sha(p) != value for p, value in deps.items()):
        raise ValueError('Page generation or training dependency changed')
    return deps


def supplement(codec, part, points):
    count = Counter()
    digest = hashlib.sha256()
    for i, row in enumerate(dataset(part), 1):
        s = codec.project(row['text'])
        assert len(s.ids) == row['n']
        assert s.text[row['start']:row['stop']] == row['answer']
        y = (row['start'] + row['stop'] - 1)//2
        center = next(j for j,(a,b) in enumerate(s.spans) if a<=y<b)//STEP
        features = geometry(s, describe(s, row['question']), row['question'])
        assert 0 <= center < len(features)
        if 'split_at' in row:
            assert (y >= row['split_at']) == row['index']
        points.append(Point(torch.from_numpy(features), center, row['lang']))
        count['examples'] += 1
        count['blocks'] += len(features)
        count['tokens'] += len(s.ids)
        digest.update(bytes.fromhex(row['id']))
        digest.update(features.tobytes() + center.to_bytes(4,'little'))
        if i%1024 == 0:
            print(part, i, flush=True)
    return dict(count, digest=digest.hexdigest())


def main():
    if FIT.exists() or WEIGHTS.exists():
        raise FileExistsError(str(FIT))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    deps = authenticated()
    codec = StreamCodec.load(ASSETS/'bytes.json')
    points, _, _, h = prepare(codec)
    parts = {'original':dict(examples=len(points), digest=h)}
    for part in ('supplement','supplement-pairs'):
        parts[part] = supplement(codec, part, points)
    assert parts['original']['examples'] == 8192
    assert parts['supplement']['examples'] == 8192
    assert parts['supplement-pairs']['examples'] == 2*read(SOURCES)['paired']['supplement']['sheets']
    boundary = time.monotonic()
    print('training', len(points), round(boundary-start, 2), flush=True)
    out = train(Structure, points, WEIGHTS)
    assert out['parameters'] == 7008 and deps == authenticated()
    assert sha(FILES.parent/'fit.jsonl.gz') == read(REPORT)['packed']['fit']
    write(FIT, dict(inputs=deps, parts=parts, seed=SEED, epochs=EPOCHS,
                    run=os.getenv('INVOCATION_ID'), export=out,
                    feature_seconds=boundary-start, train_seconds=time.monotonic()-boundary,
                    peak_kib=resource.getrusage(0).ru_maxrss))
    print('terminal', sha(FIT), out, flush=True)


if __name__ == '__main__':
    main()
