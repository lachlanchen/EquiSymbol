"""Replay the standalone EquiSymbol theorems against an existing mathlib build."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile


ROOT=Path(__file__).resolve().parents[1]
ILM=ROOT.parent/'ImagizedLanguageModel'
ALLOW={'propext','Classical.choice','Quot.sound'}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def declarations(source):
    names=[]
    stack=[]
    for line in source.splitlines():
        if m:=re.match(r'^namespace ([\w.]+)$',line):
            stack.append(m[1])
        elif m:=re.match(r'^end ([\w.]+)$',line):
            if not stack or stack.pop()!=m[1]:
                raise RuntimeError('Unexpected namespace')
        elif m:=re.match(r'^(?:theorem|lemma) ([\w.]+)',line):
            names.append('.'.join(stack+[m[1]]))
    if not names or stack or len(set(names))!=len(names):
        raise RuntimeError('Expected top-level theorems in balanced namespaces')
    return names


def check(lean,path,env,work):
    body=path.read_text()
    names=declarations(body)
    target=work/path.name
    target.write_text(body+'\n'+'\n'.join('#print axioms '+name for name in names)+'\n')
    line=subprocess.run([lean,'-j1',target.name],cwd=work,env=env,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if line.returncode or 'warning:' in line.stdout:
        raise RuntimeError(line.stdout)
    trace=line.stdout
    parsed={}
    for name in names:
        dep=re.search("'"+re.escape(name)+r"' (depends on axioms: \[([^\]]*)\]|does not depend on any axioms)",trace)
        if not dep:
            raise RuntimeError(trace)
        keys=sorted(s.strip() for s in (dep[2] or '').split(',') if s.strip())
        if set(keys)-ALLOW:
            raise RuntimeError({name:keys})
        parsed[name]=keys
    if trace.count('depends on axioms:')+trace.count('does not depend on any axioms')!=len(names):
        raise RuntimeError(trace)
    return dict(source=digest(path),count=len(names),axioms=parsed,
                stdout_sha256=hashlib.sha256(trace.encode()).hexdigest())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--lean',default=shutil.which('lean') or
        str(ILM/'artifacts/role_binding_v1/tools/lean-4.12.0-linux/bin/lean'))
    ap.add_argument('--mathlib-project',type=Path,default=ILM/'formal/ilm_theory')
    ap.add_argument('--output',type=Path)
    ap.add_argument('units',nargs='*',default=['StreamCode','StreamDimension'])
    args=ap.parse_args()
    lean=Path(args.lean).absolute()
    version=subprocess.check_output([lean,'--version'],text=True).strip()
    if 'version 4.12.0,' not in version:
        raise RuntimeError('Pass --lean with the Lean 4.12 executable')
    lake=args.mathlib_project.resolve()/'.lake'
    paths=[*sorted((lake/'packages').glob('*/.lake/build/lib')),lake/'build/lib']
    if not any((p/'Mathlib').is_dir() for p in paths):
        raise RuntimeError('Build mathlib v4.12.0 or pass --mathlib-project')
    env={**os.environ,'LEAN_PATH':os.pathsep.join(map(str,paths))}
    manifest=lake.parent/'lake-manifest.json'
    libs=json.loads(manifest.read_text())['packages']
    packages={p['name']:p['rev'] for p in libs if 'rev' in p}
    modules={}
    with tempfile.TemporaryDirectory() as work:
        for name in args.units:
            if not name.isidentifier():
                raise ValueError(name)
            file=Path('research/formal')/(name+'.lean')
            modules[str(file)]=check(lean,ROOT/file,env,Path(work))
    report=dict(version=version,mathlib=packages.get('mathlib'),manifest=digest(manifest),
                checker=digest(Path(__file__)),modules=modules,count=sum(m['count'] for m in modules.values()))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(version=version,count=report['count'],mathlib=report['mathlib'])))


if __name__=='__main__':
    main()
