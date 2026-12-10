"""Cold-start both student CLIs with a minimal code tree and no network access."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from research.chat_assets import checksum
from research.story.train import write

GUARDED_CLI = """
import json, os, runpy, site, sys
from pathlib import Path
bundle=Path.cwd().resolve()
sys.path.insert(0,site.getusersitepackages())
sys.path.insert(0,str(bundle))
opened=set()
def guard(event,args):
    if event in ("socket.connect","socket.getaddrinfo"):
        raise RuntimeError("Unexpected network access")
    if event=="open" and isinstance(args[0],str):
        p=Path(args[0]).resolve()
        if p.suffix in (".pth",".pt",".safetensors",".u16",".jsonl",".npz") and not p.is_relative_to(bundle):
            # Python can read package path configuration and the Torch build's
            # installed binaries; model and corpus files must come from the bundle.
            if p.suffix==".pth" and "site-packages" in p.parts: return
            raise RuntimeError("Unexpected external model or corpus: "+str(p))
        if p.is_relative_to(bundle/"model"):
            opened.add(str(p.relative_to(bundle)))
sys.addaudithook(guard)
module=sys.argv.pop(1)
runpy.run_module(module,run_name="__main__")
Path("observed.json").write_text(json.dumps(sorted(opened)))
"""

def main():
    root=Path.cwd()
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="",
             TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    runs={}
    for name,folder,module,prompt,modules in [
        ("micro","docs/micro/model","radial.story_runtime","A mouse planted a seed.",
         ["radial/story_runtime.py","radial/story.py","radial/story_common.py","radial/tenfold.py","radial/block.py",
          "research/story/data.py","research/chat_assets.py"]),
        ("factored","models/minimind-factored","radial.factored_minimind","写一句关于春天的话。",
         ["radial/factored_minimind.py"])]:
        original=[sys.executable,"-m",module,prompt,"--model",folder,"--max-tokens","32"]
        expected=subprocess.check_output(original,env=env).decode()
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)
            for code in modules:
                target=bundle/code
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(root/code,target)
                for parent in target.relative_to(bundle).parents:
                    if parent!=Path("."):
                        (bundle/parent/"__init__.py").touch()
            (bundle/"model").mkdir()
            release=json.loads((root/folder/"release.json").read_text())
            for file in ["release.json",*release["files"]]:
                shutil.copyfile(root/folder/file,bundle/"model"/file)
            audit_env=dict(env,HF_HOME=str(bundle/"empty-hf"),TORCH_HOME=str(bundle/"empty-torch"))
            args=[sys.executable,"-I","-c",GUARDED_CLI,module,prompt,"--model","model","--max-tokens","32"]
            start=time.perf_counter()
            answer=subprocess.check_output(args,cwd=bundle,env=audit_env).decode()
            assert answer==expected
            runs[name]=dict(prompt=prompt,output=answer.rstrip("\n"),release_sha256=checksum(root/folder/"release.json"),
                            parameters=release["parameters"],code_modules=modules,opened_model_files=json.loads((bundle/"observed.json").read_text()),
                            seconds=time.perf_counter()-start,identical_to_repository_cli=True)
    write(Path("evidence/tenfold/standalone.json"),runs)


if __name__=="__main__":
    main()
