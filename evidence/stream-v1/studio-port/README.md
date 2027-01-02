# A private installation of Glyph Studio

[Use the model](../../../docs/glyph-studio.md) · [File inventory](../../../models/glyph-stream/studio/manifest.json) · [Protocol](protocol.md) · [Checks](check.json)

The trained reader works without access to training data, example answers or the internet. We linked the application files to a separate directory, started a fresh process with access only to the runtime dependencies and demonstration inputs, then verified its responses against those of the research installation.

## What has to travel

| Dependency | Bytes |
|---|---:|
| Six external language files | 8,056,438,200 |
| External system fonts | 76,578,288 |
| Project files including the inventory | 157,256,267 |
| Of which private inference assets | 87,696,326 |
| Of which seven private tensor files | 62,877,472 |
| Program sources within project files | 2,228,356 |

The last three rows overlap. The tensor files are included in the private assets. The programs do not include Python, Node, CUDA, drivers or libraries. File sizes are independent of runtime memory.

We separated the installed files from the research checkout. The writer uses one local [Qwen3-4B-Instruct-2507 language body](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554), a layer of addressable glyph runs and trained reader and translator updates. The [browser camera](../coherent-reading/) has its own weights. The [additional letter](../letter-parts/) and [stroke](../ink-pressure/) readers, seven learned tensor files in all, the local glyph tables and the prepared visual vocabularies are part of the workstation installation. The project retains the supplementary weights and visual tables locally. Cloning the public source alone leaves these files missing. The [smaller CPU reader](https://lachlan.lazying.art/EquiSymbol/read-page.html) is publicly runnable.

### Moving the existing installation between computers you control

Use a Linux machine, one NVIDIA GPU with bfloat16 support and free device memory, a Python environment with the packages in the inventory, and Node.js 22 or later on PATH. We tested the local model on a 4090 D. The launcher requires GPU 0 with at least 14 GiB and 85% of its memory free. The public program does not install system packages or download a model. Start with the research installation, including its private inference files.

```bash
python tools/glyph_port.py check 62f2b06d72db87e4ccba6ccfbec1d0752deeab48df549f99a04befe4cd42a6e8
python tools/glyph_port.py link "$HOME/ProjectsLFS/Studio-transfer"
```

Choose a new directory on the same disk as the repository. A **link** creates a private tree of hard links to the registered files. Keep it read-only. Editing linked files in place also edits the originals. When a separate machine is needed, transfer this directory including its hidden `.local` subdirectory privately. No question bank, training data or account file is needed. The six external model files belong in the ordinary Hugging Face cache for the exact revision in the manifest. Nine font files under `/usr/share/fonts` are checked separately. Check the inventory on the destination before running.

```bash
cd "$HOME/ProjectsLFS/Studio-transfer"
python tools/glyph_port.py check 62f2b06d72db87e4ccba6ccfbec1d0752deeab48df549f99a04befe4cd42a6e8
python tools/glyph_port.py run
```

Use `run --help` for single requests. Set `EQUISYMBOL_ILM_ROOT` to the parent ILM repository when sharing a computer with its other GPU jobs. The original installation can still use `ilm-unified`, which also sets the workstation's systemd limits. The containment study used these limits and a single CPU. Set equivalent limits when running independently.

## What was checked

The [isolated test](../../../research/studio_port/check.py) gave Linux a new user home, mount tree and network namespace. Only the loopback interface was visible. The process could use system software, the CUDA driver, one GPU, Python and Node, a read-only installation, the six shared language files and the individual demonstration inputs. We supplied no response file. We checked the outputs against the [ordinary live application](../studio-ink/) from outside this environment. To test a damaged transfer we hid the translation update from one verification process. That check had to fail before model loading.

The linked application contained 410 files including its inventory. Verification of all registered files including the external body took 14.07 s. A fresh shell process read the two-column picture, answered the question and saved the source and answer in 43.46 s. A separate CPU process read the saved marks back in 4.35 s. A single loaded session took 36.57 s to restore and made 15 requests. Peak device allocation was 9.59 GiB. We matched 34 recorded fields including citations by digest and checked the written choices separately. All four static endpoints responded locally. The complete test took 113.5 s including file checks and teardown, with 9.08 GiB peak memory in the control group, no swap and 2.37 Wh on the board during the isolated runs.

An initial CPU run inherited the system service's Node 18 and failed at browser-worker startup. Node 22 on PATH fixed this. The portable launcher now checks the version. Hiding a required weight file stopped verification as intended. The trials used one host. They do not establish parity across driver versions, hardware or operating systems.

The list of files is deliberately closed. The small tensor updates alone cannot reproduce a response. [Sources for the input alphabet](../../../equisymbol/open_reading/ORIGINS.txt) and the original font notices are included in the linked tree. See the [reading](../answer-runs/), [translation](../phrase-ink/), [accented letters](../letter-parts/training.md), [handwriting](../handwriting/character/materials.md), [stroke](../ink-pressure/protocol.md) and [temporary sign](../open-quote/) experiments for training sources and limits. This is a private research installation, with no grant to redistribute the original models or materials.
