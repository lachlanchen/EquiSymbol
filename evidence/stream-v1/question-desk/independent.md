# Read from an independent folder

A single bilingual CPU reader retained **28,981,024 parameter entries** while reading the pictures and returning glyphs. The answer model accounts for 26,678,215 of them. Table lookups and fixed bitmaps take additional space.

[Measurement plan](deployment.md) · [Installation files](inventory.json) · [Reproduction](installation.json) · [Terminal results](desk/command.json) · [Independent runner](../../../research/question_desk/installation.py)

## Run on the training workstation

Run these commands from the repository root. Enter an unused output name. Give a passage, a picture of a question and a second image to the installed copy. The files with the original questions are outside the installation.

```bash
folder="$PWD/.local/stream-v1/question-desk/native"
export EQUISYMBOL_SITE_PACKAGES="$(python -m site --user-site)"
python -IB "$folder" --check
sample=evidence/stream-v1/question-desk/desk/inputs/en-print-solar
python -IB "$folder" ask --page-file "$sample-first.png" \
    --question-file "$sample-ask.png" --then-file "$sample-second.png" \
    --before "What is the mean radius of " --after " in kilometers?" \
    --out reading
```

Open `reading/first/answer.png` beside `reading/second/question.png`. You can also [reopen the stored glyphs](../../../docs/glyphs-cli.md#carry-the-original-marks-to-a-new-page). This installation runs the bilingual terminal reader. Use `ilm-link` for the full workstation interface.

To prepare another private folder on this drive, supply an unused path under an existing directory and the published digest. The installer uses the local model files. It copies the required project sources and links the existing data by inode. Keep the installation read-only. Editing a hard-linked model would affect both locations.

```bash
python -m research.question_desk.install ./reader-folder \
    --sha256 b24fed0db31f55c5c5cfc06234faa04d1275f37aab600aa6e8373339b53e0300
python -IB ./reader-folder --check
```

## From stored weights to one answer

| Active module | Parameters | Parameter bytes |
|---|---:|---:|
| Question and action model | 26,678,215 | 106,712,860 |
| Derived convolutional camera | 559,120 | 2,236,480 |
| Derived location filter | 31,044 | 124,176 |
| Glyph camera | 908,352 | 3,633,408 |
| Line camera | 671,813 | 2,687,252 |
| Optical projection | 132,480 | 529,920 |

The two derived components fold the trained line camera’s normalisation into its convolutions. Their 590,164 entries occupy live storage. They add no independent fitted parameters. The other components contain 28,390,860 parameter entries.

We counted distinct Torch parameters still present after an independent process read both pages, counting shared storage once. The process retained 349 parameter objects. Registered buffers contained 3,168,232 additional bytes. These counts exclude intermediate states, lookup arrays, system libraries and code.

The 283 files plus inventory total 144,519,965 bytes. This comprises 142,696,425 for data, including the spelling vocabulary, two font notices, precomputed visual values and a phrase lexicon, 1,761,703 for program files and 61,837 for the inventory. The file total does not include Python and its libraries. A fresh home directory, isolated interpreter, single CPU core and disabled GPU were used. The recorded environment includes Pillow 10.4.0, Python 3.10.13, aiohttp 3.12.15, numpy 2.2.6, orjson 3.10.1, regex 2024.11.6, safetensors 0.4.3, torch 2.11.0. An explicit library directory supplies workstation packages installed outside the default environment.

The eight paired cases took 9.76 s for the instrumented process, including setup and the inventory of live tensors. Peak resident size was 1034.71 MiB. A separate terminal process reopening a saved first reply took 7.88 s, including the complete file check. These are local wall times on the test workstation. They cannot predict performance elsewhere.

Both the discovery process and the restricted installation reproduced the application’s files on all eight cases, including any mistakes. Inserting two unlabelled historical glyphs also reproduced the question file. The isolated directory contained no examples, supplied answers, training corpus or external writer weights. We rejected a changed copy of one program and checked the inventory again after moving the installation. These tests establish file consistency on the demonstrated routes. They do not grade new answers, and they assume a trusted copy of the program and its inventory.

## What the installation includes

The scanner imports shared layout code. Five C++ sources compile into temporary libraries with the system compiler. The tested machine used g++ 13.3.0 and the local Python libraries listed above. The command requires a writable temporary directory. It does not train a model or contact a server.

The first packaging attempts omitted the shared print code and C++ sources. Counting resident objects then revealed the two derived filters. An initial relocation check compared a relative pathname to its absolute form. The installed directory passed an independent check. We corrected the path comparison and repeated the entire run against that same inventory. The fitted files were unchanged.
