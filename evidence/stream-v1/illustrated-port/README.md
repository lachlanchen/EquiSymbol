# What has to travel with the reader?

[Run the installed application](../../../docs/illustrated.md) · [Build inventory](build.json) · [Isolated test](check.json) · [Study design](protocol.md)

The desktop application handles typed language, pictures, native token indices and previously saved glyphs. Give it a line with drawings and it can answer by returning the ink at a single place in that line. The symbol need not have a name. The user chooses a task and the type of page. The model looks for the individual pictures.

## A reader on its own

The test used a new home directory in an isolated process. Its network exposed only the loopback interface. The [runner](../../../research/studio_port/clean.py) made system software and fonts, the model directory, six individual files of the pretrained language model, the program, eight inputs and an empty output directory available. It mounted no research archive. The application could not read the training directory, evaluation questions outside the request, grades or reference outputs. Fitted weights can retain what they learned during training.

| Files | Bytes |
| --- | ---: |
| Application and fitted modules, 432 files | 167,593,215 |
| Of these, four extra fitted arrays for spacing, selection and two arithmetic formats | 12,334,484 |
| Shared Qwen3-4B-Instruct-2507 files | 8,056,438,200 |
| System font files used by this edition | 76,578,288 |

The program reuses the existing [Qwen release](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and fonts in place. The figures exclude the operating system, Node.js, Python, CUDA, drivers, runtime libraries and working memory. Access to the original trained files is required. The public repository alone cannot reconstruct the local installation with a single download.

In one session [27 calls](../../../research/illustrated_port/exercise.py) reproduced 53 checked fields, including 15 answers and ten cited regions. The installation retained the source and the place of the chosen drawing. A fresh command-line process recovered the answer and citation. Another process opened just the answer. Its original and interpreted planes had identical images. Three types of request illustrate the scope.

* Select a sign in each of two arrangements, using both English and Chinese print.
* Read Vietnamese, switch to a translation, open the translation and return to a previous question.
* Compare the two number formats and open their saved answers. Both original number-only mistakes reappear.

The isolated process loaded in 41.0 s and took 58.9 s in all. The peak GPU allocation was 9.59 GiB on one RTX 4090 D. The two additional commands ran in 51.3 s for the illustrated prompt and 4.2 s to reopen the answer. The full check, including verification, took 133.1 s with a peak group memory of 8.67 GiB and zero swap. Startup on this shared workstation varies. These checks measure reproducibility on known inputs. See the [comparisons with alternative readers](../marked-paragraphs/) for accuracy.

## Building a local copy

From the root of a prepared checkout, run the following commands once, using an empty destination on the same filesystem. Preserve the shared local language files, Node 22 and the Python environment of the [earlier release](../studio-port/). The installer links common files. The command uses the workstation’s Python and Node paths. Set `EQUISYMBOL_ILM_ROOT` to the existing ILM checkout when using a separate installation on the same machine so that all launchers use one GPU lock. Treat the originals and linked files as immutable. Replacing a file with a new one is safe for existing links. Writing through a link would change all copies.

```bash
python -B tools/reader_edition.py "$PWD/reader"
python -B reader/tools/illustrated_port.py check 55ae06078067097c0823af111c2be6309a81529bb2cdf5ac4de906286a196c92
EQUISYMBOL_ILM_ROOT="$HOME/ProjectsLFS/ImagizedLanguageModel" reader/tools/ilm-glyph-studio --no-open
```

The [first build](packing.md) stopped at the inventory check. The installed version extracts the camera update from the web release and the chosen rule from the calibration records. It ships neither the example page nor those records. A [launch and packet check](repacking.md) identified the need for an empty lock directory during isolation and different encodings of the same translation page. The supplied bytes remain unchanged. All 134 glyphs had identical pixels after recompression. The accepted test includes the original file comparison and the separate recompression result.

## On the installed desktop

A [fresh launch](launch.json) from the user's home directory took 39.3 seconds to open a loopback listener. Chromium visited the installed version at desktop and phone widths. It asked about the north gate in English and Chinese, downloaded each answer and used each file again as the next input. The downloads matched the corresponding citations and reopened unchanged. All ten browser requests stayed on the workstation. The terminal received Ctrl+C after the check and the local port closed.

[![English answer to the question about the sign at the north gate](installed/en.png)](installed/en.png)

[Chinese view at phone width](installed/zh.png) · [Reproduce the desktop check](../../../research/illustrated_port/launch.py)
