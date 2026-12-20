# Ask with an old written form

The [offline atlas](../../../docs/forms.html) includes 1,628 headings. A question can identify one by its printed character, or carry a picture where its name would normally go. The reader locates this subject on the page. Its illustrated index can recognize a copy of a drawing in this collection. A scholar's proposed reading of an unknown sign lies outside this task.

## Local example

With the visual trunk, book and locator weights installed, create a question image from a local picture or from the public atlas. Only the image reaches the model. The optional second command opens the local desk.

```sh
python -m equisymbol.open_inscription prepare '先给我看@的金文，再给我篆书，最后附上拼音。' --atlas 水 --out /tmp/question.png
python -m equisymbol.open_inscription serve --device 0 --port 8193
```

Open [the desk](http://127.0.0.1:8193/?lang=zh), attach the question image as a question, and ask the book. Inspect the heading, each issued mark and the full source. The same question works at a terminal.

```sh
python -m equisymbol.open_inscription answer /tmp/question.png --kind image --device 0 --out /tmp/reading
```

Keep the expanded index experimental if its registered check fails. In that case add `--experimental` for that index. The private reference shelf is unnecessary. Model weights learned on that shelf remain local. See the [evaluation](protocol.md) for the difference between a prior exposure to a subject and a new pictured request.

## Browser check

Before examining the transfer scores, reserve 水 and 火 as a matched change, at the same position, with the Chinese sentence above. Also ask for 水 in English with the two forms reversed. Inspect the first files, any wrong page, all emitted drawings and whether the requested change occurs. Repeat the Chinese question with a printed heading. Keep every outcome, including an absent page. Retain the original question, answer and page for each run. Publish only this open edition. The browser answer must equal the downloaded strips, the recomposed carrier and its corresponding page addresses. The browser test uses one local server on a transient loopback port. Its results describe this installation.

The sources are [Wikimedia Commons public-domain forms](https://commons.wikimedia.org/wiki/Commons:Ancient_Chinese_characters) and Unicode Unihan. The [catalogue](../ancient/chronicle/plates.json) records the contributing file, address, licence, render and Unicode License v3.
