# One character through time

[Open the bilingual atlas](https://lachlan.lazying.art/EquiSymbol/forms.html?lang=en) · [一个字的来路](https://lachlan.lazying.art/EquiSymbol/forms.html) · [Ask about a passage](relay/) · [Local edition](../archive/) · [Download the single HTML file](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/docs/forms.html)

Start with 水. Ask for small seal before bronze. Reverse the request and keep the same subject. Then drag a new mark onto the stream and read it again. The **input**, the model's **address** and the **returned images** are separate objects. An unencoded drawing remains available as a drawing even if there is no match. A named answer carries the selected question glyph and the pictures or missing fields the reader requested.

[![An English request for two forms of 水](two-forms-en.png)](https://lachlan.lazying.art/EquiSymbol/forms.html?lang=en&q=Show%20%E6%B0%B4%20in%20seal%20script%2C%20then%20bronze.)

The page runs locally after the first load. It accepts typed text, IDs, sheets, camera images and drawings. Automatic cuts can miss, especially on worn pages. The original pixels remain inspectable. A strip exported as HTML or framed PNG can return without needing a text label. The 46-byte binary address needs the **same input and edition**. Individual packet fields use the [EquiSymbol code](../wire/).

[![A drawing carried back to the output without assigning a character](unnamed.png)](https://lachlan.lazying.art/EquiSymbol/forms.html?lang=en)

## What to expect

The [model](../) handles short requests about a single heading or particular pictures, including requests for an absent field. Some requests produce the wrong heading, order or picture. Pinyin and English glosses are fields from [Unihan](https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip). The [source list](../plates.json) and the page credits identify the [Commons drawings](https://commons.wikimedia.org/wiki/Commons:Ancient_Chinese_characters). A drawing represents an example of a form. The three classes and a displayed order do not imply direct historical descent. Selection from a catalogue is different from translating an inscription.

The exact plate recognizer distinguishes the original edition's 128 by 128 RGBA images, including any lack of a unique owner. The [optical suggestions](../camera/) can be wrong on scans and unfamiliar drawings. They never replace the user's mark.

## Reuse a reply

From a checkout with the reader weights, Python dependencies and Node.js installed, run the following commands in the repository root. Each writes a new directory.

```sh
python -m radial.trace_forms --text '水' --out water
python -m radial.trace_forms --sheet water/ask.html --packet water/address.bin --out received
python -m radial.trace_forms --image water/glyphs.png --out reread
```

The files include the original input sheet, a framed PNG, an output sheet, a 46-byte packet and a selection record. Opening the standalone web page needs neither Python nor a model server.

## Verification

The public HTML file has 33,076,629 bytes. Its SHA-256 is `cdf871d2012fce349801baa7f14425f08e38c70da01c0ccb8566f30a585da8ed`. The [bindings](bindings.json) identify the learned states and the gallery. The [browser trial](browser.json) covers 28 offline checks including a [narrow screen](narrow-en.png), [Chinese output](two-forms.png) and the [opening page](opening.png). The exact plate check accepted all 3,476 originals and refused a one-pixel change to each. The browser exercised in-memory downloads and verified the received files, with some repeated downloads suppressed by the browser.

The [separate comparison](parity.json) matched native selection and delivery on 6,882/6,882 reserved public requests, including model errors. The largest observed differences in position and list scores were 0.000034 and 0.000142. This validates the implementation on that panel. The [experimental results](../) measure correctness.
