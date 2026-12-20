"""The complete text at the visual interface of the reference book."""

from . import prompt

TITLE = (
    "Transcribe just the dictionary headword the reader asks about in this picture. "
    "Keep its original script and spelling. Do not answer the question. "
    "No quotes, punctuation around the word or other text."
)
ROWS = (
    "The first picture is a numbered dictionary page. The second is a question. "
    "Quote the requested rows in the requested order. Write their row numbers "
    "as consecutive digits, then 0 to finish. No spaces or other text."
)
MAX_TITLE = 32
MAX_ROWS = 10


def digits(tokenizer):
    codes = []
    for k in range(10):
        x = tokenizer.encode(str(k), add_special_tokens=False)
        if len(x) != 1 or not 0 <= x[0] < prompt.PAD or tokenizer.decode(x) != str(k):
            raise ValueError("This reader requires ten single ordinary digit actions")
        codes.append(x[0])
    if len(set(codes)) != 10:
        raise ValueError("Indistinguishable digit actions")
    return tuple(codes)


def parts(page):
    return [None, None, ROWS] if page else [None, TITLE]


def query(proc, question, page=None):
    planes = (question,) if page is None else (page, question)
    ids = prompt.script(
        proc.tokenizer, parts(page is not None), [x.length for x in planes]
    )
    return prompt.Prompt(ids, planes)
