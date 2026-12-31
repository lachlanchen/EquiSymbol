"""CPU construction from immutable release identities. No answers or benchmark inputs."""

from pathlib import Path

HOME = Path(__file__).resolve().parents[2] / ".local/stream-v1"
# Source anchors: evidence/stream-v1/reading-together/{read-full,result,check}.json
MIX_RECEIPTS = (
    "af1f2d79043025dab18d501d30b936b32fe7e97a13d9c6ec38fba6c79c354643",
    "761af79a2b22d12834a487b23f2d66ca9a3dcdfcd98f793cf3fcde101ef68b03",
    "6d2a5481e7950d98f6408fb4704650b0082db8089667b27d52c7a0222296e476",
)
TRANSFER = {
    "arm": "full",
    "bank": [
        "b46332508b689f18df86db649d843f5bafccf4014262c5189c7ea337f55fe201",
        "e6caac35fed41257538bfe71d30c9eb879cfc935354088babeafc21a823c0296",
        "09d73f85b70e02f23ad22545d688e3bf52f2ef08dbac20739f45051f1015bccb",
        "9036b8620913c9b6e24c8876d5a2ac21aa396bca89d15a2f076f669933d8a654",
        "a43d4be758cfa4caa417317d770afdc2030461e4cc9133a48c09721e1cae15f8",
        "c7587a2f75b2d2c968fd16630b7c1c85e3d3b30d958472536b898051de9d59cf",
        "59081c9fd504bc19ca00a73208818ca5c3a434e388fbfb0ef6dc84bef2552457",
        "5093fcc00488f14faa9efae8206b61ce75f1b36486a89b8a45ad4d35023676c3",
    ],
    "camera": "53588d278a7c1262b1c00baf21f1875e941776ff21e567a57cf2a6ea2bb0c0de",
    "joint": "4044446e1f9158e5a0a263e7513466dfc2c039b4a672596680b24ec6ba601bf8",
    "state": "01399b5b006000b40673d1d791acd7de4b08bacb82a9b140f4e4d60def0f69b2",
}
EXTRA = {
    "mixed": dict(
        title="English & Chinese · Full",
        title_zh="中英文 · Full",
        previous=True,
        research=True,
        pin=TRANSFER["state"],
        purpose="Explore a shared model trained on both languages. It can decline or quote the page.",
        purpose_zh="试用中英文联合训练的模型。它可以引用原文或弃答。",
    )
}


def mixed():
    from .. import shared_turns as models

    class Student(models.Release):
        def __post_init__(self):
            if self.arm != TRANSFER["arm"]:
                raise ValueError("Unknown study reader")
            models.Release("shared", self.state, self.bank, self.joint, self.camera)

    return models.Reader.restore(
        Student(**TRANSFER), root=HOME / "reading-together", device="cpu", graphs=False
    )


NUMERICAL_RECEIPTS = (
    "3293333e00840613e5e04d52875a426250a3d9be06a9be59c3b74bd4fbcc26c6",
    "6f95ec3c8b6e0c3eed480291959bd20b2c744770943a51f7c2e1a5141b237234",
)
NUMERICAL = "places"
EXTRA["math"] = dict(
    title="English · Numbers",
    title_zh="英文 · 数字",
    previous=False,
    calculator=True,
    research=False,
    pin="7891146356eed24b449c52ec692d204d249d626387f48f143b9f713399fa6589",
    purpose="Ask about one quantity in a paragraph. Inspect the numbers used in the calculation.",
    purpose_zh="询问段落中的一个数量，检查参与运算的原文数字。",
)


def restore_extra(name):
    if name == "unified":
        from .unified_answers import Unified

        return Unified(HOME / "retained-answers" / "reader.json", EXTRA[name]["pin"])
    if name == "reviews":
        from .review_quotes import Review

        return Review(HOME / "review-reading", EXTRA[name]["pin"])

    if name == "mixed":
        return mixed()
    if name == "math":
        from ..paragraph_reader import Calculator

        return Calculator.load(
            HOME / "paragraph-arithmetic" / (NUMERICAL + ".safetensors"),
            pin=EXTRA[name]["pin"],
            arm=NUMERICAL,
        )
    raise ValueError("Unknown reader")


REUSE = True
REUSE_CHECK = "f5675e6caab32ff245ac195c2e29748d4df97def50f342237cac68fce7b9f162"
FOCUS = dict(
    verification="2c18986af77093365feb631e7546cdffe4e8ec6287309e50c4e03bcd4737d2cd",
    compact=True,
)
BILINGUAL = dict(
    en=False,
    zh=True,
    receipt="0be3e7c2404453f7849c4e1a0adc4964cc7641eff929f08431c85fe3cd322c09",
)
BILINGUAL_FAST = True

EXTRA["reviews"] = dict(
    title="English · Review evidence",
    title_zh="英文 · 评论原文",
    purpose="Find what one review says about a product or service. The reader can withhold an unsupported quote.",
    purpose_zh="从一篇英文评论中查找证据。原文不支持时可弃答。",
    previous=False,
    pin="d657bb8e69a928398df82c8e244d31386ff2e1354ea10356b790da279b452c09",
    can_decline=True,
    research=False,
    verification="1061fb5b4a466c664b7094ca584adb2fcbda58c4dbb8f21275edf236c9e6d9cd",
)

EXTRA["unified"] = dict(
    title="English & Chinese · Answer or calculate",
    title_zh="中英文 · 作答或计算",
    pin="cfe56f4eb7ea83c443226e2eb6ec9c8d6b0ae2e3d3803b96293bfc376703b0b3",
    verification="c835fd8e33e6e7f5d5535a72a240501854ad98db2c5331993ea3592d5b980431",
    can_decline=True,
    previous=False,
    research=False,
    purpose="Read one question. The reader can quote, calculate with numbers on the page or decline. Check its choice against the original marks.",
    purpose_zh="每次读一个问题。模型可以引用原文、计算或弃答。请核对所引用的字形。",
)
