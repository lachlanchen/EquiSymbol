"""Selection of a published reference among challenge sets and system outputs."""

import xml.etree.ElementTree as xml
import pytest

from research.paired_meaning.news import segments


SAMPLE = """<dataset id="newstest2021">
<doc origlang="en" id="test" testsuite="challenge"/>
<doc origlang="en" id="main">
<src lang="en"><p><seg id="1">A &amp; B</seg></p><p><seg id="2">C</seg></p></src>
<ref lang="zh" translator="B"><p><seg id="1">丢弃</seg></p></ref>
<hyp lang="zh"><p><seg id="1">未使用</seg></p></hyp>
<ref lang="zh" translator="A"><p><seg id="1">甲乙</seg><seg id="2">丙</seg></p></ref>
</doc></dataset>"""


def pairs(src):
    return list(segments(xml.fromstring(src), "en", "zh"))


def test_reference():
    assert pairs(SAMPLE) == [("main", 1, "A & B", "甲乙"), ("main", 2, "C", "丙")]


@pytest.mark.parametrize(
    "a,b",
    [
        ('id="2">丙', 'id="1">丙'),
        ("甲乙", " "),
        ('translator="B"', 'translator="A"'),
        ('origlang="en"', 'origlang="zh"'),
        ('<seg id="2">C</seg>', ""),
        ('<doc origlang="en" id="main">', '<doc origlang="en" id="">'),
    ],
)
def test_reject(a, b):
    with pytest.raises(ValueError):
        pairs(SAMPLE.replace(a, b))
