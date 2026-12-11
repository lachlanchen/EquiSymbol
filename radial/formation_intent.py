"""Word-aware bilingual question features for the trained formation reader."""
import math
import re
import unicodedata
from collections import Counter

from radial.visual_strength import layout


def terms(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    result = []
    for segment in re.findall(r"[a-z]+(?:[ '-][a-z]+)*|[\u3400-\u9fff]+", text):
        if segment.isascii():
            units = re.findall(r"[a-z]+", segment)
            join, lengths = " ", (1, 2)
        else:
            units = list(segment)
            join, lengths = "", (1, 2, 3)
        for length in lengths:
            result.extend(join.join(units[i:i+length]) for i in range(len(units)-length+1))
    return result


class FormationChoice:
    def __init__(self, state):
        self.layout = state["layout"]
        self.terms = state["terms"]
        self.bias = state["bias"]
        self.threshold = state["threshold"]

    def intent_margin(self, text):
        numerator = norm = 0.
        for term, count in Counter(terms(text)).items():
            if term in self.terms:
                idf, weight = self.terms[term]
                value = (1 + math.log(count)) * idf
                numerator += value * weight
                norm += value * value
        return self.bias + numerator / (math.sqrt(norm) if norm else 1.) - self.threshold

    def choose(self, turns, images):
        if not images:
            return False
        text = " ".join(t["text"] for t in turns[-1]["content"] if t["type"]=="text")
        if self.intent_margin(text) <= 0:
            return False
        return all(float(layout(im) @ self.layout["weights"]) + self.layout["bias"] > 0 for im in images)
