"""Choose a pictured reading adapter using the same evidence prefill as the released chat."""
from pathlib import Path
import json

import numpy as np
import torch
from safetensors.torch import load_file
from radial.vision_evidence import EvidenceChat, state_feature
from research.chat_assets import checksum

READING = Path("models/vision-chat/controls/paired-reading.safetensors")
GATE = READING.with_suffix(".json")
EARLIER = GATE.with_name("page-utility.json")


class PairedReader(EvidenceChat):
    def __init__(self, device, parent, configuration=GATE):
        super().__init__(device, parent, EARLIER)
        config = json.loads(configuration.read_bytes())
        if config["previous"] != self.bundle or config["reading"] != checksum(READING):
            raise ValueError("Paired reader requires its fitted residuals")
        self.bundle = checksum(configuration)
        self.reader_coef = np.array(config["coefficients"], dtype=np.float64)
        self.reader_bias = config["bias"]
        self.reader_threshold = config["threshold"]
        self.states["reading"] = load_file(str(READING), device=str(self.device))
        self.weights["reading"] = config["reading"]

    @torch.inference_mode()
    def route(self, turns, images):
        choice = "parent"
        evidence_score = reading_score = None
        if images:
            self.select("specialist")
            feature = state_feature(self, self.encode(turns, images)).astype(np.float64)
            evidence_score = float(self.coefficients @ feature + self.bias)
            reading_score = float(self.reader_coef @ feature + self.reader_bias)
            if evidence_score >= self.threshold:
                choice = "specialist"
            elif reading_score >= self.reader_threshold:
                choice = "reading"
        self.select(choice)
        self.last_evidence = dict(bundle=self.bundle, selected=choice, adapter=self.weights[choice],
                                  score=evidence_score, reading_score=reading_score)
        return self.last_evidence
