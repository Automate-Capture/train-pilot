#!/usr/bin/env python3
# ruff: noqa: E501
"""Figures for the README. Run: python3 figures.py  (writes into the folder above)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figkit import Fig  # noqa: E402

OUT = Path(__file__).resolve().parent.parent


def decision() -> Fig:
    f = Fig(
        760, 340,
        "One run of TrainPilot for the small_cnn model: profile_workload looks up a fixed "
        "profile, the hardware state records whether ane_trainer can be imported and how busy "
        "the CPU is, think applies a short list of rules and picks the ane backend, and act "
        "calls TrainingEnvironment, which trains a small network for one epoch on the CPU.",
    )
    f.tag(24, 22, "One run: small_cnn, 100 samples, CPU 30% busy")
    y, h = 54, 64
    f.box(24, y, 130, h, "small_cnn", "100 samples", id="in")
    f.box(184, y, 160, h, "profile_workload", "fixed table: 50,000 params, conv", id="p")
    f.box(374, y, 140, h, "think", "first matching rule", kind="accent", id="t")
    f.box(544, y, 190, h, "act", "execute_training(ane)", id="a")
    f.link("in", "p")
    f.link("p", "t")
    f.link("t", "a")
    f.box(374, 172, 230, 56, "hardware state", "ane_trainer importable, CPU 30%", id="hw")
    f.arrow((444, 172), (444, 118), _ends=("hw", "t"))
    f.tag(24, 160, "Rules, in order")
    rules = [
        "1  ane_trainer missing: cpu (1.0)",
        "2  recurrent model: cpu (0.95)",
        "3  conv and CPU under 50%: ane (0.85)",
        "4  dense and CPU under 30%: ane (0.7)",
        "5  otherwise: cpu (0.8)",
    ]
    for i, r in enumerate(rules):
        f.text(24, 182 + i * 17, r, "ref")
    f.text(24, 276, "ane backend: one epoch of a 784-128-10 network with ane_trainer.train_step.", "note")
    f.text(24, 293, "cpu backend: the same network and epoch in a plain PyTorch loop.", "note")
    f.text(24, 324, "Rule 3 fires, so the answer is ane. Both backends train that same network, on the CPU.", "say")
    return f


if __name__ == "__main__":
    decision().save(OUT / "decision")
