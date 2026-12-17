"""Import an original trainTWIN.py checkpoint for generation only."""

import argparse
from pathlib import Path

import torch

from .model import TwinHeadCVAE


def convert(source: Path, destination: Path):
    original = torch.load(source, map_location="cpu", weights_only=True)
    state = original["model_state_dict"]
    hidden = []
    while f"decoder_b.linears.{len(hidden)}.weight" in state:
        hidden.append(state[f"decoder_b.linears.{len(hidden)}.weight"].size(0))
    architecture = dict(
        points=state["decoder_b.out.weight"].size(0) // 3,
        latent_dim=state["encoder.mean_1.weight"].size(0),
        hidden=hidden,
        twin=True,
        surrogate="span" if "surrogate.reg_2.weight" in state else "off",
    )
    model = TwinHeadCVAE(**architecture)
    names = {
        "features.position": "fc_pos",
        "features.blocks.": "fc_",
        "encoder.mean.": "encoder.mean_1.",
        "encoder.log_var.": "encoder.log_var_1.",
        "surrogate.regressor.0": "surrogate.reg_1",
        "surrogate.regressor.2": "surrogate.reg_2",
        "source_decoder": "decoder_a",
        "target_decoder": "decoder_b",
        ".layers.": ".linears.",
        ".output.": ".out.",
    }
    weights = {}
    for key in model.state_dict():
        old = key
        for new_name, old_name in names.items():
            old = old.replace(new_name, old_name)
        tensor = state[old]
        # Legacy inputs ended in (L, q, fck, eta) or, for the surrogate, (q, fck).
        if key in (
            "encoder.mean.weight",
            "encoder.log_var.weight",
            "source_decoder.layers.0.weight",
            "target_decoder.layers.0.weight",
        ):
            tensor[:, [-3, -2]] = tensor[:, [-2, -3]]
        elif key == "surrogate.regressor.0.weight":
            tensor[:, [-2, -1]] = tensor[:, [-1, -2]]
        weights[key] = tensor
    model.load_state_dict(weights)
    # Legacy splits depended on filesystem order. Never guess historical test IDs.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        torch.save(
            dict(
                task="twin",
                architecture=architecture,
                state_dict=model.state_dict(),
                epoch=original["epoch"],
                test_ids=[],
            ),
            stream,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
