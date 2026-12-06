"""Build a C3P-dar model from the ``model`` config section.

``type`` selects the architecture, the remaining keys are constructor arguments.
The optional ``pretrained`` mapping names the initialization weights of fresh
training (relative paths are relative to the repository); it is ignored when a
trained checkpoint is restored afterwards.
"""

from pathlib import Path

import torch
import yaml

from .. import DCAE, EMPTY_PROMPT, REPOSITORY
from .dino import DinoPPP
from .dit import DiTPPP
from .resnet import ResNetPPP


def build_model(cfg, pretrained=True):
    cfg = dict(cfg)
    kind = cfg.pop("type")
    weights = {k: str(REPOSITORY / v) if v else v for k, v in (cfg.pop("pretrained", None) or {}).items()}
    if kind == "dino":
        return DinoPPP(**cfg, **(weights if pretrained else {}))
    if kind == "resnet":
        return ResNetPPP(**cfg, **(weights if pretrained else {}))
    if kind == "dit":
        model = DiTPPP(**cfg)
        if pretrained:
            model.load_pretrained(**weights)
        return model
    raise ValueError(f"Unknown model type {kind!r}")


def load_model(checkpoint, config=None, device="cpu"):
    """Load published weights or a run checkpoint; return model, config, and optional step.

    Config may be a mapping or YAML path; defaults to <run>/config.yaml.
    """
    checkpoint = Path(checkpoint)
    if config is None:
        config = checkpoint.parent.parent / "config.yaml"
    if isinstance(config, (str, Path)):
        config = yaml.safe_load(Path(config).read_text())
    model = build_model(config["model"], pretrained=False)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = saved.get("state_dict", saved)
    if state and all(key.startswith("model.") for key in state):
        state = {key.removeprefix("model."): value for key, value in state.items()}
    if config["model"]["type"] == "dit" and any(key.startswith("ppp_decoder.") for key in state):
        pretrained = config["model"].get("pretrained", {})
        model.load_legacy_weights(state, REPOSITORY / pretrained.get("dcae_path", DCAE),
                                 REPOSITORY / pretrained.get("empty_prompt_path", EMPTY_PROMPT))
    else:
        model.load_state_dict(state, strict=True)
    return model.to(device).eval(), config, saved.get("global_step")
