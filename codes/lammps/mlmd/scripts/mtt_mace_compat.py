"""Run `mtt` (metatrain) with mace-torch >= 0.3.15 for the experimental.mace export.

metatrain 2026.4.1's MACE trainer builds the optimizer arguments as an
argparse.Namespace without `lr_params_factors` and `freeze`, which
mace-torch 0.3.15's get_params_options reads (metatrain pins mace-torch
< 0.3.15 in its `mace` extra). This fills in mace's own CLI defaults for
the missing names and then runs mtt unchanged, so `mtt train
options-f32.yaml` (0 epochs: export only) works with the newer mace.

usage: python mtt_mace_compat.py train options-f32.yaml -o <name>-f32.pt
"""
import json
import sys

import metatrain.experimental.mace.trainer as trainer
from metatrain.__main__ import main

MACE_DEFAULTS = {
    "lr_params_factors": json.dumps({"embedding_lr_factor": 1.0, "interactions_lr_factor": 1.0,
                                     "products_lr_factor": 1.0, "readouts_lr_factor": 1.0}),
    "freeze": None,
}
_original = trainer.get_params_options


def get_params_options(args, model):
    for name, value in MACE_DEFAULTS.items():
        if not hasattr(args, name):
            setattr(args, name, value)
    return _original(args, model)


trainer.get_params_options = get_params_options

if __name__ == "__main__":
    sys.argv[0] = "mtt"
    sys.exit(main())
