"""Run data preparation, training or evaluation from the checkout."""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "prepare": ("lingxirec.data.prepare", "Restore the pinned Amazon data and SID catalog"),
    "prepare-sft": ("lingxirec.data.packing", "Prepare the base model and supervised examples"),
    "train-sft": ("lingxirec.training.sft", "Train the initial full-parameter Qwen model"),
    "train-sid": ("lingxirec.training.sid_sft", "Continue SFT with LoRA and tied SID embeddings"),
    "train-grpo": ("lingxirec.training.grpo", "Run the GRPO comparison from the initial SFT"),
    "evaluate": ("lingxirec.evaluation.ranking", "Fetch a checkpoint, decode or score predictions"),
    "hybrid": ("lingxirec.evaluation.hybrid", "Fit behavior models, select weights or score fusion"),
    "compare": ("lingxirec.evaluation.comparison", "Compare models on paired test requests"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="python -m lingxirec", description=__doc__)
    parser.epilog = "\n".join(f"  {name:<12} {description}" for name, (_, description) in COMMANDS.items())
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("command", choices=COMMANDS, metavar="COMMAND")
    if not args:
        parser.print_help()
        return
    command = parser.parse_args(args[:1]).command
    module, _ = COMMANDS[command]
    import_module(module).main(args[1:])


if __name__ == "__main__":
    main()
