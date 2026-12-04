"""Full-context ("LoCoMo") baseline.

Puts the whole conversation into the prompt and asks the model each question.
Writes predictions to results/raw/ in the same format as the A-Mem runs.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to experiments/configs/*.yaml")
    args = parser.parse_args()
    raise NotImplementedError("full-context baseline not written yet")


if __name__ == "__main__":
    main()
