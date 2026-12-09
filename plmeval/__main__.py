"""Entrypoint for the CLI."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace

from plmeval import __version__


def parse_args() -> Namespace:
    """Parse command line arguments and return as dictionary."""
    parser = ArgumentParser(
        prog="plmeval",
        description="Predict a target brain graph using a source brain graph.",
    )
    parser.add_argument(
        "-v", "--version", action="version", version=f"%(prog)s {__version__}"
    )
    main_args = parser.add_argument_group("main options")
    infer_args = parser.add_argument_group("test options")
    data_args = parser.add_argument_group("dataset options")
    eval_args = parser.add_argument_group("evaluation options")
    main_args.add_argument(
        "-m",
        "--model-name",
        type=str,
        default="default_model_name",
        help="model name to be loaded and used for testing/inference.",
    )
    main_args.add_argument(
        "-de",
        "--device",
        type=str,
        default=None,
        help="The device that model will use.",
        choices=["cpu", "cuda"],
    )
    main_args.add_argument(
        "-t",
        "--train",
        action="store_true",
        help="run the training loop on the target dataset.",
    )
    main_args.add_argument(
        "-i",
        "--infer",
        action="store_true",
        help="run inference loop on the target dataset for either testing or inference purposes.",
    )

    infer_args.add_argument(
        "-l",
        "--load-model",
        action="store_true",
        help="whether to load from the pretrained model files, in --infer mode.",
    )
    infer_args.add_argument(
        "-is",
        "--save-each",
        action="store_true",
        help="whether to store every predicted graph for each subject, in --infer mode.",
    )
    infer_args.add_argument(
        "-f",
        "--fold-id",
        type=int,
        default=None,
        help="from which dataset fold the model is trained on, in --infer mode.",
    )
    infer_args.add_argument(
        "-r",
        "--get-table",
        action="store_true",
        help="whether to store results in a table at the end, in --infer mode.",
    )

    data_args.add_argument(
        "-d",
        "--dataset",
        type=str,
        default="mock_dataset",
        help="dataset name which the operations will be based on.",
        choices=["mock_dataset1", "mock_dataset2"],
    )

    eval_args.add_argument(
        "-em",
        "--eval-metric",
        type=str,
        default="mse",
        help="which evaluation metric should be used when plotting or statistical testing.",
        choices=["mse", "l1"],
    )

    return parser.parse_args()


def main() -> None:
    """Run main function from CLI."""
    args = parse_args()


if __name__ == "__main__":
    main()
