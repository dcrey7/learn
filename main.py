import argparse
import json
from pathlib import Path

from model import BiEncoderModel


def parse_args():
    parser = argparse.ArgumentParser(description="Run a quick inference test for BiEncoderModel.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="artifacts/bi_encoder_model",
        help="Path to trained model directory.",
    )
    parser.add_argument(
        "--sentence",
        type=str,
        default="Abhishek is a eating mangoes",
        help="Sentence to classify.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs="+",
        default=["Politics", "Technology", "Health", "Sports", "Finance"],
        help="Candidate labels to score against.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model_path)

    if model_path.exists() and (model_path / "bi_encoder_config.json").exists():
        model = BiEncoderModel.from_pretrained(str(model_path))
        model_source = str(model_path)
    else:
        # Fallback: load base model if a trained checkpoint is not present yet.
        model = BiEncoderModel("bert-base-uncased", max_num_labels=len(args.labels))
        model_source = "bert-base-uncased (fallback)"

    model.eval()

    texts = [args.sentence]
    batch_labels = [args.labels]
    output = model.forward_predict(texts, batch_labels)

    print(f"Model source: {model_source}")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
