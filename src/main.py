import argparse
import logging
from pathlib import Path

from src.pipeline import load_config, run_full_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Credit card default risk control project")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config yaml")
    parser.add_argument("--task", default="all", choices=["all", "pipeline", "kb_index"], help="Task to run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    config_path = root / args.config
    config = load_config(config_path)

    if args.task in {"all", "pipeline"}:
        run_full_pipeline(root, config_path)

    if args.task in {"all", "kb_index"}:
        from src.kb_agentic import build_knowledge_index

        out = config["output_paths"]
        agentic = config["agentic"]
        kb_file = root / out["knowledge_base"] / "credit-card.md"
        if kb_file.exists():
            build_knowledge_index(
                root=root,
                source_file=kb_file,
                chroma_path=root / agentic["chroma_path"],
                collection_name=agentic["collection_name"],
                config=config,
                embedding_model=agentic["embedding_model"],
            )


if __name__ == "__main__":
    main()
