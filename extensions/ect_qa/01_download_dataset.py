from pathlib import Path
from huggingface_hub import snapshot_download


# Project directory
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "ect_qa"

DATASET_ID = "austinmyc/ECT-QA"


def download_dataset() -> None:

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading ECT-QA dataset...")

    snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        local_dir=DATA_DIR,
        allow_patterns=[
            "data/old/*.json",
            "data/new/*.json",
            "questions/*.json",
            "README.md"
        ]
    )

    print("Download completed.")


def verify_dataset() -> None:

    old_files = list((DATA_DIR / "data" / "old").glob("*.json"))
    new_files = list((DATA_DIR / "data" / "new").glob("*.json"))
    questions = list((DATA_DIR / "questions").glob("*.json"))

    print(f"Historical documents: {len(old_files)}")
    print(f"New documents: {len(new_files)}")
    print(f"Total documents: {len(old_files) + len(new_files)}")
    print(f"Question files: {len(questions)}")

    for file in sorted(questions):
        print(f" - {file.name}")


if __name__ == "__main__":
    download_dataset()
    verify_dataset()