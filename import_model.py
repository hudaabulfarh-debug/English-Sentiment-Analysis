"""Import a team's existing trained submission ZIP without loading pickle data."""
import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

KEYS = ("roberta", "albert", "bert", "distilbert", "electra", "baseline")
ROOT = Path(__file__).resolve().parent

def import_archive(key, archive, root):
    destination = Path(root) / key
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Move it aside before replacing the model.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / key
        stage.mkdir()
        seen = set()
        for info in z.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            if not parts or any(p in {".", "..", "/"} or "\\" in p or ":" in p for p in parts):
                raise ValueError(f"Unsafe archive entry: {info.filename}")
            if key == "baseline":
                if parts[-1] != "tfidf_logistic_regression.joblib":
                    continue
                relative = Path(parts[-1])
            elif "saved_model" in parts:
                relative = Path(*parts[parts.index("saved_model")+1:])
            else:
                continue
            if relative in seen:
                raise ValueError(f"Duplicate model entry: {relative}")
            seen.add(relative)
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
        if key == "baseline":
            if not (stage / "tfidf_logistic_regression.joblib").is_file():
                raise ValueError("Baseline model is missing from the ZIP.")
        else:
            if not (stage / "config.json").is_file():
                raise ValueError("saved_model/config.json is missing from the ZIP.")
            if not any(stage.glob("*.safetensors")) and not any(stage.glob("pytorch_model*.bin")):
                raise ValueError("No trained weights found inside saved_model.")
            if not (stage / "tokenizer_config.json").is_file():
                raise ValueError("Tokenizer config missing from the exported model.")
        stage.rename(destination)
    return destination

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=KEYS)
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    # Only import trusted model ZIPs produced by your team. Joblib files can execute code when loaded.
    print("Imported:", import_archive(args.model, args.zip, ROOT / "models"))
