"""Download and verify the official PlantDoc classification test split."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "pratikkayal/PlantDoc-Dataset"
TEST_COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"
API = f"https://api.github.com/repos/{REPO}"
RAW = f"https://raw.githubusercontent.com/{REPO}"


def get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "farm-fl-external-validation/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.load(response)


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def download_one(entry: dict, data_root: Path) -> dict:
    repo_path = entry["path"]
    category = repo_path.split("/", 2)[1]
    digest_name = hashlib.sha256(repo_path.encode("utf-8")).hexdigest()[:16]
    suffix = Path(urllib.parse.unquote(repo_path)).suffix.lower() or ".jpg"
    local_rel = Path(category) / f"{digest_name}{suffix}"
    target = data_root / local_rel
    if target.is_file():
        data = target.read_bytes()
    else:
        url = f"{RAW}/{entry['commit']}/{urllib.parse.quote(repo_path, safe='/')}"
        error = None
        for attempt in range(4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "farm-fl-external-validation/1.0"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = response.read()
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                error = exc
                if attempt == 3:
                    raise RuntimeError(f"download failed for {repo_path}: {error}") from error
                time.sleep(1.5 * (attempt + 1))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    observed_blob = git_blob_sha1(data)
    if observed_blob != entry["sha"]:
        target.unlink(missing_ok=True)
        raise ValueError(f"Git blob mismatch for {repo_path}: {observed_blob} != {entry['sha']}")
    return {"source_path": repo_path, "category": category,
            "local_path": local_rel.as_posix(), "git_blob_sha1": observed_blob,
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("federated/external_validation/plantdoc_test_data"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    commit = TEST_COMMIT
    tree = get_json(f"{API}/git/trees/{commit}?recursive=1")
    files = [dict(item, commit=commit) for item in tree["tree"]
             if item.get("type") == "blob" and item.get("path", "").startswith("test/")]
    if tree.get("truncated"):
        raise RuntimeError("GitHub returned a truncated repository tree")
    if not files:
        raise RuntimeError("official test split is empty")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda entry: download_one(entry, output), files))
    categories = sorted({record["category"] for record in records})
    metadata = {
        "source_repository": f"https://github.com/{REPO}",
        "source_commit": commit,
        "source_split": "test/",
        "dataset_paper": "Singh et al., PlantDoc: A Dataset for Visual Plant Disease Detection (CoDS-COMAD 2020)",
        "paper_url": "https://doi.org/10.1145/3371158.3371196",
        "license": "CC BY 4.0 as stated by the dataset repository",
        "license_url": f"https://github.com/{REPO}/blob/{commit}/LICENSE.txt",
        "important_scope": "Internet-sourced in-the-wild benchmark images; not images collected by this project from farms.",
        "image_count": len(records), "category_count": len(categories),
        "categories": categories, "records": records,
    }
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in metadata.items() if key != "records"},
                     indent=2, ensure_ascii=False))
    print(f"Verified {len(records)} files against GitHub blob hashes; manifest: {manifest}")


if __name__ == "__main__":
    main()
