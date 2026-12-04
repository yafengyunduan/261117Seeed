"""Check runtime assets or explicitly fetch the default models."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def asset_status(path, item):
    if not path.is_file():
        return "MISSING"
    if path.stat().st_size != item["size_bytes"]:
        return "SIZE_MISMATCH"
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "OK" if digest.hexdigest() == item["sha256"] else "HASH_MISMATCH"


def download_asset(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(item["download_url"], headers={"User-Agent": "rebot-grasp-assets/1"})
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as output:
        temporary = Path(output.name)
        try:
            with urlopen(request, timeout=60) as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            output.close()
            if asset_status(temporary, item) != "OK":
                raise ValueError("downloaded file differs from the recorded size or SHA256")
            try:
                path.hardlink_to(temporary)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--models-only", action="store_true", help="只检查有固定下载来源的四个默认模型资源")
    group.add_argument("--download", action="store_true", help="下载缺失的默认模型资源并校验 SHA256")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "resources/runtime_assets.json").read_text())
    failed = False
    for item in manifest["assets"]:
        if (args.models_only or args.download) and "download_url" not in item:
            continue
        path = ROOT / item["path"]
        status = asset_status(path, item)
        if args.download and status == "MISSING":
            print(f"DOWNLOADING    {item['path']}", flush=True)
            try:
                download_asset(path, item)
                status = asset_status(path, item)
            except (OSError, ValueError) as exc:
                status = f"DOWNLOAD_ERROR ({exc})"
        print(f"{status:14} {item['path']} ({item['required_for']})", flush=True)
        failed |= status != "OK" and item["required_for"] != "optional upstream demo"
    return 2 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
