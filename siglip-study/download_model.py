"""Download only official pinned public Google SigLIP safe model files."""
from pathlib import Path
import hashlib
import json
import time
import urllib.request

MODEL_ID = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
FILES = {
    "config.json": (432, None),
    "preprocessor_config.json": (368, None),
    "special_tokens_map.json": (409, None),
    "tokenizer_config.json": (711, None),
    "tokenizer.json": (2399357, None),
    "spiece.model": (798330, "1e5036bed065526c3c212dfbe288752391797c4bb1a284aa18c9a0b23fcaf8ec"),
    "model.safetensors": (812672320, "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"),
}
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)
manifest = {"model_id": MODEL_ID, "revision": REVISION, "license": "Apache-2.0", "files": {}}
for name, (expected_bytes, expected_sha) in FILES.items():
    target = MODEL_DIR / name
    if not target.exists():
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
        temp = target.with_suffix(target.suffix+".part")
        h = hashlib.sha256()
        size = 0
        started = time.monotonic()
        with urllib.request.urlopen(url, timeout=45) as response, temp.open("wb") as out:
            while chunk := response.read(1024*1024):
                out.write(chunk)
                h.update(chunk)
                size += len(chunk)
                if size > expected_bytes:
                    raise RuntimeError("download exceeded expected file size")
                if size % (128*1024*1024) == 0:
                    print(name, size, round(time.monotonic()-started, 1), flush=True)
                if time.monotonic()-started > 600:
                    raise TimeoutError("bounded per-file download time exceeded")
        digest = h.hexdigest()
        if size != expected_bytes or (expected_sha is not None and digest != expected_sha):
            raise RuntimeError("official source size or SHA256 did not match")
        temp.replace(target)
    else:
        size = target.stat().st_size
        h = hashlib.sha256()
        with target.open("rb") as f:
            while chunk := f.read(1024*1024):
                h.update(chunk)
        digest = h.hexdigest()
    assert size == expected_bytes and (expected_sha is None or digest == expected_sha)
    manifest["files"][name] = {"bytes": size, "sha256": digest, "official_lfs_sha256": expected_sha}
    print(f"{name}: {size} bytes verified", flush=True)
(MODEL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
Path("model_provenance.json").write_text(json.dumps(manifest, indent=2)+"\n")
