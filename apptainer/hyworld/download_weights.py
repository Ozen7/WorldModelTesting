"""Download the weights HY-Pano 2.0's Qwen-Image-Edit backend loads, at pinned revisions,
into a Hugging Face cache (HF_HOME), so the upstream code finds them by repo ID with
HF_HUB_OFFLINE=1:

  apptainer/run_hyworld.sh download pano     # Qwen-Image-Edit-2509 + HY-Pano 2.0 LoRA (58.6 GB)

World generation (WorldNav, WorldStereo, 3DGS) was left out by the user's choice
(2026-11-07); its weights are listed in docs/hyworld-generation.md.

Only the files the code loads are fetched (allow patterns below). Each file's size is
checked against the Hugging Face tree API after the download, and refs/main is pointed
at the pinned commit so `from_pretrained("<repo>")` resolves to it offline.
Set VERIFY=1 to also check every LFS file's SHA256 (slow on network storage).
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

from huggingface_hub import snapshot_download

# repo, pinned commit (resolved 2026-11-07 via /api/models/<repo>), allow patterns
GROUPS = {
    "pano": [
        ("Qwen/Qwen-Image-Edit-2509", "d3968ef930e841f4c73640fb8afa3b306a78167e",
         ["model_index.json", "processor/*", "scheduler/*", "text_encoder/*", "tokenizer/*",
          "transformer/*", "vae/*"]),
        ("tencent/HY-World-2.0", "d78a16c91c7a56488894a1c8de4f5c7cc28aa8b0",
         ["HY-Pano-2.0/pytorch_lora_weights.safetensors"]),
    ],
}


def api_tree(repo, rev):
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    headers = {}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    files = []
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
            files += json.load(r)
            link = r.headers.get("Link", "")
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return {f["path"]: f for f in files if f["type"] == "file"}


def matches(path, patterns):
    from fnmatch import fnmatch
    return patterns is None or any(fnmatch(path, p) for p in patterns)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(repo, rev, patterns):
    tree = api_tree(repo, rev)
    want = {p: f for p, f in tree.items() if matches(p, patterns)}
    total = sum(f.get("lfs", {}).get("size", f["size"]) for f in want.values())
    print(f"[download] {repo}@{rev[:10]}: {len(want)} files, {total / 1e9:.2f} GB", flush=True)
    t0 = time.time()
    root = snapshot_download(repo, revision=rev, allow_patterns=patterns, max_workers=8)
    for p, f in want.items():
        local = os.path.join(root, p)
        size = f.get("lfs", {}).get("size", f["size"])
        actual = os.path.getsize(local)
        if actual != size:
            sys.exit(f"[error] size mismatch {repo}/{p}: {actual} != {size}")
        if os.environ.get("VERIFY") == "1" and "lfs" in f:
            if sha256(local) != f["lfs"]["oid"]:
                sys.exit(f"[error] sha256 mismatch {repo}/{p}")
    # snapshot_download by commit hash does not move refs/main; point it at the pin.
    refs = os.path.join(os.path.dirname(os.path.dirname(root)), "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w") as fh:
        fh.write(rev)
    print(f"[ok] {repo}: {total / 1e9:.2f} GB in {time.time() - t0:.0f} s -> {root}", flush=True)


def main():
    groups = sys.argv[1:] or ["pano"]
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set")
    for g in groups:
        for repo, rev, patterns in GROUPS[g]:
            fetch(repo, rev, patterns)


if __name__ == "__main__":
    main()
