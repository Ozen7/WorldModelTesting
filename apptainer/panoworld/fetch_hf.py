"""Download the Hugging Face files PanoWorld's inference loads, and nothing else.

Run inside a container with huggingface_hub (panoworld.sif, or worldmirror.sif before it is
built), with HF_HOME pointing at the PanoWorld HF cache; apptainer/panoworld/fetch_weights.sh
does that. Arguments: "open" (ungated files), "gated" (needs a token), or both.

Every file below was found by reading the code that generate_pano.py --v3 runs:
  * text encoder: cosmos_predict2/_src/predict2/text_encoders/text_encoder.py loads the whole
    Cosmos-Reason1-7B folder (Qwen2.5-VL-7B weights) through checkpoint_db.py (uuid cb3e3ffa),
    and reason1/tokenizer/processor.py loads its tokenizer/processor files (uuid 7219c6c7,
    same repo and revision). snapshot_download(allow_patterns=["*"]) at that revision.
  * SigLIP2: generate_pano.py calls SiglipVisionModel.from_pretrained(
    "google/siglip2-so400m-patch14-384") with no revision, so main is pinned here by writing
    refs/main; only config.json and model.safetensors are read.
  * base DiT: config.py's default model "2B/post-trained" (uuid 81edfebe) -> hf_hub_download
    of one .pt at revision 15a82a2e. GATED (nvidia/Cosmos-Predict2.5-2B, license click-through).
  * Wan2.1 VAE (tokenizer.pth, uuid 685afcaa): checkpoint_db.py pins revision 6787e176, which no
    longer exists on the Hub ("Invalid rev id", 2026-11-07). Upstream's fallback for a failed
    download is COSMOS_LOCAL_CHECKPOINTS/tokenizer.pth, so the same file is fetched from revision
    15a82a2e (the base DiT's commit) into local_checkpoints/. GATED.
Guardrail models (Cosmos-Guardrail1, Llama-Guard-3-8B) and the 14 GB test set are not fetched:
generate_pano.py never builds the guardrails.
"""
import os
import sys

from huggingface_hub import HfApi, hf_hub_download

OPEN = [
    ("nvidia/Cosmos-Reason1-7B", "3210bec0495fdc7a8d3dbb8d58da5711eab4b423",
     ["config.json", "generation_config.json", "chat_template.json", "preprocessor_config.json",
      "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json",
      "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
      "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"], None),
    ("google/siglip2-so400m-patch14-384", "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
     ["config.json", "model.safetensors"], "main"),
]
GATED = [
    ("nvidia/Cosmos-Predict2.5-2B", "15a82a2ec231bc318692aa0456a36537c806e7d4",
     ["base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt"], None),
]
# Fetched into a plain folder for COSMOS_LOCAL_CHECKPOINTS (see above).
GATED_LOCAL = [("nvidia/Cosmos-Predict2.5-2B", "15a82a2ec231bc318692aa0456a36537c806e7d4", "tokenizer.pth")]
LOCAL_DIR = os.environ.get("COSMOS_LOCAL_CHECKPOINTS", "/weights/PanoWorld/local_checkpoints")

api = HfApi()


def expected_sizes(repo, rev, files):
    info = api.model_info(repo, revision=rev, files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    missing = [f for f in files if f not in sizes]
    assert not missing, f"{repo}@{rev}: not on the Hub: {missing}"
    return sizes


def fetch(repo, rev, files, ref):
    sizes = expected_sizes(repo, rev, files)
    total = sum(sizes[f] for f in files)
    print(f"== {repo}@{rev[:8]}: {len(files)} files, {total / 1e9:.2f} GB", flush=True)
    for f in files:
        path = hf_hub_download(repo, f, revision=rev)
        assert os.path.getsize(path) == sizes[f], f"size mismatch: {path}"
        print(f"   ok {f} ({sizes[f] / 1e9:.3f} GB)", flush=True)
    if ref:  # let an unpinned from_pretrained(repo) resolve offline to this exact commit
        cache = os.path.join(os.environ["HF_HOME"], "hub", "models--" + repo.replace("/", "--"))
        os.makedirs(os.path.join(cache, "refs"), exist_ok=True)
        with open(os.path.join(cache, "refs", ref), "w") as fh:
            fh.write(rev)
        print(f"   refs/{ref} -> {rev}", flush=True)


which = set(sys.argv[1:]) or {"open"}
if "open" in which:
    for item in OPEN:
        fetch(*item)
if "gated" in which:
    if not (os.environ.get("HF_TOKEN") or os.environ.get("HF_TOKEN_PATH")):
        sys.exit("gated files need a Hugging Face token that has accepted the Cosmos-Predict2.5-2B license")
    for item in GATED:
        fetch(*item)
    for repo, rev, f in GATED_LOCAL:
        size = expected_sizes(repo, rev, [f])[f]
        path = hf_hub_download(repo, f, revision=rev, local_dir=LOCAL_DIR)
        assert os.path.getsize(path) == size, f"size mismatch: {path}"
        print(f"== {repo}@{rev[:8]}: {f} -> {path} ({size / 1e9:.3f} GB)", flush=True)
print("[done]")
