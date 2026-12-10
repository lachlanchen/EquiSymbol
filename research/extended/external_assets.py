"""Retrieve two immutable, original external checkpoints with weight digests."""
from pathlib import Path
from research.chat_assets import fetch, checksum

BASE = Path(".local/story-external")
SPECS = {
    "qwen_base":("Qwen/Qwen3-0.6B-Base","da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
             "model.safetensors","cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"),
    "published_8m":("roneneldan/TinyStories-8M","8612e3b15c66ffa94eaa6ee0de5c96edd2d630af",
             "pytorch_model.bin","22c355bfabebc1f6c861b3f5d7a801e96c7f6da4af4bb0f7780096ab82ea6716")
}


def assets():
    for arm,(repo,revision,weight,pin) in SPECS.items():
        root = BASE/arm
        names = ["config.json","tokenizer.json","tokenizer_config.json",weight]
        names += ["special_tokens_map.json"] if arm=="published_8m" else ["generation_config.json"]
        for name in names:
            p = root/name
            cache = Path.home()/".cache/huggingface/hub"/("models--"+repo.replace("/","--"))/"snapshots"/revision/name
            if cache.is_file() and not p.exists():
                p.parent.mkdir(exist_ok=True,parents=True)
                p.symlink_to(cache.resolve())
            fetch(f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true",p,pin if name==weight else None)


if __name__=="__main__":
    assets()
