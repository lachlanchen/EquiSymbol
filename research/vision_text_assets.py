"""Install the exact three public text sources used by the visual-language trainer."""
from research.chat_assets import fetch
from research.vision_paths import raw_root


def acquire_text():
    root=raw_root()
    dolly="https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/"
    fetch(dolly+"databricks-dolly-15k.jsonl",root/"databricks_dolly_15k/databricks-dolly-15k.jsonl",
          "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec")
    fetch("https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/38b93b75a80b019cc3aad362ca6f5bb0c3908959/data/alpaca_gpt4_data_zh.json",
          root/"alpaca_zh.json","6fcb98c6d79691d1f9a88ef513335da9124e7fdeef5103343f5d9f9a6e8f4903")
    opus="https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/805090dc28bf78897da9641cdf08b61287580df9/en-zh/"
    for split,digest in {
        "train":"e48b522a92493526c39bb9417a5ece77cf406b07c59797bc652072b296914dd9",
        "validation":"ce0428a37c741a3c55ae707ca7b12fc0410b015212ad604f9b305f810188434c",
        "test":"571b811b20859d801561f62a21cc0e8a2fb034dd54bc960bb4b879dc6345fd19",
    }.items():
        fetch(opus+split+"-00000-of-00001.parquet",root/"opus100-en-zh"/(split+".parquet"),digest)
