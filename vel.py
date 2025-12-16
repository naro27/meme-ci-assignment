# verify_qwen3_vl_30b_a3b.py
from pathlib import Path
import json
from huggingface_hub import HfApi
from safetensors import safe_open
from transformers import AutoConfig

REPO = "Qwen/Qwen3-VL-30B-A3B-Instruct"
LOCAL = Path("/project/nlp-work11/ryotaro-k/meme/Qwen3-VL-30B-A3B-Instruct")  # あなたの保存先

def ok(msg):  print(f"[OK]  {msg}")
def warn(msg):print(f"[!?]  {msg}")
def bad(msg): print(f"[NG]  {msg}")

assert LOCAL.exists(), f"not found: {LOCAL}"

# 1) 必須ファイルの存在
required_globs = [
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "image_processor*.json",
]
missing = []
for pat in required_globs:
    if not any(LOCAL.glob(pat)):
        missing.append(pat)
if missing:
    bad(f"必須ファイルが見つからない: {missing}")
else:
    ok("必須ファイル一式が見つかった")

# 2) シャード 13 個が揃っているか
shards = sorted(LOCAL.glob("model-*-of-00013.safetensors"))
if len(shards) != 13:
    bad(f".safetensors シャード数が不正: {len(shards)} / 13")
else:
    ok("13分割の .safetensors が揃っている")

# 3) index.json と実ファイルの整合（どの重みがどのシャードか）
index_path = LOCAL / "model.safetensors.index.json"
if index_path.exists():
    idx = json.loads(index_path.read_text())
    weight_map = idx.get("weight_map", {})
    shard_names_from_index = set(Path(p).name for p in weight_map.values())
    shard_names_local = set(p.name for p in shards)
    miss_from_local = shard_names_from_index - shard_names_local
    extra_local = shard_names_local - shard_names_from_index
    if miss_from_local:
        bad(f"indexにあるがローカルに無いシャード: {sorted(miss_from_local)}")
    if extra_local:
        warn(f"ローカルにあるがindexに無いシャード: {sorted(extra_local)}")
    if not miss_from_local:
        ok("index.json とローカルのシャード対応が一致")
else:
    bad("model.safetensors.index.json が見つからない")

# 4) 破損チェック：各シャードをメタだけ開いて鍵一覧が読めるか
broken = []
total_tensors = 0
total_bytes = 0
for p in shards:
    try:
        with safe_open(str(p), framework="pt") as f:
            keys = list(f.keys())
            total_tensors += len(keys)
        total_bytes += p.stat().st_size
    except Exception as e:
        broken.append((p.name, str(e)))
if broken:
    for n, e in broken:
        bad(f"破損の可能性: {n} | {e}")
else:
    ok(f"全シャードのメタ読み取りに成功（テンソル数合計: {total_tensors}）")
    size_gb = total_bytes / (1024**3)
    print(f"    13シャード合計サイズ: {size_gb:.2f} GiB（付随ファイルを除く）")

# 5) Hub 側とファイル差分（ネット接続が必要）
try:
    api = HfApi()
    remote_files = set(api.list_repo_files(REPO))
    local_files = set(str(p.relative_to(LOCAL)).replace("\\","/") for p in LOCAL.rglob("*") if p.is_file())
    # よくあるノイズを除外
    ignore_suffix = (".lock",)
    remote_files = {f for f in remote_files if not f.endswith(ignore_suffix)}
    local_files  = {f for f in local_files  if not f.endswith(ignore_suffix)}

    missing_remote = {f for f in remote_files if f not in local_files}
    extra_local    = {f for f in local_files  if f not in remote_files and not f.endswith(".tmp")}

    if missing_remote:
        warn(f"Hubにあるがローカルに無いファイル（後で snapshot_download を再実行で埋まる）: {sorted(list(missing_remote))[:10]}{' ...' if len(missing_remote)>10 else ''}")
    else:
        ok("Hubとローカルのファイル集合が一致（無視ファイル除く）")

    if extra_local:
        warn(f"ローカルにのみ存在（古い残骸など）: {sorted(list(extra_local))[:10]}{' ...' if len(extra_local)>10 else ''}")
except Exception as e:
    warn(f"Hubとの差分チェックはスキップ（ネット不通?）: {e}")

# 6) ざっくり設定メタが読めるか（重みはロードしない）
try:
    cfg = AutoConfig.from_pretrained(LOCAL, trust_remote_code=True)
    ok(f"config 読み込みOK: model_type={cfg.model_type}")
except Exception as e:
    warn(f"config 読み込みに失敗: {e}")

print("\n== 概況 ==")
print("OK がすべて出ていて NG が無ければ、ダウンロードは問題なしと判断して良いです。")
