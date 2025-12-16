import re, json, pandas as pd

IN_CSV  = "/project/nlp-work11/ryotaro-k/meme/dev_infer/merged_dev_predictions_only.csv"
OUT_CSV = "/project/nlp-work11/ryotaro-k/meme/dev_infer/merged_dev_predictions_only.with_qa.csv"

df = pd.read_csv(IN_CSV)
for col in ["pred_cat","qa_group","qa_evidence","model_explanation","raw_json","meme_text"]:
    if col not in df.columns: df[col] = ""

def take(s, pat, flags=0):
    if not s: return ""
    m = re.search(pat, s, flags)
    return m.group(1).strip() if m else ""

def parse_answer(raw_json):
    # "answer" テキストを取り出す
    if not isinstance(raw_json, str): return ""
    try:
        obj = json.loads(raw_json)
        ans = obj.get("answer", "")
        return ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False)
    except Exception:
        return raw_json  # ダメ元

def normalize_label(x):
    t = str(x).strip().lower().replace(" ", "_")
    if "not" in t and "hateful" in t: return "not_hateful"
    if "hateful" in t and "not" not in t: return "hateful"
    if t in {"0","1"}: return "hateful" if t=="1" else "not_hateful"
    return t or ""

rows = []
for _, r in df.iterrows():
    pred_cat = str(r.get("pred_cat",""))
    group = str(r.get("qa_group",""))
    evid  = str(r.get("qa_evidence",""))
    expl  = str(r.get("model_explanation",""))
    ans   = parse_answer(r.get("raw_json",""))

    # 無い項目は answer から抽出
    if not pred_cat.strip():
        pred_cat = take(ans, r"(?i)prediction\s*:\s*([^\n\r]+)")
    if not group.strip():
        group = take(ans, r"(?i)group\s*:\s*([^\n\r]+)")
    if not evid.strip():
        evid = take(ans, r"(?i)evidence\s*:\s*([^\n\r]+)")
    if not expl.strip():
        expl = take(ans, r"(?i)explanation\s*:\s*(.+)", flags=re.S)

    pred_cat = normalize_label(pred_cat)

    # それでも evidence / explanation が空なら簡易補完
    if not evid:
        mt = str(r.get("meme_text","")).strip()
        evid = f'Text cue: "{mt[:80]}..."' if mt else "N/A"
    if not expl:
        expl = "The meme content does not target a protected group." if pred_cat=="not_hateful" \
               else "The meme contains derogatory or demeaning content toward a group."

    rr = r.to_dict()
    rr["pred_cat"] = pred_cat
    rr["qa_group"] = group or "None"
    rr["qa_evidence"] = evid
    rr["model_explanation"] = expl.strip()
    rows.append(rr)

pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
print("[OK] wrote:", OUT_CSV)