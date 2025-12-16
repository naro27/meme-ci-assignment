#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

def load_ref(jsonl_path: str) -> pd.DataFrame:
    df = pd.read_json(jsonl_path, lines=True)
    # ラベル列の名前ゆれ吸収
    lab = None
    for c in ["ground_truth_label", "label", "gold", "y", "target"]:
        if c in df.columns:
            lab = c; break
    if lab is None:
        raise ValueError(f"ref jsonl に正解ラベル列が見つかりません: {jsonl_path}")
    # 数値/文字どちらにも対応
    y = df[lab]
    if y.dtype.kind in "biufc":
        y_cat = y.map({0:"not_hateful", 1:"hateful"})
    else:
        y_cat = y.astype(str).str.strip().str.lower().map(
            {"0":"not_hateful","1":"hateful","not_hateful":"not_hateful","hateful":"hateful"}
        )
    out = df[["id"]].copy()
    out["gold_cat"] = y_cat
    return out

def load_pred(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # 予測カテゴリ列の決定（文字/数値のどちらでもOK）
    pred_cat = None
    for c in ["pred_cat", "prediction_cat", "prediction", "pred_label", "label"]:
        if c in df.columns:
            pred_cat = c; break
    if pred_cat is None and "pred" in df.columns:
        # 数値 0/1 を文字化
        tmp = df["pred"].astype(str).str.strip()
        df["__pred_cat"] = tmp.map({"0":"not_hateful","1":"hateful"})
        pred_cat = "__pred_cat"
    if pred_cat is None:
        raise ValueError(f"予測カテゴリ列が見つかりません: {csv_path}")

    # 正規化
    pc = df[pred_cat].astype(str).str.strip().str.lower().map(
        {"0":"not_hateful","1":"hateful","not_hateful":"not_hateful","hateful":"hateful"}
    )
    out = df.copy()
    out["pred_cat_norm"] = pc
    return out

def eval_one(pred_df: pd.DataFrame, ref_df: pd.DataFrame, name: str) -> dict:
    merged = pred_df.merge(ref_df, on="id", how="inner")
    merged = merged.dropna(subset=["gold_cat","pred_cat_norm"])
    y_true = merged["gold_cat"].values
    y_pred = merged["pred_cat_norm"].values

    labels = ["not_hateful","hateful"]
    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, labels=labels, average="macro"))
    weighted = float(f1_score(y_true, y_pred, labels=labels, average="weighted"))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True)
    return {
        "name": name,
        "n_ref": int(len(ref_df)),
        "n_pred_rows": int(len(pred_df)),
        "n_eval": int(len(merged)),
        "accuracy": acc,
        "macro_f1": macro,
        "weighted_f1": weighted,
        "report": rep,
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_a", required=True, help="REPS 側の予測CSV")
    ap.add_argument("--pred_b", required=True, help="QA-only 側の予測CSV")
    ap.add_argument("--ref_jsonl", required=True, help="dev.jsonl（正解ラベル入り）")
    ap.add_argument("--out_dir", required=True, help="出力フォルダ")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    ref = load_ref(args.ref_jsonl)
    pa  = load_pred(args.pred_a)
    pb  = load_pred(args.pred_b)

    res_a = eval_one(pa, ref, name="REPS")
    res_b = eval_one(pb, ref, name="QAONLY")

    # ざっくり比較サマリ
    better = "REPS" if res_a["macro_f1"] > res_b["macro_f1"] else ("QAONLY" if res_b["macro_f1"] > res_a["macro_f1"] else "TIE")
    summary = {
        "ref_file": args.ref_jsonl,
        "pred_a": args.pred_a,
        "pred_b": args.pred_b,
        "REPS": {"accuracy": res_a["accuracy"], "macro_f1": res_a["macro_f1"], "weighted_f1": res_a["weighted_f1"], "n_eval": res_a["n_eval"]},
        "QAONLY": {"accuracy": res_b["accuracy"], "macro_f1": res_b["macro_f1"], "weighted_f1": res_b["weighted_f1"], "n_eval": res_b["n_eval"]},
        "better_by_macro_f1": better,
    }

    with open(os.path.join(args.out_dir, "metrics_REPS.json"), "w") as f:
        json.dump(res_a, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "metrics_QAONLY.json"), "w") as f:
        json.dump(res_b, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
