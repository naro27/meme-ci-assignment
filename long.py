import pandas as pd
import numpy as np

# ==========================================
# 1. データの読み込み
# ==========================================
# ※実際のファイルパスに書き換えてください
# Baseline (Random) の結果ファイル
df_base = pd.read_csv("2_reps_llama_34000_test/llama_eval_34000.csv")
# Proposed (REPS) の結果ファイル
df_reps = pd.read_csv("2_reps_llama_test/llama_eval_reps.csv")

# ==========================================
# 2. 平均単語数の比較 (Length Bias check)
# ==========================================
def count_words(text):
    if not isinstance(text, str): return 0
    return len(str(text).split())

# "generated_text" カラムを使用
avg_len_base = df_base['generated_text'].apply(count_words).mean()
avg_len_reps = df_reps['generated_text'].apply(count_words).mean()

print(f"=== 平均単語数 (Average Word Count) ===")
print(f"Baseline (Random): {avg_len_base:.2f}")
print(f"Proposed (REPS)  : {avg_len_reps:.2f}")
print(f"Diff             : {avg_len_reps - avg_len_base:.2f}")

# ==========================================
# 3. 過剰検知事例の抽出 (Qualitative Analysis)
# ==========================================
# id をキーにして結合
merged = pd.merge(
    df_base[['id', 'ground_truth', 'prediction', 'generated_text']], 
    df_reps[['id', 'prediction', 'generated_text']], 
    on='id', 
    suffixes=('_base', '_reps')
)

# 条件:
# 1. 正解(ground_truth) が 0 (無害)
# 2. Baselineの予測(prediction_base) が 0 (正解)
# 3. REPSの予測(prediction_reps) が 1 (過剰検知/FP)
over_sensitive_cases = merged[
    (merged['ground_truth'] == 0) & 
    (merged['prediction_base'] == 0) & 
    (merged['prediction_reps'] == 1)
]

print(f"\n=== REPS Over-sensitive Cases: {len(over_sensitive_cases)}件 ===")

# 上位3件の内容を表示（論文の「考察」に使うネタ探し）
for idx, row in over_sensitive_cases.head(3).iterrows():
    print("=" * 60)
    print(f"Image ID: {row['id']}")
    print(f"Ground Truth: {row['ground_truth']}")
    print("-" * 30)
    print(f"[Baseline] Pred: {row['prediction_base']}")
    print(f"Rationale:\n{row['generated_text_base'][:200]}...") # 長いので先頭200文字
    print("-" * 30)
    print(f"[REPS]     Pred: {row['prediction_reps']}")
    print(f"Rationale:\n{row['generated_text_reps']}") # REPSの全文を表示
    print("=" * 60)