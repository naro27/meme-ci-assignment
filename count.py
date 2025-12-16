#!/usr/bin/env python3
import pandas as pd
import glob
import os

# --- 設定 ---
# あなたの環境に合わせて、結果が保存されているディレクトリのパスを指定してください
# ※このままでもおそらく動作します
RESULTS_DIR = '/project/nlp-work11/ryotaro-k/meme/final_judge/out/'

# 集計対象のCSVファイルのパターン
FILE_PATTERN = 'judge_dev_s*.csv'
# --- 設定終わり ---

def main():
    """
    指定されたディレクトリ内の全CSVファイルを読み込み、'winner'列の値を集計するメイン関数。
    """
    # ファイルパスを結合して、完全な検索パターンを作成
    search_path = os.path.join(RESULTS_DIR, FILE_PATTERN)
    
    # パターンに一致するファイルのリストを取得
    csv_files = glob.glob(search_path)
    
    if not csv_files:
        print(f"エラー: '{search_path}' に一致するCSVファイルが見つかりませんでした。")
        print("RESULTS_DIRのパスが正しいか確認してください。")
        return

    print(f"{len(csv_files)}個のCSVファイルを読み込んでいます...")

    # 全てのCSVファイルを読み込んで、一つの大きなデータフレームに結合する
    # この方法が、一つずつループするより高速で効率的です
    try:
        combined_df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
        print("ファイルの読み込みと結合が完了しました。")
    except Exception as e:
        print(f"ファイルの読み込み中にエラーが発生しました: {e}")
        return

    # 'winner'カラムの値ごとの出現回数を集計する
    print("\n--- 全ファイル合計の集計結果 ---")
    winner_counts = combined_df['winner'].value_counts()
    
    # 結果を表示
    print(winner_counts)

    # REPSとQAonlyの勝利数を取得（存在しない場合は0とする）
    reps_wins = winner_counts.get('REPS', 0)
    qaonly_wins = winner_counts.get('QAonly', 0)
    
    total_judged = reps_wins + qaonly_wins

    print("\n--- 最終サマリー ---")
    print(f"REPS の勝利数:     {reps_wins}")
    print(f"QAonly の勝利数:   {qaonly_wins}")

    if total_judged > 0:
        reps_rate = (reps_wins / total_judged) * 100
        qaonly_rate = (qaonly_wins / total_judged) * 100
        print(f"REPS の勝率:     {reps_rate:.2f}%")
        print(f"QAonly の勝率:   {qaonly_rate:.2f}%")

    print("-" * 20)

    # 最終的な勝者を判定
    if reps_wins > qaonly_wins:
        print("🏆 総合的な勝者: REPS")
    elif qaonly_wins > reps_wins:
        print("🏆 総合的な勝者: QAonly")
    else:
        print("結果: 引き分け")
    print("-" * 20)

if __name__ == '__main__':
    main()