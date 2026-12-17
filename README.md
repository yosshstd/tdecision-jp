# T-Decision JP

T-Decision-1-4B Q4_K_M の日本語の選択判断を、Gemini Decision 2 の確率分布だけで補正する実験です。中間層と入力埋め込みを固定し、最終出力の New256 先頭3行だけを解析的に編集します。勾配計算、LoRA、別のモデルとのマージは行いません。編集後の推論も1問1 Forwardです。

**性能は未確定です。** モデルの精度を評価するには実際の GGUF で実行し、最後の `test original` と `test edited` を比較してください。教師に近づくことと、日本語全般の性能が上がることは別々に評価します。

## RTX 3060 Ti 8 GB で実行する

WSL2 Ubuntu / Linux、Python 3.11 または 3.12、Git、CMake 3.22 以上、C++17 コンパイラ、CUDA Toolkit を想定しています。WSL 内の Linux ファイルシステムで作業してください。GPU ドライバは Windows 側に用意します。ビルドには WSL 内で `nvcc` が必要です。初回は llama.cpp の取得・ビルドと Python パッケージの導入を行います。

```bash
nvidia-smi
nvcc --version
python3 --version
# Ubuntu 24.04 でビルド用のコマンドがない場合
sudo apt-get update
sudo apt-get install -y git cmake build-essential python3-venv
```

[CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) の手順で Toolkit を用意できます。`nvidia-smi` の CUDA 表示だけでは Toolkit の有無は分かりません。

### 入力

- `--teacher` は手元の Gemini Decision 2 の日本語10,000件です。元の `teacher.jsonl` または同内容の `saihai-v1-10k.teacher.jsonl.gz` を使えます。入力・グループ・教師分布のハッシュを照合し、別の教師、混合済み分布、T-Decision の出力を誤って使うと停止します。
- `--model` は元の T-Decision-1-4B Q4_K_M。フル語彙の独立した `output.weight`（248,320行 × 2,560列）が必要です。語彙削減版や入出力の重みを共有した版には対応していません。省略時は [公式GGUF](https://huggingface.co/t-tech/T-Decision-1-4B-GGUF) の Q4_K_M を取得します。
- `--reference` は任意です。元の Q4_K_M の予測 JSONL を渡すと、ID と入力・再推論結果を照合できます。これを教師として使うことはありません。
- 初回は [公式モデル](https://huggingface.co/t-tech/T-Decision-1-4B) の固定リビジョンからトークナイザー関係のファイルを取得します。BF16 モデル全体を取得する必要はありません。`--assets` で同じリビジョンのローカルディレクトリを指定できます。
- 教師、予測キャッシュ、編集後のモデルは公開リポジトリに含めません。このプログラムは入力データを外部 API に送信しません。

### 起動

```bash
git clone https://github.com/yosshstd/tdecision-jp.git
cd tdecision-jp
bash setup.sh

# 下の2行を手元のパスに合わせます
teacher=/path/to/gemini2/teacher.jsonl
model=/path/to/tdecision-Q4_K_M.gguf

# データだけを照合
.venv/bin/python jp.py --teacher "$teacher" --audit

# 数十件で読み出し位置・トークン・モデルの動作を検査
bash run.sh --teacher "$teacher" --model "$model" --smoke

# 本実験。初回の検査はここでも自動実行します
bash run.sh --teacher "$teacher" --model "$model" --out run
```

`bash run.sh` は未ビルド時に setup.sh を呼びます。モデルを自動取得する場合は `--model "$model"` を外してください。オリジナルと出力コピーの両方、ビルド用の余裕を含めて空き容量を確保してください。

| 目的 | 指定方法 |
|---|---|
| 少量の教師で試す | `--fit-size 512 --out run512`。編集用だけを512件に減らし、検証と最終評価は固定 |
| GPUメモリ不足 | `--layers 24 --out run24`。さらに不足なら16へ。画像用プロジェクターは不要 |
| ビルド中のメモリ不足 | `JOBS=1 bash setup.sh` |
| 別のPythonを使う | 初回に `PYTHON=python3.12 bash setup.sh` |
| CPUのみ | `CUDA=OFF bash setup.sh` 後に `--layers 0`。全件処理は低速 |
| 中断から再開 | 同じコマンドを再実行。元モデルの内部表現を128件単位で再利用 |
| 旧推論と比較 | `--reference /path/to/tdecision/teacher.jsonl` を追加。編集用のTop-1一致率が99%未満なら停止 |

GPUは同時に1モデルだけをロードし、1問ずつ処理します。`--ctx 1024` が既定です。双方向のFull Attentionを維持するため、1問全体を同じubatchに入れ、問題間でメモリをクリアします。長すぎる入力を黙って除外せず停止します。VRAMを節約したい場合は先に `--layers` を下げてください。解く連立方程式はCPU上で最大2,560次元です。

## 実験設計

1. 同じ `group_id` が重ならないように編集8,002件、検証998件、最終評価1,000件へ決定的に分割します。小規模実験でも教師ファイル全体の照合が必要です。S1MBは使いません。
2. 固定した [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/e2dd959dea2a65f86019e6e99ad0c593d58eded1) の Qwen3.5 の最終 RMSNorm 後のベクトルと選択肢の生のロジットを取得します。出力行の内積から復元した中心化ロジットと照合します。GPU量子化による差は許容し、RMSE が0.35以上なら停止します。
3. Noulは2択、ChoiceとScoreは3択です。最初の2候補の差と、3番目対最初の2候補の平均を表す直交した2方向を使います。Noulに存在しない3番目のロジットは損失に入りません。
4. 教師との対数確率差に上限を設けた補正、教師の最上位候補とのマージンが不足する例の補正、Noulに絞った補正を比較します。最後の方式では他タスクを変化量ゼロの参照例にします。教師と予測が異なる行の重みは4、他は1です。各方向について重み付きリッジ回帰を解きます。

   `(Hᵀ S H + λI) d = Hᵀ S r`

   H は内部表現、S はサンプル重み、r は補正目標です。λ はグラム行列の対角平均に 0.3 / 3 / 30 をかけます。適用強度 0.5 / 1 / 1.5 と合わせて27候補です。これは少量データでも使える解析的なフィッティングです。FWSPの着想を応用した独自手法で、論文の完全再現ではありません。
5. 元と同じテンソル型に再量子化します。Q4_K / Q5_K / Q6_K では編集用最大1,024件を使って256要素ごとに元のブロックと3通りの量子化を比較し、浮動小数の補正目標からのロジット誤差を抑えます。
6. 検証で教師とのTop-1一致件数が全体で増え、各タスクで減らず、平均 KL(Gemini 2 || student) が悪化しない候補を選びます。最優先は一致件数、同点ならKL、次に編集量です。候補をGGUFに書き込み、再ロードした実推論でも条件を満たすか確認します。元の正解ラベルは成績報告専用です。
7. 選択確定後、最終評価分の正解率・改善件数・新たな誤答数を記録します。Scoreも正解分布と予測のargmax一致、同点は先頭を採用します。既知の問題形式のグループ分割なので、未知の日本語タスクや英語の維持は別途確認が必要です。

## 出力と判断

- `run/report.json` に元モデルのSHA-256、候補別の検証値、再ロード後の結果、最終評価を保存します。`accuracy` は0〜1、`agree` は教師と一致した件数です。
- `status=edited` なら `run/T-Decision-JP-Q4_K_M.gguf` が生成されます。元と同じ推論環境で使えます。テンプレートや推論回数は変わりません。採用前に `baseline_test` と `edited_test` を比較してください。検証合格でも最終評価は下がり得ます。
- `status=keep_original` なら編集済みモデルは出しません。元ファイルは読み取り専用で開きます。完了済みの出力先を上書きしません。
- `run/features/` は入力由来の内部表現を含むローカルキャッシュです。共有しないでください。実行中に同じ出力先を別プロセスで使わないでください。
- 先頭3行は他の言語や選択肢数でも共有されます。局所的な編集でもそれらの性能は変化し得ます。最終評価を見ながら同じテストセットで再調整すると、独立した評価ではなくなります。

## テストと参考資料

`bash setup.sh` の最後に `.venv/bin/python -m unittest -v` が走ります。データ分割、ラベル順、マスク、解析解、検証条件、再開、スパースなテスト用GGUFでのQ6_Kの再量子化とファイル保全を検査します。実モデルとGPUは `--smoke` で別途確認してください。

- [Forward Weight-Space Programming](https://arxiv.org/abs/2611.34612)
- [Edits Without Abilities](https://arxiv.org/abs/2611.39858)
- [T-Decision-1-4B](https://huggingface.co/t-tech/T-Decision-1-4B)
