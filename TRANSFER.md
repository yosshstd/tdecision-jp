# 出力層をCPUで再分析するためのエクスポート

1万件を処理した既存のチェックアウトで実行します。GPUでの再推論は不要です。初回実行時の build/libjp.so、run/report.json、run/features/ と元のGGUFを使います。

```bash
.venv/bin/python transfer.py --model /path/to/original.gguf --run run
```

元のGGUFを自動取得していた場合は、次のようにキャッシュ内のパスを指定できます。

```bash
model=$(find ~/.cache/huggingface/hub/models--t-tech--T-Decision-1-4B-GGUF/snapshots -iname '*Q4_K_M.gguf' -print -quit)
.venv/bin/python transfer.py --model "$model" --run run
```

- run/readout.npz はCPUでの再編集用です。1万件の最終内部表現とロジット、元の出力3行、照合情報を格納します。入力文やモデル全体は含みません。内部表現にも入力由来の情報が残るため、非公開で扱ってください。元の教師ファイルを dataset.load_teacher で読み出したID順に対応します。
- 編集済みGGUFがrun内にあると、編集後の3行も格納し、run/score-only.npz を別途出力します。別の場所に移した場合は --edited で指定します。ファイルは自動送信されません。
- Scoreだけを変える場合の試作です。S1MBの結果を見た後の案なので、独立した未見データでの再検証が必要です。

## Python推論での適用例

元のGGUFだけをロードします。次の例では既存の3ラベル用Engineを使います。

```python
from dataset import Encoder
from native import Engine
from transfer import ScoreOnly

def predict_logits(model, patch, inputs):
    enc = Encoder()
    router = ScoreOnly(patch, model)
    with Engine(model, 99, 1024, enc.codes) as forward:
        for x in inputs:
            n = len(x['options'])
            if not 2 <= n <= 3:
                raise ValueError('This example uses the two/three-option extractor')
            h, z = forward(enc.encode(x))
            yield router.apply(x['type'], h, z[:n])
```

外部ランタイムで4択以上も処理する場合は、既存の全候補ロジット取得部分を維持し、その直後に router.apply(kind, h, logits) を呼びます。hは最終RMSNorm直後の2560次元ベクトル、logitsはNew256順の正規化前の1次元配列です。ChoiceとNoulは元配列をそのまま返します。Scoreの先頭最大3候補にだけ差分を加えます。既存のllama-serverにファイルを置くだけでは有効になりません。

GPUの量子化行列積とCPUの差分内積では丸め方が異なるため、Scoreの出力が編集済みGGUFと完全に一致する保証はありません。厳密な比較ではタスク種別で入力を分け、Scoreは編集済みGGUF、残りは元のGGUFで各問1回ずつ実行してください。
