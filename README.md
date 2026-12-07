<p align="center">
  <img src="docs/title.png" alt="Mosaic Art Generator" width="100%">
</p>

# SD Hackathon — Mosaic Art Generator

Stable Diffusion で生成した小さな画像（タイル）を敷き詰めて、元画像を **モザイクアート** に変換するアプリケーションです。
テキスト（行きたい目的地など）から LoRA で画像を生成し、その画像をそのままモザイクアート化して表示します。写真をアップロードしてモザイク化することもできます。

## 仕組み

```
[ Web フロントエンド (Next.js) ]
        │ ① テキストを送信
        ▼
[ LoRA 画像生成 API (Colab + Flask + ngrok) ]   ← colab_LORA/
        │ ② 生成画像を返却
        ▼
[ モザイクアート API (FastAPI) ]                 ← mosaicart/
        │ ③ 正方形に切り出し → タイル置換でモザイク化
        ▼
[ 出力ページに表示 ]
```

1. ユーザーがテキストを入力（または画像を直接アップロード）
2. LoRA を適用した Stable Diffusion（AnyLoRA ベース、金閣寺画像で学習）が画像を生成
3. モザイクアート API が画像を正方形にクロップし、元画像の各パッチを最も色が近いタイル画像に置き換え
4. 完成したモザイクアートをフロントエンドに表示

## ディレクトリ構成

| ディレクトリ | 内容 |
| --- | --- |
| [`front/`](front) | Next.js 15 + MUI + Firebase 認証によるフロントエンド |
| [`mosaicart/`](mosaicart) | モザイクアート生成ロジックと FastAPI サーバー（KerasCV の Stable Diffusion でタイルを生成） |
| [`colab_LORA/`](colab_LORA) | Google Colab 上での LoRA 学習・画像生成 Web API のノートブック |
| [`sdfusion/`](sdfusion) | Stable Diffusion 本体のコード（CompVis 版） |
| [`docs/`](docs) | README 用の画像 |

## セットアップ

### 1. モザイクアート API（`mosaicart/`）

GPU 環境（NVIDIA GPU + CUDA）を想定しています。`Dockerfile` は `tensorflow/tensorflow:2.9.0-gpu` をベースにしています。

```bash
cd mosaicart
docker build -t mizuki:latest .
# docker_root.sh 内のマウント先パスは環境に合わせて編集してください
bash docker_root.sh
# コンテナ内で
python app.py   # http://0.0.0.0:8000 で起動
```

- `POST /generate` — フォームで `title`（文字列）と `image`（画像ファイル）を受け取り、モザイクアート画像（PNG）を返します。
- タイル画像は `mosaicart/images/tiles/` に配置します（`images/` は `.gitignore` 対象です）。
  タイルは `mosai_art_execute.py` の `main(remake_tiles=True, ...)` もしくは [`make_mosaic_art.ipynb`](mosaicart/make_mosaic_art.ipynb) で生成できます。
- 詳細なアルゴリズムは [`mosaicart/README.md`](mosaicart/README.md) を参照してください。

### 2. LoRA 画像生成 API（`colab_LORA/`）

Google Colab 上で実行します。詳しい手順・ディレクトリ構成は [`LORA_README.txt`](colab_LORA/LORA_README.txt) を参照してください。

1. [`LORA_finetuning.ipynb`](colab_LORA/LORA_finetuning.ipynb) — [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) で LoRA を学習（学習データは PNG/JPG と同名のキャプション `.txt` のペア）
2. [`Try_lora.ipynb`](colab_LORA/Try_lora.ipynb) — 学習済み LoRA を読み込み、Flask + ngrok で `prompt` を受け取って画像を返す API を公開（ngrok の authtoken とドメインは各自設定）

### 3. フロントエンド（`front/`）

```bash
cd front
npm install

# 上記 2 つの API の URL を環境変数で指定
export AI_API_URL="<LoRA 画像生成 API の URL>"
export MOSAIC_API_URL="<モザイクアート API の URL>/generate"

npm run dev   # http://localhost:3000
```

Firebase 認証を利用しているため、`front/src/lib/firebase/config.js` の設定を自分のプロジェクトに合わせてください。

## ライセンス・クレジット

- `mosaicart/` は既存のオープンソースのモザイクアート生成コードをベースにしており、`mosaicart/LICENSE.md`（Apache License 2.0）に従います。
- `sdfusion/` は [CompVis/stable-diffusion](https://github.com/CompVis/stable-diffusion) に由来し、それぞれのライセンスに従います。
- タイトル画像は `front/public/1.jpg` の写真を加工して作成したものです。
