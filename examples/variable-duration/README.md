# 長さの違うtarと状態表示のデモ

[動画](overview_0001.mp4) は4K・30fps・1.5秒（45フレーム）の合成データです。[1.0秒時点の確認画像](preview.jpg) では、短いtarの `ENDED`、再生中の長いtar、画像0枚の `NO IMAGES`、未使用枠の `EMPTY` を同時に確認できます。状態文字は黒背景・白文字で、終了したtarのファイル名も下部に残ります。

入力は `camera/front` 配下の480×328 JPEGを10fpsとして扱います。1fpsに間引き、各サンプルを最大15フレーム保持する既定の2倍速です。最後の保持時間は元の画像枚数に合わせて切り詰めます。

| 合成tar | 元画像数 | 元時間 | 出力フレーム数 | 再生時間・終了後 |
| --- | --- | --- | --- | --- |
| `01_short_11_frames.tar` | 11 | 1.1秒 | 17 | 約0.567秒からENDED |
| `02_long_30_frames.tar` | 30 | 3秒 | 45 | 動画末尾の1.5秒まで再生 |
| `03_no_images.tar` | 0 | 0秒 | 0 | 全期間NO IMAGES |

画像0枚のtarは、状態表示を確認するため意図的に含めたエラー入力です。このためコマンドの終了コードは **2**、manifestのstatusは `completed_with_errors` になります。有効な動画は完成しています。

実行時のコマンド（リポジトリ直下、ソース `e7acc6d`）:

```sh
python -m tarvideo \
  --input /tmp/tarvideo-variable-input --image-dir camera/front \
  --output /tmp/tarvideo-variable-output \
  --encoder h264 --workers 1 --encoder-threads 1 \
  --temp-dir /tmp/tarvideo-variable-cache
```

合成した入力tarは一時領域に作成し、本フォルダには含めていません。実行後の成果物をここへコピーしています。再実行には入力の作成と新しい出力先が必要です。

[manifest.json](manifest.json)（schema version 4）、[tiles.csv](tiles.csv)、[ffprobe.json](ffprobe.json) で、17・45・0フレームと終了時刻、4K30・45フレーム・1.5秒を確認済みです。ffprobeでH264・yuv420p・BT.709 limitedを確認し、1.0秒の画像も目視確認しました。動画サイズは54,440bytesです。小さな合成データの表示確認用で、実データやGPU/HDDの性能測定ではありません。
