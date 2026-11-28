# tar画像を一覧確認する4K早送り動画

アノテーション投入前の画像列を、横8×縦6の48枠で確認するPythonスクリプトです。左上の1枠をカウンタに使い、残り47枠に画像を並べます。非圧縮の `.tar` だけを深度4まで探索し、11種類以上のカメラが同梱されていても、指定した1つのカメラ画像フォルダだけを対象にします。

**既定動作の例: 10fpsの300画像 → 10枚おきに30画像 → 各画像を15フレーム保持し、30fpsで15秒間再生。** 元の30秒が15秒、つまり2倍速です。tarごとの長さは固定せず、対象画像数から計算します。47tarを固定配置で同時表示し、そのページの最長tarが終わってから次の47tarへ切り替えます。出力は4K MP4、無音、最大20分ごとです。HDDからの読み出しは1本にまとめ、JPEGの並列縮小とページ単位のGPUエンコードを重ねます。詳細は [仕様書](docs/SPEC.md)、[性能設計](docs/PERFORMANCE.md)、[レビュー記録](docs/REVIEW.md) を参照してください。

## セットアップ

Linux / Python 3.10以上。FFmpegと日本語対応フォントを別途用意してください。GPU利用にはNVENC対応FFmpegとNVIDIAドライバーが必要です。検証環境はFFmpeg 7.1.5 / SVT-AV1 2.3.0 / Python 3.12です。CPUでAV1を使う場合はcapped CRF対応のFFmpeg/SVT-AV1が必要です。起動時の実エンコード試験で利用できる構成を確認します。

```sh
# Debian / Ubuntu の例。配布版のFFmpeg/SVTが古い場合は更新が必要です。
sudo apt-get install ffmpeg fonts-noto-cjk python3-venv

git clone https://github.com/sptree-m/tilevideofortar.git
cd tilevideofortar
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m tarvideo --help
```

必要なら `python -m pip install .` で `tar-video-review` コマンドとしても利用できます。以降の例はプロジェクトフォルダで実行します。

## まず47tarで試す

例えば、tarの中身が次の構成なら `--image-dir camera/front` を指定します。tarの外側のフォルダ名ではありません。すべてのtarに同じ固定フォルダ名を適用します。実データの場所に合わせて引数を変更してください。

```text
/data/input/run1/sample.tar
  ├─ camera/front/frame000001.jpg
  ├─ camera/front/frame000002.jpg
  ├─ camera/rear/...
  ├─ camera/left/...
  └─ その他のカメラ（対象外）/...
```

```sh
# tarを探し、CPU・メモリ・GPU・一時領域から実行戦略案を表示。
# 実エンコード試験や動画・出力フォルダの作成は行いません。
python -m tarvideo \
  --input /data/input --image-dir camera/front \
  --output ./check-unused --dry-run

# 先頭47tar（1ページ）を変換。初回は画質・文字・速度を確認してください。
python -m tarvideo \
  --input /data/input --image-dir camera/front \
  --output ./trial --limit 47

# 本変換。出力先は新規または空のフォルダを指定します。
python -m tarvideo \
  --input /data/input --image-dir camera/front \
  --output ./overview
```

`--image-dir` は必須です。対象カメラのフォルダをtar内の正確な相対パスで1つ指定し、その配下だけを再帰的に読みます。`camera/front` に対して `camera/front_left` や `other/camera/front` は一致しません。対象フォルダがないtarはエラーとして記録し、他カメラで代用しません。複数カメラが混ざらないよう、空文字や `--image-dir .` によるtar全体の指定は受け付けません。

固定フォルダ名をシェル変数にしておく場合:

```sh
CAMERA_DIR='camera/front'
python -m tarvideo \
  --input /data/input --image-dir "$CAMERA_DIR" --output ./overview-front
```

## 見方と出力

- `overview_0001.mp4` など: 通常の動画プレイヤーで再生。一時停止でタイルを確認できます。
- `tiles.csv`: 動画ファイル、表示区間、実際の画像再生区間、終了表示の開始秒、ページ、タイル番号、元tarの相対パスを確認できます。日本語表計算ソフト向けUTF-8 BOM付きです。
- `manifest.json`: schema 4。画像数、採用枚数、有効枚数、元時間、実出力フレーム数・秒数、エラー、表示区間と画像再生区間を記録します。フレーム・時刻の終了位置はその位置を含みません。
- `strategy.json`: 起動時に確認したCPU・メモリ・GPU・一時領域と、実試験後に選んだデコード並列数、GPU担当、キャッシュ予算等の実行戦略です。
- `run.log`、`probe_*.log`、FFmpegのチャンク・結合ログ、`ffmpeg_version.log`: 進捗と診断情報です。

画像領域は1セル480×328px、下に黒背景・白文字の32pxラベル帯があります。tarファイル名と通しタイル番号を焼き込みます。長い名前は最大2行、それでも入らない部分は中央省略し、全文はCSVで確認します。同名tarは番号と相対パスで区別できます。

左上の1セルは黒背景・白文字のカウンタです。表示中tarの番号範囲／総数、ページ番号／総ページ数、動画ファイルの番号、動画内の経過時間を表示します。時間はフレームごとに更新し、分割した動画では0から始まります。画像は上段2列目から順に47枠へ配置し、すべてのtarを表示対象にします。CSVの行・列もこの配置に一致します。

文字は既定14pxで4K等倍表示向けです。1080p画面で縮小すると読みにくいため、一時停止・拡大や `--font-size 18` を使ってください。日本語フォントが見つからない場合は警告します。明示指定の例:

```sh
python -m tarvideo \
  --input /data/input --image-dir camera/front --output ./larger-labels \
  --font /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc --font-size 18
```

縦横比を維持し、画像は切り抜きません。小さい原画像は拡大せず中央に配置します。各マスの状態は黒背景・白文字で区別します。

| 状態 | 表示 |
| --- | --- |
| 画像の再生終了 | `ENDED`。画像領域を切り替え、下のtarファイル名は残す |
| 入力tarが割り当てられていない枠 | `EMPTY` |
| 対象画像が0枚のtar | 全期間 `NO IMAGES`、下のラベルに `ERROR` |
| 採用画像の破損 | そのサンプル位置に `IMAGE ERROR`、下のラベルに `ERROR` |

短いtarが終わっても、同じマスへ次のtarを補充しません。ページ末尾で長いtarだけが再生中になる場合は、他のマスが `ENDED` または `EMPTY` になります。すべてのtarで対象画像が0枚のページだけは、1サンプル分（既定15フレーム、0.5秒）を表示します。画像0枚のマスは途中で `ENDED` へ変わりません。

manifestの各tarには `source_duration_seconds`、`playback_frames`、`playback_duration_seconds` を記録します。区間ごとの `start_seconds` / `end_seconds` はファイル名を含むマス全体の表示区間、`playback_start_seconds` / `playback_end_seconds` は画像の実再生区間、`ended_start_seconds` は `ENDED` の開始です。分割先ですでに終了表示だけなら、実再生区間はnull、終了表示の開始はその区間の先頭になります。旧 `hold_start_seconds` は廃止しました。

2倍速の47同時表示は概要確認向けです。1fpsへの間引きを維持しているため、通常は画像が0.5秒ごとに切り替わり、最後の画像だけ実収録時間に合わせて保持を短くする場合があります。細部のアノテーション品質や欠番の厳密検査には元画像も確認してください。

## 画質・サイズ・速度の調整

既定は **AV1 NVENC → HEVC NVENC → CPUのSVT-AV1** の順に実際の4Kエンコードを試し、使える構成を選びます。AV1エンコードには対応GPU（例: Ada世代以降）が必要です。RTX A6000（Ampere）はAV1エンコードに対応しないため、HEVCの実試験に通ればHEVC NVENCを使います。

GPUごとに試験し、選ばれた同じコーデックで通ったGPUを1枚につき1ページのエンコード担当にします。候補ごとに全GPUを試し、1枚以上で成功した最初のコーデックを使います。A6000×2なら最大2ページを並行変換できます。ページチャンクを最後に入力順へ並べ、`-c copy` で結合するため、完成MP4が1本でも複数GPUを使えます。チャンクの独立キーフレームによりサイズが少し増える場合があります。

| 選択 | 既定の品質・速度 | 用途 |
| --- | --- | --- |
| `auto` | AV1 NVENC→HEVC NVENC→SVT-AV1 | 通常・A6000×2も自動判断 |
| `av1-nvenc` | CQ34、p4、平均目標4M | 対応GPUで高速変換 |
| `hevc-nvenc` | CQ30、p4、平均目標4M | A6000等でGPU変換 |
| `svt-av1` | CRF34、preset10 | CPUで圧縮効率と速度を両立 |
| `h264` | CRF26、veryfast | AV1非対応端末向け |

GPUで使えるAV1またはHEVCを優先し、圧縮効率と変換速度を両立させます。4Kの滑らかな再生は閲覧端末のAV1/HEVCデコード能力にも依存します。HEVCのブラウザー対応はOSや端末によって異なります。H264は一般に互換性が高い一方、同画質のサイズは大きくなりやすくなります。

既定のレート上限は6Mbps、バッファ12Mです。20分で概算900MB＋コンテナ分、平均4Mbpsなら約600MBです。実際の平均レートは映像で変わります。CRF/CQは数値を大きくすると低画質・小容量になる方向ですが、エンコーダー間で同じ尺度ではありません。

```sh
# 通信量をさらに抑える試行（画質を確認してください）
python -m tarvideo \
  --input /data/input --image-dir camera/front --output ./small \
  --quality 38 --maxrate 3M --bufsize 6M --bitrate 2M

# CPU変換を優先し、より速いプリセットを使用
python -m tarvideo \
  --input /data/input --image-dir camera/front --output ./cpu-fast \
  --encoder svt-av1 --preset 12 --encoder-threads auto \
  --temp-dir /mnt/local-ssd/tmp

# A6000等のHEVC対応GPUを使う（各GPUの実試験を行います）
python -m tarvideo \
  --input /data/input --image-dir camera/front --output ./gpu-hevc \
  --encoder hevc-nvenc --encoder-threads auto

# AV1非対応の閲覧端末向け
python -m tarvideo \
  --input /data/input --image-dir camera/front --output ./compatible \
  --encoder h264
```

`--preset` の書式はエンコーダーごとに異なるため、指定時は `--encoder` も明示します。レート制御は映像区間に対する制約で、毎瞬間の通信量やファイルサイズを厳密に保証するものではありません。47枚が一斉に変化する映像では、帯域を絞りすぎると細部や文字が崩れることがあります。

MP4にはfaststartと約2秒のGOPを設定し、読み込み完了前に再生・シークしやすくします。ネットワーク配信するサーバーもHTTP Rangeに対応している必要があります。

## 速度・メモリ・一時ディスク

起動時にCPU affinity/cgroup quota、利用可能メモリ、GPU、一時領域を調べ、実エンコード試験の結果から並列数と予算を決めます。GPU利用時はJPEGデコードへCPUを広く使い、CPUエンコード時はデコードとエンコーダーにコアを配分します。結果は `strategy.json` とログに残ります。

HDD読み出し、JPEGの並列デコード・縮小、ページ合成・エンコードを重ねます。HDDから読むtarは1本ずつで、`--workers` はJPEGデコードの並列数です。tarを同時に開く数ではありません。8MP JPEGではPillow/libjpegの縮小デコードを使い、GILを解放するC処理をスレッドで並列実行します。CPU使用率100%は保証せず、I/Oやメモリ帯域が律速になる場合があります。

選んだ画像の縮小RGBを一時領域へ置き、エンコード中のページと次ページの準備を重ねます。GPUごとに1ページの動画チャンクを作り、最後にコピー結合するので最終再エンコードは行いません。ラベルはページごとに一度だけ描画し、画像を保持するフレームではカウンタだけ更新します。パイプ送信にはmemoryviewを使います。

- 対応は非圧縮 `.tar` のみです。`.tar.gz`、`.tgz`、`.tar.bz2`、`.tar.xz` 等は探索しません。圧縮の自動判別や展開処理も行いません。圧縮データを `.tar` に改名しても入力エラーになります。
- tarヘッダーは物理位置が増える順に探索し、対象フォルダだけを自然順で間引きます。その後、採用画像を物理位置順に読み、縮小結果を時系列順の位置へ保存します。他カメラのペイロードはシークで飛ばします。ヘッダー探索後に先頭側へ一度戻るため、全tarを全量連続読み出しする方式ではありません。画像ごとの後方シークを避けます。
- 各tarが30秒・30サンプルなら、47tarの縮小キャッシュは約666MB/ページです。実際は各tarの採用枚数の合計に比例し、短いtarを最長tarに合わせて画像で埋めません。未完了ページはエンコード担当数+1ページ以内とし、合計キャッシュ予算をページごとに配分します。長いtarなどで実必要量がページ予算を越えた場合は、`--cache-gib` 等の変更を案内して停止します。
- JPEG待機バッファ、デコード作業領域、合成フレーム、エンコーダーにもメモリを割り当てます。メモリマップのOSページキャッシュもRAMを使用します。動画チャンクの一時保存・最終出力の容量は別途必要です。
- RGB24の4K30fpsを送るだけで約746MB/秒です。GPUを使ってもtar読み取り・画像デコード・合成・転送が律速になることがあります。実時間以上の変換速度は保証しません。
- `--temp-dir` の指定を優先します。未指定では、RAM予算内かつ空きの十分な `/dev/shm` を優先し、使えなければ通常の一時領域へ戻ります。`/dev/shm` の空きを利用可能RAMに加算しません。通常の一時領域もHDDなら競合するため、可能ならローカルSSDを指定してください。ここはRGBキャッシュ用です。動画チャンクは出力先の `.chunks` に置き、最終MP4との一時的な共存容量が必要です。結合後にチャンクを削除します。

| 資源の引数 | 既定 | 意味 |
| --- | --- | --- |
| `--workers` | 自動 | JPEGデコード並列数。使用可能CPUとメモリから決定 |
| `--encoder-threads` | `auto` | CPUエンコード等のスレッド予算。整数で指定可能 |
| `--memory-gib` | 自動 | 全体のメモリ予算。利用可能RAM/cgroup上限内で設定 |
| `--buffer-mib` | 自動 | 読込済みで未完了のJPEGバイト数の上限 |
| `--cache-gib` | 自動 | 共存するページの縮小RGBキャッシュ合計予算 |
| `--temp-dir` | 自動 | 縮小キャッシュ用の一時領域 |

これらは実行前の概算予算です。デコーダーやFFmpegの実RSSをOS側で強制制限する機能ではありません。利用可能RAMを超える `--memory-gib` や、同時に成立しない明示バッファ・キャッシュ予算は設定エラーになります。

自動計画を確認してから、必要に応じて明示指定できます。例えば使用可能メモリが十分にある機械で32GiBを予算にする場合:

```sh
python -m tarvideo \
  --input /data/input --image-dir camera/front --output ./budgeted \
  --memory-gib 32 --buffer-mib 512 --cache-gib 8 \
  --workers 16 --encoder-threads auto --temp-dir /mnt/local-ssd/tmp
```

画像1枚256MiB、原画像100メガピクセルの上限を設定します。必要なら `--max-member-mib` と `--max-pixels` を変更できますが、Pillow自身の巨大画像制限も別途適用されます。

## 時間・探索の設定

| 引数 | 既定 | 意味 |
| --- | --- | --- |
| `--depth` | 4 | ROOT直下=0、4段下のディレクトリまで |
| `--source-fps` | 10 | 撮影fps |
| `--sample-fps` | 1 | 元動画時間1秒あたりの採用枚数 |
| `--output-fps` | 30 | 出力fps |
| `--repeat` | 15 | 1サンプルの最大保持フレーム数。最終サンプルは実時間に合わせて短縮（既定条件で2倍速） |
| `--max-minutes` | 20 | 最大動画時間、ページ途中でも分割 |
| `--limit` | 制限なし | 先頭から処理するtar数 |

**2倍速は引数の追加なしで利用できます。** 明示する場合は `--repeat 15` を指定します。10fps入力の対象画像がN枚なら元時間はN÷10秒で、出力は `ceil(N × sample_fps × repeat ÷ source_fps)` フレームです。既定では `ceil(1.5 × N)` フレームとなり、30秒・300枚のtarは450フレーム（15秒）、1.1秒・11枚のtarは17フレーム（約0.567秒）になります。後者はフレーム0〜16に画像を表示し、同じページが続くならフレーム17から `ENDED` に切り替わります。各tarの2倍速を1出力フレーム未満の丸め誤差で表します。

速度倍率は `output_fps / sample_fps / repeat` です。`--sample-fps` や `--output-fps` を変更した場合は、この式に合わせてrepeatも調整してください。ページ全体の時間は、そのページにあるtarの実出力フレーム数の最大値です。

約30秒のtarだけなら、20分の動画1本に80ページ×47tar=約3,760tarを収めます。

画像はファイル名の自然順（frame2→frame10）に並べます。tarの格納順を時系列順とは仮定しません。撮影間隔が一定で欠落がない前提です。ファイル名の日時や欠番を解析した時間復元は行いません。tarのシンボリックリンク、ハードリンク、ディレクトリのリンクは追跡しません。

## エラー・中断

終了コード: 正常0、設定や実行失敗1、入力データに不備あり2、Ctrl+C中断130。不備があるtarも配置を残し、残りは処理します。有効な画像が1枚もない場合は動画を削除し、診断情報を残します。

完成チャンクを順に結合し、最終パートは `.partial.mp4` から完成名の `.mp4` へ変更します。失敗・中断時はcancelを読込・デコード・エンコード担当へ伝え、未実行ジョブを止め、FFmpegを終了します。完成チャンクがそろって完成可能なパートを保存し、未完成パートはCSVの確認対象から外してmanifestに状態を残します。既存ファイルのある出力先には上書きしません。再実行時は別の空フォルダを指定してください。途中再開には対応していません。

## テストとサンプル

可変長の表示は [短いデモ](examples/variable-duration/overview_0001.mp4) と [終了・空きの表示例](examples/variable-duration/preview.jpg) で確認できます。11画像のtarは約0.567秒でENDEDに切り替わり、30画像のtarは1.5秒まで続きます。画像0枚のNO IMAGESと、未使用マスのEMPTYも同時に表示します。画像0枚のtarは表示確認のため意図的に含めています。現行版の全85テストが成功しています。

```sh
python -m unittest discover -s tests -v

# 49個の30秒相当tarを合成。実データなしで試せます。
python tests/make_fixture.py /tmp/tar-demo --archives 49 --frames 300
python -m tarvideo \
  --input /tmp/tar-demo --image-dir camera/front --output /tmp/tar-demo-result
```

テストは深度境界、自然順、非圧縮tarのみの探索、12カメラから1フォルダだけの選択、物理位置順の読み出しと時系列への復元、JPEG並列デコード、資源計画、有限キュー、4K30、可変長tarの端数時間と終了・空き表示、チャンク結合と分割内容、カウンタ、faststart、画像破損、出力I/O失敗、上書き拒否、全無効、異常時の診断を確認します。GPU計画は模擬条件も使用します。FFmpeg/ffprobeがない環境では実動画テストをスキップします。実HDD・8MPデータの速度、画質、必要帯域と2GPU実機動作は対象Deep Learning Boxで確認してください。

[デモ動画](examples/demo-output/overview_0001.mp4) / [カウンタと画像47枠の確認画像](examples/preview.jpg) / [検証・実測記録](docs/VALIDATION.md) を同梱しています。デモは可変長・終了表示対応前の性能改修版で、49個の30秒相当tar（4000×2000の合成JPEG計14,700画像）から作成した2ページ・30秒の動画です。旧版では未使用枠は黒く、現行の `EMPTY` 表示等とは異なります。各tarで同じJPEGを再利用した静止合成データのため、実映像より圧縮しやすく、実HDD・A6000の速度比較には使えません。当時の79テストと実測値は履歴として [検証記録](docs/VALIDATION.md) に残しています。
