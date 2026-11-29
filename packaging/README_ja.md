# tilevideofortar 1.1.1 配布版の使い方

Ubuntu 22.04 / 24.04、Intel・AMDの64bit x86_64向けの配布物です。Python 3.12、NumPy、Pillow、日本語フォントに加え、FFmpegとffprobeも同梱しています。Python・pip・仮想環境・システムFFmpegのセットアップは不要です。

OS標準ランタイムのglibc 2.35以上、`libstdc++6`、`libgcc-s1` を利用します。通常のUbuntuワークステーションには存在しますが、最小構成のOSで不足している場合は標準ランタイムの準備が必要です。GPUを使う場合は、これらに加えて対象機のNVIDIAドライバーが必要です。

## 1. 確認して展開する

アーカイブと同名のSHA256ファイルを同じ場所へ置き、自分が書き込める場所で実行します。

```sh
sha256sum -c tilevideofortar-1.1.1-linux-x86_64.tar.gz.sha256
tar xzf tilevideofortar-1.1.1-linux-x86_64.tar.gz
cd tilevideofortar-1.1.1-linux-x86_64
./tilevideofortar --version
```

バージョン表示は `tilevideofortar 1.1.1` です。`tilevideofortar` 本体だけを移動せず、`_internal` と `bin`、`vendor` を含む展開フォルダ全体を保持してください。別の作業フォルダから使うときは、実際の展開先のフルパスを指定します。

```sh
/path/to/tilevideofortar-1.1.1-linux-x86_64/tilevideofortar --version
```

通常ユーザーで実行してください。アプリをsudoで起動したり、配置先をchmod 777にする必要はありません。配置フォルダは読み取り専用でも使えますが、出力先と一時領域には書込み権限が必要です。

## 2. 同梱ツールと環境を確認する

配布フォルダで同梱ツールと環境を確認します。

```sh
./bin/ffmpeg -version
./bin/ffprobe -version
./tilevideofortar --check-env --json
```

FFmpeg 7.1.5を異なるNVENC API世代でビルドした2組のFFmpeg／ffprobeを同梱しています。通常は既定のautoのまま実行すると、短い実試験で使える組を調べ、同じコーデック・品質条件で選びます。PATHの設定やシステムFFmpegのインストールは不要です。別の作業フォルダから起動しても同梱版を探します。

| 同梱の組 | 実行ファイル | 用途 |
| --- | --- | --- |
| modern（API 12.1） | `bin/ffmpeg` と `bin/ffprobe` | AV1／HEVC NVENC、CPUのSVT-AV1・H264 |
| nvenc11（API 11.0） | `bin/nvenc11/ffmpeg` と `bin/nvenc11/ffprobe` | 旧ドライバー向けHEVC NVENC。CPU検査用のH264も含む |

選択後は変換からコピー結合まで同じ工具とコーデックへ固定し、異なるAPI世代のチャンクを混ぜません。GPUを使えない場合のCPU SVT-AV1はmodernを使います。各組のバージョン・SHA256・対応ソース等は `RELEASE.json.ffmpeg_profiles` に記録しています。

同梱FFmpegはローカルファイル・pipe、MP4・concat・rawvideo、AV1・HEVC・H264等の変換に必要な機能へ絞っています。ネットワーク機能など一般用途FFmpegの全機能を収録する版ではありません。通常の画像一覧動画の作成手順は変わりません。

同梱ツールが欠けている場合はエラーとして検出し、黙ってシステム版へ切り替えません。`bin` を含む配布フォルダ全体を展開した状態で使ってください。

CPUの基本動作とCPUのAV1対応は、次のように分けて確認できます。

```sh
# CPUの基本確認（H264）。SVT-AV1対応を確認する検査ではありません。
./tilevideofortar --check-env --encoder h264 --json

# CPUのSVT-AV1を独立して確認
./tilevideofortar --check-env --encoder svt-av1 --json
```

nvenc11の工具そのものをCPUで確認する場合は、次を使えます。このH264検査は旧ドライバー上のNVENC動作を確認するものではありません。

```sh
./tilevideofortar --check-env --encoder h264 --ffmpeg "$PWD/bin/nvenc11/ffmpeg" --json
```

`--check-env` は入力tarや出力先を指定せず実行できます。JPEG縮小、日本語描画、FFmpeg/ffprobe、短い4Kエンコードと動画断片のコピー結合を検査します。試験用ファイルは一時領域に作り、検査後に削除します。入力tarは使用・変更しません。JSONの `success`、`checks.video`、各項目の `status` と `reason` を確認してください。検査失敗時は終了コード1になります。

GPUを使うには、対応GPUと対象機のNVIDIAドライバーが必要です。modernのAPI上のLinux最小条件は530.41.03、nvenc11は455.28です。ただしRTX A6000自体のLinuxサポート追加は460.27.04で、API最小値だけではGPUの対応条件を満たしません。ドライバーやNVIDIAのランタイムライブラリは同梱せず、利用者の環境を書き換えません。旧ドライバー・GPU実機では未検証のため、`--check-env` の実エンコードを最終確認に使ってください。

RTX A6000はAV1エンコード非対応ですが、HEVC NVENCを使えれば正常です。自動選択はAV1 NVENC → HEVC NVENC → modernのCPU SVT-AV1の順を保ち、NVENCの互換性をAPI世代ごとに試します。GPU検査の成功とCPUのAV1 fallbackの成功は別なので、`checks.cpu_av1_fallback` も確認してください。

別のFFmpegを明示する場合は、`--ffmpeg` の指定を同梱版より優先します。

```sh
./tilevideofortar --check-env --ffmpeg /path/to/ffmpeg --json
```

そのFFmpegと組み合わせるffprobeも準備してください。独自ビルドには、選ぶコーデック、MP4・concat・色変換・setts等の機能が必要です。CPUのSVT-AV1ではcapped CRF対応も実試験で確認します。利用できる検査用引数は `./tilevideofortar --check-env --help` で確認できます。

## 3. まず探索だけ、次に47tarで試す

以下の `/data/input`、`camera/front`、出力先は実データに合わせて変更します。`--image-dir` はtarの外側のフォルダ名ではなく、**tar内の指定カメラフォルダ**です。既定の `--image-dir-mode exact` では、tarルートからの完全な相対パスを指定します。

```sh
# tarを探して戦略案を表示。動画や出力フォルダは作りません。
./tilevideofortar \
  --input /data/input --image-dir camera/front \
  --output /data/output/front-plan --dry-run

# 先頭47tarを変換して、画像・ファイル名・速度を確認
./tilevideofortar \
  --input /data/input --image-dir camera/front \
  --output /data/output/front-trial --limit 47

# 本変換
./tilevideofortar \
  --input /data/input --image-dir camera/front \
  --output /data/output/front-all
```

入力は非圧縮の `.tar` です。指定した1カメラの画像を1fpsへ間引き、既定では2倍速・4K30fps・左上カウンタ＋画像47枠のMP4を最大20分ごとに作ります。tarごとの実画像数から時間を計算し、終了後はENDED、未使用枠はEMPTY、画像0枚はNO IMAGESで区別します。

先頭部分がtarごとに違い、`aaa/cam undis/`、`bbb/cam undis/` のように入っている場合は、suffixを使います。空白入りの引数は引用符で囲みます。tar内のJPEG名の空白もそのまま扱います。

```sh
./tilevideofortar \
  --input '/media/user/USB HDD/tars' \
  --image-dir 'cam undis' --image-dir-mode suffix \
  --output /data/ssd/review-trial --limit 47 \
  --temp-dir /data/ssd/review-cache
```

suffixはフォルダ名の並びで末尾一致させ、その配下を再帰的に読みます。各tarの全ヘッダーを確認し、画像のある候補が1つの場合に採用します。空ディレクトリ項目は候補にせず、後続JPEGも探索します。対象画像0枚のtarは配置を残して `NO IMAGES` を表示します。複数の画像入り候補があれば入れ子も含めて曖昧指定エラーで停止するため、より長いPATHや `--image-dir 'xxxx/cam undis' --image-dir-mode exact` で絞ってください。0バイト・破損JPEGも候補に数え、別フォルダへ暗黙に切り替えません。採用した完全相対フォルダはmanifestへ記録します。

suffixの起動時性能試験は、予算内に全ヘッダーを確認できたtarの確定JPEGだけを使います。未完走tarの画像は使わず、以前に確定した試料もなければ診断を保存して安全な初期戦略へ戻ります。本変換では全ヘッダーを確認してからフォルダを確定します。

1.1.1の `--read-mode auto` はseekと上限付きboundedを比較し、8GB tarの全量sequential読込を自動では選びません。boundedの読み捨ては64KiB以下のギャップ・tarごと16MiB以内です。ヘッダーや採用JPEGのread量は別で、OS先読みを含む実USB HDDの時間は実機で確認します。700枚なら70サンプルとなり、47tarの縮小RGBは約1.55GB/ページです。入力USB HDDと別のSSDへ `--temp-dir` と出力先を置くと、読み書きの競合を抑えられます。

出力先は新規または空のフォルダにしてください。既存ファイルを上書きしないため、同じ出力先で再実行する場合は別の空フォルダを指定します。入力tarは書き換えません。途中再開には対応していません。

## 4. 一時領域と出力の見方

一時領域には、自分が書き込めるローカルSSD上の場所を推奨します。`--check-env` の一時領域は `TMPDIR`、変換中の縮小画像キャッシュは `--temp-dir` で指定できます。以下のパスは先に用意した実際の場所へ読み替えてください。

```sh
TMPDIR=/mnt/local-ssd/tarvideo-tmp ./tilevideofortar --check-env --json

TMPDIR=/mnt/local-ssd/tarvideo-tmp ./tilevideofortar \
  --input /data/input --image-dir camera/front \
  --output /data/output/front-ssd \
  --temp-dir /mnt/local-ssd/tarvideo-tmp
```

動画チャンクと最終MP4は出力先に置くため、そちらにも空き容量が必要です。RAM・バッファ・キャッシュを調整する場合は `--memory-gib`、`--buffer-mib`、`--cache-gib` を指定できます。まず自動設定の `strategy.json` を確認してください。

- `overview_0001.mp4` など：確認用動画。
- `tiles.csv`：動画のタイル番号から、元tarの相対パス・動画ファイル・表示時刻を探す索引。
- `manifest.json`：入力数、表示区間、再生終了、エラー等の詳細。
- `strategy.json` とログ：選択した処理設定、試験結果、進捗・失敗理由。

終了コードは正常0、設定・実行失敗1、入力画像の不備あり2、中断130です。コード2でも有効な動画が完成している場合があります。ログとmanifestを確認してください。

## 5. 同梱資料と検証範囲

仕組みの説明は [6ページの図解PDF](docs/architecture/tilevideofortar-guide.pdf) を参照してください。FFmpeg・ffprobeを含む第三者ソフトウェアのバージョン、告知、ライセンスは `RELEASE.json`、`THIRD_PARTY_NOTICES.md`、`licenses/` に記録します。対応する原ソース・ライセンス・ビルド手順はmodernの `vendor/ffmpeg/sources/` とnvenc11の `vendor/ffmpeg-nvenc11/sources/` にそれぞれ同梱します。取得元commitとSHA256は `RELEASE.json.ffmpeg_profiles` から確認でき、利用者が再ビルドする必要はありません。

この配布物をどのOS・環境で実際に確認したかは、同梱の [RELEASE.json](RELEASE.json) と `validation/` の記録を確認してください。Ubuntu 22.04 / 24.04を対象としていても、実行確認済みの範囲はその記録によります。実HDD・A6000×2での長時間処理速度や、すべての環境で最速になることを保証する資料ではありません。
