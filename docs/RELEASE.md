# Linux x86_64 リリースの方針

対象はUbuntu 22.04 / 24.04のIntel・AMD x86_64。複数のNVENC API世代を同梱する配布版を1.1.0とする。CPU専用にも対応し、A6000などでのGPU圧縮は対象機の実試験に成功した場合に使う。JPEG/Pillowによる画像読込・縮小は従来のままとする。

1.1.1では大きなUSB HDD上のtarに対する自動ヘッダー探索を修正し、全量sequentialを自動で選ばず、seekと読み捨て上限付きboundedを比較する。`--image-dir 'cam undis' --image-dir-mode suffix` でtarごとに異なる先頭フォルダへ対応し、画像入り候補が一つの場合だけ採用する。配布smokeは異なる先頭パス・空白名・空DIRを含む実動画を両Ubuntuで検証する。

## 配布物と外部依存

Python 3.12、NumPy、Pillowと必要なネイティブ依存をPyInstallerのonedir形式へ同梱し、FFmpegとffprobeも配布フォルダへ含める。初回起動ごとの全量展開を避けるため、onefile形式にはしない。`tilevideofortar-1.1.1-linux-x86_64.tar.gz` を展開し、フォルダ内の `./tilevideofortar` を実行する。利用者によるPython・pip・仮想環境・システムFFmpegの準備は不要。

ローカル配布ビルドは `--system-cxx` を使い、glibc 2.35以上・`libstdc++6`・`libgcc-s1` をUbuntu標準のOSランタイムとして利用する。ビルドホストのlibstdc++/libgccを同梱して新しいglibc依存を持ち込まない。通常のUbuntuワークステーションには存在するが、最小構成のOSで欠落している場合は標準ランタイムが必要となる。これはGPU利用時に追加で必要なNVIDIAドライバーとは別の前提である。

FFmpeg本体は同じ7.1.5を使い、NVENC API 12.1のmodernとAPI 11.0のnvenc11を別ビルドとして同梱する。各FFmpegには同じビルドのffprobeを対にする。対応ソースを確認できない事前ビルドの流用は行わない。

| profile ID | API・ヘッダー | 配布内の工具 | 対応ソース・ビルド情報 |
| --- | --- | --- | --- |
| modern | 12.1 / n12.1.14.0 | `bin/ffmpeg`・`bin/ffprobe` | `vendor/ffmpeg/` |
| nvenc11 | 11.0 / n11.0.10.3 | `bin/nvenc11/ffmpeg`・`bin/nvenc11/ffprobe` | `vendor/ffmpeg-nvenc11/` |

frozenの既定設定では両組を候補に実試験し、同じコーデック・品質条件で成功した同一工具のGPU組を選ぶ。採用後はwriter・ffprobe・コピー結合をその工具へ固定し、異なるAPI世代のチャンクを混ぜない。AV1 NVENC → HEVC NVENC → modernのCPU SVT-AV1の優先順を維持する。nvenc11にはHEVC NVENCとCPU検査用のx264を用意し、SVT-AV1はmodernに保持する。`--ffmpeg` の明示値は固定し、自動世代選択で置き換えない。独自ビルドにも対応ffprobeと必要なコーデック・MP4・concat・色設定・setts等の機能が必要となる。

GPU用のNVIDIAドライバーとそのランタイムライブラリは対象機のものを使い、同梱しない。CUDA Pythonパッケージは不要。API上のLinux最小条件はmodernが530.41.03、nvenc11が455.28だが、RTX A6000自体のLinuxサポート追加は460.27.04である。APIの最低値だけでGPU対応やUbuntuのドライバー動作を保証しない。A6000はAV1エンコード非対応のためHEVC NVENCの採用が正常で、`--check-env` の実エンコードを最終判断に使う。旧ドライバー・GPU実機では未検証で、CPUのSVT-AV1 fallback成功もGPU成功とは分けて記録する。

日本語フォントを同梱し、明示 `--font` がなければ配布フォルダ内のフォントを既定として使う。実行場所・インストール先に依存しない相対配置とする。FFmpeg・ffprobeを含む同梱ソフトウェアのバージョン・ビルド識別情報・第三者ライセンス・対応する上流ソースの取得案内を `RELEASE.json`、`THIRD_PARTY_NOTICES`、`licenses/` に記録・同梱する。本体のライセンス条件をこのパッケージ作成で変更しない。

## frozen実行と事前確認

同梱工具の起点は `Path(sys.executable).resolve().parent / 'bin'` とし、modernは直下、nvenc11は `nvenc11/` の対を使う。実行用パスはそれぞれ対応する `vendor/ffmpeg*/bin/` への相対symlinkとする。Python内部の `_MEIPASS` を起点にせず、`_internal`・`bin`・`vendor` を含む全体を保持すれば別cwd・読み取り専用配置でも動くようにする。宣言した工具の欠落は候補の失敗として記録し、PATHの別工具で隠さない。`--ffmpeg ffmpeg` を含む明示値は既定と区別して尊重する。

PyInstallerが変更するライブラリ探索環境を子プロセスへそのまま渡さない。frozen実行時は子プロセスに渡す環境コピーだけで `LD_LIBRARY_PATH_ORIG` を復元し、元の値がなければ `LD_LIBRARY_PATH` を外す。親プロセスや通常Python実行時の環境は変更しない。同梱・明示指定のFFmpeg/ffprobeとnvidia-smiに適用し、PATHやGPU選択の環境は維持する。

`--version` を追加する。`--check-env` は入力tarや出力先を要求せず、実行環境、画像デコード、日本語描画、FFmpeg/ffprobeと短い4Kエンコード・コピー結合を確認し、使えない機能を報告する。試験用ファイルは一時領域に作り、終了後に削除する。GPUが使えることとCPUのAV1 fallbackが使えることは別に判定する。変換開始時もffprobeの不在・起動失敗を早期に検出する。

## ビルドと検証

modernはFFmpeg 7.1.5、SVT-AV1 v2.3.0、x264、libdav1d、nv-codec-headers 12.1.14.0の5原ソース、nvenc11は同じFFmpeg 7.1.5・x264とnv-codec-headers 11.0.10.3の3原ソースを使う。各取得元commitとアーカイブSHA256を固定する。Zig 0.14.1でglibc 2.28をターゲットにビルドし、CPUの最低命令セットはSSE2を基準にする。コーデック内部の実行時SIMD選択は維持する。配布対象OSはUbuntu 22.04 / 24.04・glibc 2.35以上のままとする。

同梱FFmpegはローカルfile/pipe、MP4・concat・rawvideoと本ソフトに必要な色変換・setts等へ絞り、一般用途のネットワーク機能等は収録しない。各組の対応原ソース・ライセンス・ビルドスクリプト・コマンドを `vendor/ffmpeg/sources/` と `vendor/ffmpeg-nvenc11/sources/` へ個別に同梱する。`RELEASE.json.ffmpeg_profiles` にid、NVENC API、API最小ドライバー、工具パス、個別SHA256と出自を記録し、既存の `RELEASE.json.ffmpeg` はmodernの情報として保持する。ライセンスinventoryにもprofile IDを付けて両組を掲載する。

配布builderの `--compat-ffmpeg-root` と `--compat-vendor-manifest` は対で指定する。1.0.xの歴史的な単一組ビルドは許容するが、1.1以降の完成配布では両指定を必須とし、片方の組だけでは生成しない。両組のffmpeg/ffprobeと原ソースのSHA256・ライセンスを個別に確認し、従来の全ELF ABI監査へ追加する。nvenc11は明示 `--ffmpeg` によるCPU H264の4K実変換・コピー結合検査を配布builderで必須とし、`validation/check-env-nvenc11-h264.json` に結果を残す。この検査を旧ドライバー上のNVENC実機成功とは扱わない。

ビルド用依存を固定し、クリーンなソースから作成する。配布物に版、ソースcommit、同梱依存一覧、ビルド環境、FFmpeg/ffprobeのビルド識別情報・取得元・チェックサム、ELF ABI検査結果を記録し、配布物のSHA256チェックサムを生成する。実入力・認証情報・開発用仮想環境・テスト用データを混入させない。

ホストOSの版だけで互換性を判断せず、bootloader・libpython・拡張モジュール・FFmpeg/ffprobeを含む同梱依存の全ELFを検査する。x86_64と要求GLIBC 2.35以下を目標条件とし、GLIBC_PRIVATEへの依存も検査する。glibc自体は同梱しない。最終的にはUbuntu 22.04 / 24.04のクリーン環境で、システムFFmpeg・Pythonの準備なしに起動・小さなJPEG tarからの実動画生成と結合を確認する。実行環境が得られない場合はABI検査とホスト実行の範囲を明記し、Ubuntu実動確認済みとは表示しない。

バイナリの `--help` だけでは合格とせず、既定が同梱 `bin` の組を使うこと、`--ffmpeg` の明示値が優先されること、日本語や空白を含む展開先・別の作業ディレクトリ・読み取り専用のインストール先からも動くことを確認する。GPU実機の試験ができない場合はCPU試験と区別する。通常のソース版の回帰試験も実行する。

## 開発者向けの再ビルド

Linux x86_64、Python 3.12、GNU make/binutils、pkg-config、NASM 2.15以上、日本語Notoフォントを使う。`packaging/requirements-media-build.txt` でPyInstallerとビルド用ツールを固定する。modernの `source-lock.json`、nvenc11の `source-lock-nvenc11.json` のソースcommitとSHA256に一致しないアーカイブは使用しない。

```sh
python3.12 -m venv build/release-venv
build/release-venv/bin/python -m pip install --only-binary=:all: -r packaging/requirements-media-build.txt
build/release-venv/bin/python packaging/build_ffmpeg.py --profile modern --work-dir build/vendor-ffmpeg-clean --jobs 4
build/release-venv/bin/python packaging/build_ffmpeg.py --profile nvenc11 --work-dir build/vendor-ffmpeg-nvenc11 --jobs 4
build/release-venv/bin/python packaging/build_linux.py \
  --ffmpeg-root build/vendor-ffmpeg-clean/vendor \
  --vendor-manifest build/vendor-ffmpeg-clean/vendor/vendor-manifest.json \
  --compat-ffmpeg-root build/vendor-ffmpeg-nvenc11/vendor \
  --compat-vendor-manifest build/vendor-ffmpeg-nvenc11/vendor/vendor-manifest.json \
  --system-cxx
```

ソース取得にはGitHub CLIも利用する。取得済みソースを各work-dirの `downloads/` へ置く場合は、FFmpegビルドに `--offline` を指定できる。最終パッケージはクリーンなcommitの一時snapshotから作り、同じcommitのソースを収録する。全ELF ABI監査、同梱版の環境検査、nvenc11の明示CPU H264検査、実動画smokeに成功してから `dist/` にアーカイブとSHA256を生成する。既存の同名出力は上書きしない。

GitHub Actionsの `Linux x86_64 release package` は手動実行でビルドし、その同じ配布アーカイブをUbuntu 22.04 / 24.04で検証する。実行済みかどうかと結果は、個別リリースの検証記録を参照する。

`release_tag` を空にすると生成物をActionsのartifactに保存するだけで、Releaseは公開しない。既存のタグ（例: `v1.1.0`）を指定した場合、そのタグのソースから再ビルドする。事前に同じタグの添付ファイルが空のdraft Releaseと、ワークフロー側の `docs/releases/<tag>.md` を用意する。両OSの実変換試験が成功した後、公開専用jobだけに `contents: write` を付与して配布物と試験結果を添付する。アップロードしたファイルを再ダウンロードして元のSHA256・試験記録を照合し、生成物のcommit・ハッシュ・Actions実行URLを説明へ追記してから公開する。公開済みReleaseの変更と既存添付ファイルの上書きは拒否し、処理の途中でもReleaseのdraft状態・ID・タグのcommitを再確認する。途中で失敗し添付ファイルが残った場合は、その内容を確認してから再実行する。

ローカルビルドとActionsビルドでは、同じアプリのソースタグでも配布物のSHA256が異なる場合がある。公開Releaseのチェックサムと実行記録をその配布物の正本として扱う。

### v1.1.1の公開結果（2026-11-29）

[GitHub Release](https://github.com/sptree-m/tilevideofortar/releases/tag/v1.1.1) にLinux x86_64パッケージ、SHA256、両Ubuntuの通常smoke／互換FFmpeg検査JSONの計6ファイルを公開した。[Actions run 46239019815](https://github.com/sptree-m/tilevideofortar/actions/runs/46239019815) のbuild・Ubuntu 22.04／24.04 smoke・publishがすべて成功し、添付後の再ダウンロード照合も完了した。

- 配布物のソース: `fbea52d71f2b479f7cbd358a780e0c5f7ee01335`（クリーンなタグ `v1.1.1`）
- 公開アーカイブ: `tilevideofortar-1.1.1-linux-x86_64.tar.gz`、131,441,165 bytes
- 公開SHA256: `f7dfcd7a0a5b818aeea1187dd4a0e79197c74b325204c87ed5d3742563a461ee`
- 全289テスト、異なる先頭フォルダ・空白名・空DIRを含む凍結版の実動画試験に成功。CPUでの検証で、GPU／USB HDD実機の性能は未確認。

公開工程だけをやり直す場合は、`artifact_run_id` に以前のActions run IDを指定できる。指定runのビルドと両OSのsmoke成功、保存された試験記録、現在のタグと配布物のcommit一致を改めて確認し、同じartifactを再利用する。新しいビルドは行わない。下書きReleaseはタグ名の取得APIに現れないため、認証済みのRelease一覧から探して数値IDで検査する。
