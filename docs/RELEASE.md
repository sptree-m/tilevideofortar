# Linux x86_64 リリースの方針

対象はUbuntu 22.04 / 24.04のIntel・AMD x86_64。最初の配布版は既存のソフトウェア版に合わせて1.0.0とする。CPU専用にも対応し、A6000などでのGPU圧縮は対象機の実試験に成功した場合に使う。

## 配布物と外部依存

Python 3.12、NumPy、Pillowと必要なネイティブ依存をPyInstallerのonedir形式へ同梱し、FFmpegとffprobeも配布フォルダへ含める。初回起動ごとの全量展開を避けるため、onefile形式にはしない。`tilevideofortar-1.0.0-linux-x86_64.tar.gz` を展開し、フォルダ内の `./tilevideofortar` を実行する。利用者によるPython・pip・仮想環境・システムFFmpegの準備は不要。

ローカル配布ビルドは `--system-cxx` を使い、glibc 2.35以上・`libstdc++6`・`libgcc-s1` をUbuntu標準のOSランタイムとして利用する。ビルドホストのlibstdc++/libgccを同梱して新しいglibc依存を持ち込まない。通常のUbuntuワークステーションには存在するが、最小構成のOSで欠落している場合は標準ランタイムが必要となる。これはGPU利用時に追加で必要なNVIDIAドライバーとは別の前提である。

同じLinux x86_64ビルドのFFmpeg・ffprobeを、実行ファイルと同じ階層の `bin/ffmpeg`、`bin/ffprobe` に同梱する。frozen実行時の既定はこの組で、作業ディレクトリやシステムPATHに依存させない。`--ffmpeg` の明示値は同梱版より優先し、独自ビルドを使う場合も対応するffprobeと、選択コーデック・MP4・concat・色設定・setts・SVT-AV1のcapped CRF等の必要機能を実試験で確認する。

GPU用のNVIDIAドライバーは対象機のものを使い、同梱しない。CUDA Pythonパッケージは不要。A6000はAV1エンコード非対応のためHEVC NVENCの採用が正常で、同梱FFmpegのNVENC利用可否を対象機で実試験する。GPUが使えることとCPUのSVT-AV1 fallbackが使えることを別々に確認する。

日本語フォントを同梱し、明示 `--font` がなければ配布フォルダ内のフォントを既定として使う。実行場所・インストール先に依存しない相対配置とする。FFmpeg・ffprobeを含む同梱ソフトウェアのバージョン・ビルド識別情報・第三者ライセンス・対応する上流ソースの取得案内を `RELEASE.json`、`THIRD_PARTY_NOTICES`、`licenses/` に記録・同梱する。本体のライセンス条件をこのパッケージ作成で変更しない。

## frozen実行と事前確認

同梱FFmpeg・ffprobeの起点は `Path(sys.executable).resolve().parent / 'bin'` とする。Python内部の一時展開先 `_MEIPASS` を起点にせず、`_internal`・`bin` を含むフォルダ全体の配置を維持すれば、別cwdや読み取り専用の配置先でも使えるようにする。同梱ツールが欠落した場合はそのパスのエラーとして検出し、黙ってシステム版へ切り替えない。`--ffmpeg ffmpeg` を含む明示値は既定と区別して尊重する。フォント等のPython内部データの探索とは分ける。

PyInstallerが変更するライブラリ探索環境を子プロセスへそのまま渡さない。frozen実行時は子プロセスに渡す環境コピーだけで `LD_LIBRARY_PATH_ORIG` を復元し、元の値がなければ `LD_LIBRARY_PATH` を外す。親プロセスや通常Python実行時の環境は変更しない。同梱・明示指定のFFmpeg/ffprobeとnvidia-smiに適用し、PATHやGPU選択の環境は維持する。

`--version` を追加する。`--check-env` は入力tarや出力先を要求せず、実行環境、画像デコード、日本語描画、FFmpeg/ffprobeと短い4Kエンコード・コピー結合を確認し、使えない機能を報告する。試験用ファイルは一時領域に作り、終了後に削除する。GPUが使えることとCPUのAV1 fallbackが使えることは別に判定する。変換開始時もffprobeの不在・起動失敗を早期に検出する。

## ビルドと検証

ビルド用依存を固定し、クリーンなソースから作成する。配布物に版、ソースcommit、同梱依存一覧、ビルド環境、FFmpeg/ffprobeのビルド識別情報・取得元・チェックサム、ELF ABI検査結果を記録し、配布物のSHA256チェックサムを生成する。実入力・認証情報・開発用仮想環境・テスト用データを混入させない。

ホストOSの版だけで互換性を判断せず、bootloader・libpython・拡張モジュール・FFmpeg/ffprobeを含む同梱依存の全ELFを検査する。x86_64とGLIBC 2.35以下を目標条件とし、glibc自体は同梱しない。最終的にはUbuntu 22.04 / 24.04のクリーン環境で、システムFFmpeg・Pythonの準備なしに起動・小さなJPEG tarからの実動画生成と結合を確認する。実行環境が得られない場合はABI検査とホスト実行の範囲を明記し、Ubuntu実動確認済みとは表示しない。

バイナリの `--help` だけでは合格とせず、既定が同梱 `bin` の組を使うこと、`--ffmpeg` の明示値が優先されること、日本語や空白を含む展開先・別の作業ディレクトリ・読み取り専用のインストール先からも動くことを確認する。GPU実機の試験ができない場合はCPU試験と区別する。通常のソース版の回帰試験も実行する。
