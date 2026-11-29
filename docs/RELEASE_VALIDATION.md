# Linux x86_64 配布版1.0.0の検証

2026-11-28。配布版はPython 3.12、NumPy 2.3.5、Pillow 12.0.0、日本語Notoフォント、専用ビルドのFFmpeg／ffprobe 7.1.5を同梱する。FFmpegはSVT-AV1 2.3.0、x264、dav1d、NVENCヘッダー12.1.14.0を固定ソースからビルドした。各配布物の正確なソースcommit、依存、バイナリSHA、ビルド条件は同梱の `RELEASE.json` と `vendor/ffmpeg/sources/` に記録する。

## 実施した確認

- ソースの全190テスト成功（31.685秒）。配布用に固定したPython依存と、実際に同梱するFFmpeg／ffprobeを使った。ログは [release-test-results.txt](release-test-results.txt)。可変長、2倍速、4K30、分割・結合、ENDED/EMPTY、CPU試験、GPU模擬試験を含む。
- 自前FFmpeg／ffprobeのELF監査が成功。要求GLIBCの最大は2.28、GLIBC_PRIVATE・C++ ABI依存はない。Python側のバイナリも含む配布物全体は69 ELFパスを監査し、GLIBC最大2.28、未解決依存なしで成功した。Ubuntu標準のlibstdc++6とlibgcc-s1はOS側を使う。
- frozen配布物の既定コーデックで、8MP JPEGのデコード、日本語描画、4K30の2チャンク生成・コピー結合を確認した。GPUのない開発環境ではCPUのSVT-AV1を採用した。
- 配布物全体を日本語・空白を含む別フォルダへコピーし、読み取り専用にして、別cwdから実行した。PATH上の偽Python・偽FFmpeg／ffprobeが呼ばれないことと、同梱版を実際に使うことを確認した。
- 対象カメラ以外が混ざる11枚・30枚のtarを入力し、画像の間引き、17/45フレームの実再生時間、36/9フレームへの動画分割、ENDED切替、ファイル名、CSVの対応を実変換・実デコードで確認した。
- アーカイブにはディレクトリ755、実行ファイル755、その他ファイル644の権限を保存する。アーカイブ全体のSHA256を別ファイルへ出力する。

個々の配布物の機械可読な結果は `validation/abi.json`、`validation/check-env.json`、`validation/smoke.json` に同梱する。元のソースは `source.tar.gz`、動画ツールの対応原ソース・patch・ビルド手順・ライセンスは `vendor/ffmpeg/sources/` に収録する。

## 計測範囲

実ビルド・CPU実行環境はDebian 13のLinux x86_64、ホストglibc 2.41である。古い公開ABIを指定してビルドし、同梱する全ELFを別途監査している。これだけでUbuntu 22.04 / 24.04の実動確認済みとは扱わない。Ubuntuの実OS・A6000×2での実行は本記録時点では未検証。GitHub ActionsのOS別検証結果が得られた場合は、そのrunと検査したアーカイブを区別して追記する。

利用者の対象PCでは、通常の検査に加えて `./tilevideofortar --check-env --encoder hevc-nvenc --json` で実際のGPU圧縮を確認できる。NVIDIAヘッダーが要求するLinuxドライバーの最小条件は530.41.03で、機器・ドライバーの実動判定はこの検査による。

## 公開ReleaseのCI配布物

2026-11-28に [v1.0.0](https://github.com/sptree-m/tilevideofortar/releases/tag/v1.0.0) を公開した。上記のローカルDebianビルドとは別に、同じクリーンなソースcommit `ac3933db62ef6c0a7941e3437ecb3a5b375eb69e` からUbuntu 22.04でビルドし、そのアーカイブをUbuntu 22.04／24.04の両方で実変換検証した。[ビルド・両OS試験](https://github.com/sptree-m/tilevideofortar/actions/runs/46197227947) は成功し、そのrunの公開工程だけを修正後の [公開run](https://github.com/sptree-m/tilevideofortar/actions/runs/46199241834) で再実行した。成果物の再利用時にも元runの3job成功、現在のタグと配布物のcommit一致を検査した。

公開アーカイブは `tilevideofortar-1.0.0-linux-x86_64.tar.gz`、109,664,420 bytes、SHA256は `ec658bc167a4eeb8f3cab2557d2c12f5b8e73af6b54f99c01fa7cb029ecb4c8e`。Releaseから再ダウンロードしたアーカイブのSHA256を元のチェックサムと照合し、両OSの試験JSONも元の記録との一致を確認してから公開した。GitHub側のasset digestもビルド記録と一致する。

Releaseにはこのアーカイブ・SHA256ファイルと `smoke-ubuntu-22.04.json`、`smoke-ubuntu-24.04.json` を添付した。Ubuntu両環境の確認はCPU試験であり、A6000×2・実HDD・100時間入力の性能検証は含まない。配布物ごとにハッシュが異なるため、公開版を取得するときはReleaseに添付したチェックサムを使用する。

## 1.1.0のNVENC API互換構成（2026-11-29）

- 配布用に固定したPython依存と既存modernの専用FFmpegを使い、全240テストが43.627秒で成功した。[実行ログ](nvenc-compat-test-results.txt) を保存した。新API失敗から旧APIへの選択、同品質の候補比較、GPU集合ごとの資源計画、期限・中断・明示工具固定・不整合GPU subset・工具混在拒否・配布元SHA検査を含む。GPU選択は模擬試験である。
- nvenc11は同じFFmpeg 7.1.5、NVENC API 11.0の固定ヘッダー、x264から実ビルドした。ffmpeg／ffprobeの2 ELFを監査し、最大GLIBC 2.28・未解決依存なしで成功した。
- 実際のnvenc11工具を明示したCPU H264の環境検査が成功した。JPEG縮小・日本語描画・4K30・2チャンク結合・ffprobeを確認した。互換性プローブ自体も2＋3フレームのコピー結合、PTS/DTS、色タグ、faststart、出力を実デコードした8×8 RGBパッチのフレーム順・色を検査する。
- modernのSVT-AV1でも同じ完全プローブが成功した。使用中のJPEG処理とPillow依存は維持した。

ここまでの実ビルド・CPU試験はDebian 13で実施した。1.1.0配布物のUbuntu 22.04／24.04検証はReleaseに記録するActions実行で別途確認する。旧ドライバー上のNVENC、A6000×2、実HDDの100時間入力での実動・最大性能は本記録では未検証である。

### 1.1.0の公開済みCI配布物

2026-11-29、[Actions run 46205127392](https://github.com/sptree-m/tilevideofortar/actions/runs/46205127392) のビルド・Ubuntu 22.04／24.04試験・公開jobがすべて成功し、[v1.1.0](https://github.com/sptree-m/tilevideofortar/releases/tag/v1.1.0) をlatest Releaseとして公開した。ソースはクリーンなcommit `5388233689c0b7e6d7ffde9e6941479dd64d7fe0`。各OSで同じ配布アーカイブの通常smokeに加え、nvenc11工具を明示したCPU H264の4K変換・コピー結合と工具ペア固定を検査した。

公開アーカイブは131,347,872 bytes、SHA256は `cd9ea2b40be9e1626d94a99a0f63eed21df65d469aa1d3588686b2f75af1ec3c`。添付後に再ダウンロードし、元のSHA256と4つの試験JSONとの一致を確認してから公開した。GitHubのasset digestがビルド記録と一致すること、6添付ファイルがuploaded状態であることも確認した。ローカルDebianビルドのハッシュとは区別する。

このUbuntu検証もCPU試験である。旧ドライバー・A6000実機のNVENC動作と性能は対象PCでの `--check-env --encoder hevc-nvenc --json` と実データ変換で確認する。

## 1.1.1の大容量tar検証（2026-11-29）

固定Python依存とmodern専用FFmpegを使った全269テストが46.391秒で成功した。[実行ログ](usb-tar-test-results.txt) を保存した。新しいbounded reader、校正領域間のdiscard予算共有、unsafeなauto選択拒否、ヘッダー終了時のcounter固定、700／701／710枚の2倍速時間計算、GPU手動検証の結果判定も含む。GPU実機試験は含まない。

`tests/test_large_tar.py` は論理8,029,942,784 bytesの通常USTARを、ホスト上の疎なファイルとして作る。GNU sparse画像メンバーではない。空白入りの `xxxx/cam undis` とJPEG名、同名DIR項目前後、11他カメラ、似たprefix、異なる先頭フォルダ、逆の物理順にある701枚の小さな合成JPEGを混在させた。seek／boundedとも71枚を抽出し、自然順の採用画素・正確なpayload読込量・4GiBを越えるseekを検証した。巨大な非対象payload内部のreadをguardで拒否し、誤って8GBを読み始めた場合は即失敗する。

このfixtureでのアプリread量はseek 2,245,317 bytes、bounded 19,021,804 bytes。採用JPEGは両方式とも45,440 bytes、bounded discardは16,776,487 bytesで16MiB以内だった。小さなJPEGと疎なファイルの測定であり、実8MP画像のサイズや、実USB HDDの物理読込量・所要時間を示す数値ではない。8MP JPEGは別の既存実変換試験で確認する。先頭フォルダが変わる場合の照合変更は利用者の回答待ちで、今回は既存の正確な相対パス指定を維持する。
