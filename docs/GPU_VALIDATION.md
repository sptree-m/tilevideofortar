# GPU実機での確認

1.1.1の公開時点ではGPU実機での成功記録はない。Ubuntu 22.04／24.04のCPU試験と、GPU選択の模擬試験を区別する。本手順で実機の結果を得てから、GPU型番・ドライバー・配布物を特定して確認済みと記録する。

## GitHubで実行する

`GPU hardware validation` ワークフローは手動実行専用である。Linux x86_64と、HEVC NVENCに対応するNVIDIA GPU、利用可能なドライバーのあるランナーが必要になる。標準の `ubuntu-22.04`／`ubuntu-24.04` ランナーへ指定を変えてもGPUは追加されない。

### 個人リポジトリでA6000を使う

1. [このリポジトリのランナー設定](https://github.com/sptree-m/tilevideofortar/settings/actions/runners) を開き、**New self-hosted runner** でLinux x64を選ぶ。
2. 画面の案内に従ってA6000搭載Ubuntu上にランナーを登録する。ラベル `gpu-nvenc` を付け、ランナーを起動する。登録トークンをこのチャットへ貼り付ける必要はない。
3. [Actions](https://github.com/sptree-m/tilevideofortar/actions) の **GPU hardware validation** → **Run workflow** を開く。`runner_label` に実際のラベル、`release_tag` に `v1.1.1` を指定する。
4. 完了後、実行のSummaryと検証artifactを確認する。CPU fallbackをGPU成功として扱わない。

ランナー名だけを付けてもGPU機が作られるわけではない。登録済みのランナーがそのラベルで待機している必要がある。こちらにラベル名を伝えれば、GitHub接続からテストを起動し、結果を確認できる。

### GitHub提供のGPU機を使う

GitHubのGPU larger runnerはTeam／Enterprise Cloudを利用する組織向けで、標準ランナーとは別の有料機である。公式のGPU構成にはTesla T4がある。個人リポジトリから組織のGPU機を直接利用する構成ではないため、組織側の検証用リポジトリとランナーへのアクセス設定が必要になる。

検証用の組織リポジトリで同じワークフローと検査スクリプトを使い、実際のGPUランナーのラベルを指定できる。公開配布物は元の `sptree-m/tilevideofortar` Releaseから取得する。GPU機の契約・課金設定やリポジトリ移管はこの手順で自動作成しない。

料金・利用条件は [larger runners](https://docs.github.com/en/actions/concepts/runners/larger-runners)、[GPU構成](https://docs.github.com/en/actions/reference/runners/larger-runners)、[料金表](https://docs.github.com/en/billing/reference/actions-runner-pricing) を参照する。

## 対象PCで直接実行する

展開した配布フォルダで次を実行する。実データのtarは使わない。

```sh
nvidia-smi --query-gpu=index,name,driver_version --format=csv > gpu.csv
./tilevideofortar --check-env --encoder hevc-nvenc --json > hevc-gpu.json
```

明示した `hevc-nvenc` はCPUへ代替しない。GPUが使えなければ終了コード1になる。成功時は `success=true`、`checks.video.encoder=hevc-nvenc`、実結果の `codec=hevc` を確認する。検査には4Kエンコード、チャンクのコピー結合、フレーム・時刻・色タグ・実デコード画素の確認を含む。

結果は対象GPUとそのドライバーの組み合わせについての確認になる。新しいドライバーでの成功を、旧ドライバー上の成功として扱わない。A6000×2の長時間性能や実HDDの100時間変換も、別の実測項目である。
