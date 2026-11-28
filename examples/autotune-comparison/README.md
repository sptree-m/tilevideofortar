# 起動時調整あり・なしのKPI比較

同じ合成8MP入力47tarを、CPUのSVT-AV1で `--autotune off`、続けて `--autotune auto --tune-seconds 6` の順に1回ずつ変換しました。どちらもworkers/encoder-threads/read-modeは自動、RGBキャッシュには同じ `/tmp/tarvideo-autotune-compare-cache` を指定しています。

| 項目 | off | auto |
| --- | ---: | ---: |
| 総時間（main入口から最終MP4完成、秒） | 30.462 | 28.900 |
| 外部プロセスの経過時間（秒） | 30.611 | 29.185 |
| 起動時調整の時間（総時間に含む、秒） | 約0 | 5.911 |
| JPEG workers | 2 | 1 |
| エンコーダーthreads | 1 | 3 |
| チャンクの実フレーム数 | 450 | 300+150 |
| RGBキャッシュの最大ページ数 | 1 | 1 |
| 動画サイズ（bytes） | 1,360,807 | 1,360,807 |

この1組では内部計測でautoが **1.562秒、5.13%短縮** しました。Python起動から終了までの外部計測では **1.426秒、4.66%短縮** です。内部計測はPythonのimport完了後のmain入口からで、探索・試験・変換・最終コピー結合を含みます。外部計測はさらにPython起動・import、診断ファイルの最終書込み・プロセス終了も含みます。採用された試験候補はworkers1・threads3で、workers2・threads2も成功、workers4・threads1は時間予算内に完了せず除外されました。

両方とも同じ47tar・14,100画像から1,410画像を採用し、4K30・AV1 Main・yuv420p・BT.709 limited・450フレーム・15秒です。品質設定はCRF34、preset10、maxrate6Mで一致します。出力バイナリは同一ではありません。動画本体は同梱せず、[summary.json](summary.json)、各フォルダのstrategy.json・run.log・ffprobe.json・試験ログを保存しています。保存ログは行末空白のみ除去しています。

実効cgroup CPUは4、実GPU・実HDDなしのVM上の比較です。OSキャッシュは制御しておらず、各tar内は同じ静止8MP JPEGの繰り返しです。1回ずつの順次測定であり、統計的な優位性、実カメラ映像での速度、再現性、全設定での最速を保証しません。1ページなので、複数ページで働く実行中のフィードバックや2GPU分担の効果も測っていません。比較時のPythonファイルSHA256はコミット `3a15645` と全ファイル一致することを検証し、summary.jsonに記録しています。
