"""Build the Japanese architecture guide (documentation only).

Requires matplotlib and a Japanese font; neither adds a runtime dependency.
Run: python docs/architecture/generate.py
Optional: TARVIDEO_DOC_FONT=/path/to/Japanese-font.ttf
SVG glyphs are paths, so readers do not need the author's Japanese font.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tarvideo-docs-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/tarvideo-docs-cache")

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Polygon


ROOT = Path(__file__).resolve().parent
FONT = Path(os.environ.get("TARVIDEO_DOC_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
if not FONT.is_file():
    raise SystemExit("Set TARVIDEO_DOC_FONT to a Japanese font file")
BOLD = FONT.with_name(FONT.name.replace("Regular", "Bold"))
REGULAR = FontProperties(fname=str(FONT))
HEAVY = FontProperties(fname=str(BOLD if BOLD.exists() else FONT))
matplotlib.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "tilevideofortar-guide",
                            # Noto CJK TTC uses CFF outlines; Type 3 embeds the
                            # actual glyph drawings without Type 42 CID remaps.
                            "pdf.fonttype": 3, "savefig.facecolor": "#f6f8fc"})

INK, MUTED, LINE = "#15273e", "#53657a", "#65788e"
BLUE, TEAL, PURPLE, AMBER, GREEN = "#e1edfc", "#dff4f0", "#ece4fb", "#fff0d2", "#e1f1df"
ACCENT = "#2463ad"


class Slide:
    def __init__(self, number, title, subtitle):
        self.number = number
        self.fig, self.ax = plt.subplots(figsize=(16, 9), dpi=120)
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.ax.set(xlim=(0, 16), ylim=(0, 9))
        self.ax.set_axis_off()
        self.fig.patch.set_facecolor("#f6f8fc")
        self.fit_checks = []
        self.text(.6, 8.5, "tilevideofortar  /  図解ガイド", 11, MUTED, ha="left")
        self.text(.6, 7.96, title, 25, bold=True, ha="left")
        self.text(.6, 7.45, subtitle, 12, MUTED, ha="left")
        self.ax.plot([.6, 15.4], [7.12, 7.12], color="#d8e1ec", lw=1)
        self.text(.6, .27, "実装基準 a95011a  •  2026-11-28  •  表示・時間配置は説明用の模式図", 9, MUTED, ha="left")
        self.text(15.4, .27, f"{number:02d} / 06", 10, MUTED, ha="right")

    def text(self, x, y, value, size=14, color=INK, *, bold=False, ha="center", va="center", **kwargs):
        return self.ax.text(x, y, value, fontsize=size, color=color,
                            fontproperties=HEAVY if bold else REGULAR,
                            ha=ha, va=va, linespacing=1.5, **kwargs)

    def card(self, x, y, w, h, title, body="", fill="white", size=13):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                              facecolor=fill, edgecolor="#c5d1df", linewidth=1.2)
        self.ax.add_patch(patch)
        if body:
            title_artist = self.text(x+w/2, y+h-.34, title, size+1, bold=True)
            body_artist = self.text(x+w/2, y+(h-.55)/2, body, size)
            self.fit_checks.extend([(title_artist, patch), (body_artist, patch)])
        else:
            self.fit_checks.append((self.text(x+w/2, y+h/2, title, size, bold=True), patch))
        return patch

    def arrow(self, start, end, label="", *, dashed=False, color=LINE, rad=0, label_offset=(0, .2)):
        self.ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                         color=color, linewidth=1.6,
                                         linestyle="--" if dashed else "-",
                                         connectionstyle=f"arc3,rad={rad}"))
        if label:
            self.text((start[0]+end[0])/2+label_offset[0],
                      (start[1]+end[1])/2+label_offset[1], label, 10, color,
                      bbox=dict(facecolor="#f6f8fc", edgecolor="none", pad=1.5))

    def route(self, points, *, dashed=False, color=LINE):
        for start, end in zip(points, points[1:-1]):
            self.ax.plot([start[0], end[0]], [start[1], end[1]], color=color,
                         linestyle="--" if dashed else "-", linewidth=1.5)
        self.arrow(points[-2], points[-1], dashed=dashed, color=color)

    def save(self, name, pdf):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        for artist, patch in self.fit_checks:
            text_bounds = artist.get_window_extent(renderer)
            box_bounds = patch.get_window_extent(renderer)
            if (text_bounds.x0 < box_bounds.x0+3 or text_bounds.x1 > box_bounds.x1-3
                    or text_bounds.y0 < box_bounds.y0+2 or text_bounds.y1 > box_bounds.y1-2):
                raise RuntimeError(f"Text exceeds card in {name}: {artist.get_text()}")
        for artist in self.ax.texts:
            box = artist.get_window_extent(renderer)
            if box.x0 < 0 or box.y0 < 0 or box.x1 > self.fig.bbox.width or box.y1 > self.fig.bbox.height:
                raise RuntimeError(f"Text exceeds page in {name}: {artist.get_text()}")
        svg = ROOT / f"{name}.svg"
        self.fig.savefig(svg, metadata={"Date": None})
        # Matplotlib's multiline path attributes contain trailing spaces.
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
        self.fig.savefig(ROOT / f"{name}.png", dpi=110)
        pdf.savefig(self.fig)
        plt.close(self.fig)


def system(pdf):
    s = Slide(1, "大量のtarを、確認しやすい一覧動画へ", "読込は1担当。CPUで画像を軽くし、複数GPUで短い動画を作り、最後は再エンコードせず結合します。")
    xs = [.6, 3.63, 6.66, 9.69, 12.72]
    w, y, h = 2.68, 4.86, 1.75
    s.card(xs[0], y, w, h, "1  HDD読込", ".tarを1本ずつ\n指定カメラを選択\n10枚に1枚を採用", AMBER, 12)
    s.card(xs[1], y, w, h, "2  CPU並列縮小", "JPEGを並列デコード\n8MP → タイル寸法\n有界JPEGキュー", BLUE, 12)
    s.card(xs[2], y, w, h, "3  RGBキャッシュ", "RAM / SSDなど\n縮小画像だけを保存\nページ数・容量を制限", TEAL, 12)
    s.card(xs[3], y, w, h, "4  CPUで4K合成", "47画像＋カウンタ\ntar名・終了表示\n30fpsのフレーム", BLUE, 12)
    s.card(xs[4], y, w, h, "5  GPUで圧縮", "A6000 #0 / #1\nHEVC NVENC\n短いチャンクを分担", PURPLE, 12)
    for left, right in zip(xs, xs[1:]):
        s.arrow((left+w, y+h/2), (right, y+h/2))
    s.text(2.0, 4.35, "ヘッダー探索：seek / sequential\n採用JPEG取出し：常に位置順seek", 11, MUTED)
    s.text(8.0, 4.35, "JPEGデコード・4K合成はCPU側の処理", 12, ACCENT, bold=True)
    s.card(12.72, 2.0, w, 1.5, "6  圧縮チャンク", "出力先の .chunks\n一時容量を制限", AMBER, 12)
    s.card(8.0, 2.0, 3.4, 1.5, "7  別担当でコピー結合", "元の順に -c copy\n結合・検査を非同期実行", BLUE, 12)
    s.card(3.75, 2.0, 3.0, 1.5, "8  4K MP4", "3840 × 2160 / 30fps\n2倍速・無音・最大20分", GREEN, 12)
    s.card(.6, 2.0, 2.0, 1.5, "一覧確認", "動画で再生\nCSVで元tarを特定", "white", 11)
    s.arrow((14.06, 4.86), (14.06, 3.5))
    s.arrow((12.72, 2.75), (11.4, 2.75))
    s.arrow((8.0, 2.75), (6.75, 2.75))
    s.arrow((3.75, 2.75), (2.6, 2.75))
    s.text(8.0, 1.15, "RGBキャッシュは全チャンクの圧縮完了で解放。圧縮チャンクはMP4完成後に削除。", 12, MUTED)
    s.text(8.0, .7, "利用可能なGPUがなければCPUのSVT-AV1へ。A6000はAV1エンコード非対応。", 11, MUTED)
    s.save("01-system", pdf)


def view(pdf):
    s = Slide(2, "完成画面と、1fps・2倍速・30fpsの関係", "動画のfpsと、元画像の採用頻度を分けて考えます。tarごとの実画像数から再生時間を決めます。")
    for x, title, body, fill in [(.6, "元画像 10fps", "30秒 = 300画像", AMBER),
                                  (5.65, "1fpsへ間引き", "10枚おき = 30画像", BLUE),
                                  (10.7, "各画像を15フレーム保持", "30fpsで15秒再生 = 2倍速", GREEN)]:
        s.card(x, 6.0, 4.7, .92, title, body, fill, 11)
    s.arrow((5.3, 6.46), (5.65, 6.46))
    s.arrow((10.35, 6.46), (10.7, 6.46))
    gx, gy, gw = .6, .82, 8.55
    cell_w, cell_h = gw/8, gw/8*.75
    gh = cell_h*6
    for row in range(6):
        for col in range(8):
            index = row*8+col
            x, y = gx+col*cell_w, gy+(5-row)*cell_h
            s.ax.add_patch(Rectangle((x, y), cell_w, cell_h, facecolor="#0a1019", edgecolor="#8995a3", lw=.5))
            if index == 0:
                s.text(x+cell_w/2, y+cell_h/2, "COUNTER\n1–45 / N\nPage 1\n00:00", 7.5, "white")
                continue
            label_h = cell_h*32/360
            state = {9: "ENDED", 17: "NO IMAGES", 46: "EMPTY", 47: "EMPTY"}.get(index)
            if state:
                s.text(x+cell_w/2, y+(cell_h+label_h)/2, state, 7.0, "white", bold=True)
            else:
                sky = ["#a4c5da", "#bacfd5", "#8fb2c3"][index % 3]
                s.ax.add_patch(Rectangle((x+.018, y+label_h), cell_w-.036, cell_h-label_h-.018,
                                         facecolor=sky, edgecolor="none"))
                s.ax.add_patch(Polygon([(x+.02,y+label_h), (x+cell_w*.5,y+cell_h*.57),
                                        (x+cell_w-.02,y+label_h)], facecolor="#708f80", edgecolor="none"))
            if state != "EMPTY":
                status = "ERROR " if state == "NO IMAGES" else ""
                s.text(x+cell_w/2, y+label_h/2, f"{index:06d} {status}sample_{index:03d}.tar", 4.8, "white")
    s.text(gx+gw/2, gy+gh+.19, "8列 × 6行 = カウンタ1枠 ＋ 画像47枠", 12, bold=True)
    s.text(10.0, 5.35, "1枠の下：黒地に白文字のtar名", 13, bold=True, ha="left")
    s.ax.add_patch(Rectangle((10.0,4.32), 5.4, .72, facecolor="#acc8d3", edgecolor="#8995a3"))
    s.ax.add_patch(Rectangle((10.0,4.0), 5.4, .32, facecolor="black"))
    s.text(12.7, 4.16, "000009 sample_009.tar", 12, "white")
    s.text(10.0, 3.48, "長さが違う場合：ページ内の位置は固定", 12, bold=True, ha="left")
    x, width = 11.0, 4.3
    for y, label, end in [(2.85,"tar A",.5), (2.19,"tar B",1.0)]:
        s.text(10.72, y+.2, label, 11, ha="right")
        s.ax.add_patch(Rectangle((x,y), width*end,.4,facecolor="#77acdd",edgecolor="none"))
        s.text(x+width*end/2,y+.2,"画像再生",10)
        if end < 1:
            s.ax.add_patch(Rectangle((x+width*end,y),width*(1-end),.4,facecolor="#172332",edgecolor="none"))
            s.text(x+width*(1+end)/2,y+.2,"ENDED",10,"white")
    for dx, label in [(0,"0秒"),(.5,"7.5秒"),(1,"15秒")]:
        s.text(x+width*dx, 1.93, label, 10, MUTED)
    s.text(12.7, 1.28, "ENDED：再生終了（tar名は残る）\nEMPTY：未割当  /  NO IMAGES：対象画像0枚", 11)
    s.text(12.7, .7, "同じ枠に次tarを補充せず、最長tar終了後に次ページへ。", 10, MUTED)
    s.save("02-view", pdf)


def parallel(pdf):
    s = Slide(3, "読みながら縮小し、圧縮と結合も重ねる", "処理途中の一部を模式化。バーの長さ・時刻は実測値ではなく、同時進行と保存期間を示します。")
    start, scale = 3.6, .965
    def xx(value): return start+scale*value
    def bar(y, a, b, label, color):
        s.ax.add_patch(FancyBboxPatch((xx(a),y-.23),scale*(b-a),.46,
                                     boxstyle="round,pad=0,rounding_size=.06",facecolor=color,edgecolor="none"))
        s.text((xx(a)+xx(b))/2,y,label,10)
    lanes = [(6.38,"HDD読込（1担当）"),(5.58,"CPU JPEG縮小"),(4.78,"GPU #0"),
             (3.98,"GPU #1"),(3.18,"別担当のコピー結合"),(2.38,"RGBキャッシュ A"),(1.58,"RGBキャッシュ B")]
    for y,label in lanes:
        s.text(.7,y,label,12,bold=True,ha="left")
        s.ax.plot([3.4,15.4],[y-.4,y-.4],color="#dce4ee",lw=.7)
    # prepare_page waits for its decoders before the reader starts the next page.
    bar(6.38,0,2,"ページ A",AMBER); bar(6.38,2.6,4.1,"ページ B",AMBER); bar(6.38,4.6,6.1,"ページ C",AMBER)
    bar(5.58,.4,2.6,"Aを並列縮小",BLUE); bar(5.58,2.8,4.6,"Bを並列縮小",BLUE); bar(5.58,4.8,6.6,"Cを並列縮小",BLUE)
    for a,b,label in [(2.8,4.5,"A-1"),(4.5,6.2,"A-3"),(6.2,7.9,"B-2"),(8.0,9.7,"C-1")]:
        bar(4.78,a,b,label,PURPLE)
    for a,b,label in [(2.8,4.6,"A-2"),(4.6,6.3,"B-1"),(6.3,8.0,"B-3"),(8.0,9.9,"C-2")]:
        bar(3.98,a,b,label,PURPLE)
    bar(3.18,2.5,5.1,"前の完成パート",GREEN)
    bar(3.18,8.0,11.2,"次の完成パート",GREEN)
    bar(2.38,.4,2.6,"縮小結果を保存", "#ecf7f4")
    bar(2.38,2.6,6.2,"全3チャンクが完了するまで保持",TEAL)
    bar(1.58,2.8,4.6,"縮小結果を保存", "#ecf7f4")
    bar(1.58,4.6,8.0,"全3チャンクが完了するまで保持",TEAL)
    for y, when in [(2.38,6.2),(1.58,8.0)]:
        s.text(xx(when)+.12,y,"解放",10,ACCENT,ha="left")
    s.arrow((xx(9.8),6.65),(15.3,6.65),"時間の進行",label_offset=(0,.15))
    s.text(8.0,.8,"空いたGPUへ次のチャンクを配布。完成順が前後しても、結合する順序とカウンタ時刻は元どおり。",12,MUTED)
    s.save("03-parallel",pdf)


def startup(pdf):
    s=Slide(4,"起動時：小さく実測して、全体が早く終わる設定を選ぶ","KPIは起動から最終MP4完成まで。事前試験の費用も、選択する構成の評価に含めます。")
    xs=[.6,5.65,10.7]; w=4.7; y=5.45; h=1.35
    s.card(xs[0],y,w,h,"1  資源の安全な上限を確認","利用可能CPU / RAM / GPU\n一時領域・cgroup・affinity",BLUE,12)
    s.card(xs[1],y,w,h,"2  コーデック利用可否を試験","AV1 NVENC → HEVC NVENC\n→ CPU SVT-AV1",PURPLE,12)
    s.card(xs[2],y,w,h,"3  実入力から少量採取","対象カメラの実JPEG\nバイト・ヘッダー・時間を制限",AMBER,12)
    s.arrow((5.3,6.125),(5.65,6.125)); s.arrow((10.35,6.125),(10.7,6.125))
    y=3.1
    s.card(xs[2],y,w,1.55,"4  同品質の候補を実測","JPEG worker / encode threads\nGPU同時数 / ヘッダー読込方式\nデコードとエンコードの競合も測定",PURPLE,12)
    s.card(xs[1],y,w,1.55,"5  残り全体の時間を推定","読込・縮小・圧縮・起動・結合\nチャンク長は実測レートを使い\n割当てモデルで比較",BLUE,12)
    s.card(xs[0],y,w,1.55,"6  成功候補から構成を選択","安全な上限内で最短の推定時間\n失敗・未完了の試験は除外\n明示した手動値を維持",GREEN,12)
    s.arrow((13.05,5.45),(13.05,4.65)); s.arrow((10.7,3.875),(10.35,3.875)); s.arrow((5.65,3.875),(5.3,3.875))
    s.card(.6,1.12,4.7,1.12,"strategy.jsonへ記録","候補・測定値・選択理由・予算",TEAL,12)
    s.arrow((2.95,3.1),(2.95,2.24))
    s.text(10.5,2.22,"auto：探索は既定20秒の目標予算。短い入力では縮小。\nコーデック可否試験は別枠で、両方とも総時間に含みます。",12)
    s.text(10.5,1.24,"試験失敗時は、成功済みの構成または安全な初期構成へ。\nコーデック・品質・採用画像数を、資源調整で変更しません。",12,MUTED)
    s.save("04-startup",pdf)


def runtime(pdf):
    s=Slide(5,"実行中：負荷の変化を見て、JPEG並列数を調整","別の試験動画を周期生成せず、本変換の完成出力を観測します。破線は監視・制御の循環です。")
    s.card(.6,5.55,4.4,1.23,"1  ページの全チャンクが完了","経過時間 ÷ 出力フレーム数\n結合の実測コストも考慮",BLUE,12)
    s.card(5.6,5.55,4.4,1.23,"2  同じ設定世代で観測窓を作る","既定3ページの合計時間 / 総フレーム数\n旧世代・設定混在ページを除外",TEAL,11)
    s.card(10.6,5.55,4.8,1.23,"3  新しい試行を始めてよいか","再試行待機と、未着手の残りを確認\n評価・復帰の6ページ未満なら開始しない",AMBER,11)
    s.arrow((5,6.16),(5.6,6.16)); s.arrow((10,6.16),(10.6,6.16))
    s.route([(12.7,6.78),(12.7,6.97),(2.8,6.97),(2.8,6.78)],dashed=True,color=ACCENT)
    s.text(7.8,6.98,"待機・残量不足なら、試行せず観測を継続",9.5,ACCENT,
           bbox=dict(facecolor="#f6f8fc",edgecolor="none",pad=1))
    s.card(10.6,3.45,4.8,1.25,"4  JPEG worker数を増減","メモリ上限内の投入数を変更\n新設定で本変換を続行して計測",PURPLE,12)
    s.card(5.6,3.45,4.4,1.25,"5  完了時間が10%以上改善？","増やす場合も、減らす場合も同じ条件",BLUE,11)
    s.card(.6,3.45,4.4,1.25,"採用して、監視を継続","品質・コーデック・表示順は維持",GREEN,12)
    s.arrow((13,5.55),(13,4.7),"開始可",label_offset=(.6,0))
    s.arrow((10.6,4.075),(10,4.075)); s.arrow((5.6,4.075),(5,4.075),"はい")
    s.card(5.6,1.42,4.4,1.15,"改善しなければ元へ戻す","同じ遷移の待機を4 → 128安定窓へ",AMBER,11)
    s.arrow((7.8,3.45),(7.8,2.57),"いいえ",label_offset=(.7,0))
    s.route([(.6,4.075),(.27,4.075),(.27,6.16),(.6,6.16)],dashed=True,color=ACCENT)
    s.route([(7.8,1.42),(7.8,1.0),(15.73,1.0),(15.73,6.16),(15.4,6.16)],dashed=True,color=ACCENT)
    s.text(2.8,1.98,"安定時の速度が同方向へ25%以上、\n2窓続けて変われば待機を解除。\n通常候補がなくても64安定窓で監査。",11,MUTED)
    s.text(12.9,2.08,"手動worker指定 / autotune off は変更しない。\n試行開始済みなら末尾でも評価・復帰する。",10.5,MUTED)
    s.text(8.0,.68,"失敗した候補の再試行抑制と、休止中の候補改善の発見遅延にはトレードオフがあります。",11,MUTED)
    s.save("05-runtime",pdf)


def files(pdf):
    s=Slide(6,"コードの担当と、気になった画像から元tarを探す方法","上段は主な処理担当の対応。下段は、アノテーション投入前の確認と追跡に使う成果物です。")
    s.card(.6,5.55,3.0,1.22,"cli.py / __main__.py","引数・入力探索・実行開始\n結果ファイルの保存",BLUE,11)
    s.card(4.1,5.55,11.3,1.22,"pipeline.py：全体の進行管理","先読み・チャンク配布・キャッシュ参照・非同期結合・中断回収",BLUE,13)
    s.arrow((3.6,6.16),(4.1,6.16))
    s.card(.6,3.45,3.0,1.45,"resources.py / tuning.py","安全な予算を決定\n起動時の候補比較\n実行中のworker調整",TEAL,11)
    children=[(4.1,"archive.py","単一tar読込\n指定カメラの間引き・縮小",AMBER),
              (8.0,"render.py","4Kタイル合成\nラベル・カウンタ・終了表示",BLUE),
              (11.9,"encoder.py","FFmpeg / NVENC制御\ncodec試験・圧縮・コピー結合",PURPLE)]
    for x,title,body,color in children:
        s.card(x,3.45,3.5,1.45,title,body,color,11)
        s.arrow((x+1.75,5.55),(x+1.75,4.9))
    s.arrow((2.1,5.55),(2.1,4.9))
    s.text(8.0,2.83,"動画でタイル番号・tar名・動画内時刻を確認  →  tiles.csvの同じ番号  →  元tarの相対パス",13,bold=True)
    s.card(.6,1.08,4.5,1.15,"overview_0001.mp4 など","誰でも再生して一覧確認・最大20分ずつ",GREEN,11)
    s.card(5.65,1.08,4.5,1.15,"tiles.csv","動画ファイル・表示区間・元tarのパス",GREEN,11)
    s.card(10.7,1.08,4.7,1.15,"manifest / strategy / ログ","件数・エラー・実測値・選択と調整の履歴",TEAL,11)
    s.arrow((5.1,1.65),(5.65,1.65))
    s.text(8.0,.67,"長い名前は画面で省略される場合があります。同名tarも通し番号とCSVのパスで識別します。",11,MUTED)
    s.save("06-files",pdf)


def main():
    with PdfPages(ROOT / "tilevideofortar-guide.pdf", metadata={
        "Title": "tilevideofortar 図解ガイド", "Author": "tilevideofortar",
        "Subject": "実装a95011aに基づく構成・表示・並列処理・自動調整の説明",
        "CreationDate": None, "ModDate": None,
    }) as pdf:
        for build in (system,view,parallel,startup,runtime,files):
            build(pdf)
    print("Generated six SVG/PNG diagrams and tilevideofortar-guide.pdf")


if __name__ == "__main__":
    main()
