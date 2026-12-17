"""把 near/mid/far 三张透明图渲染成一张展台效果图。

远层 transparent 图是"满幅背景"，直接铺在卡纸上会看到补洞痕迹；
这里用 labels.png 里的远层标签重建远层的镂空轮廓，让三张卡都像剪纸。

用法：
    python -m pipeline.render_stage \
        --src outputs/xishan_large/layers3 \
        --labels outputs/xishan_large/labels.png \
        --out outputs/xishan_large/layers3/render.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PAPER = (239, 230, 211)
CARD_BG = (247, 242, 231)
INK = (74, 66, 54)
LINE = (176, 166, 146)
FONT = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"


def mask_alpha(labels_path: Path, ids: list[int]) -> Image.Image:
    lab = np.array(Image.open(labels_path).convert("L"))
    mask = np.isin(lab, ids).astype(np.uint8) * 255
    a = Image.fromarray(mask).filter(ImageFilter.GaussianBlur(2))
    return a


def main() -> None:
    ap = argparse.ArgumentParser(description="把 near/mid/far 三层渲染成一张展台效果图")
    ap.add_argument("--src", default="outputs/xishan_large/layers3")
    ap.add_argument("--labels", default="outputs/xishan_large/labels.png")
    ap.add_argument("--out", default="outputs/xishan_large/layers3/render.jpg")
    ap.add_argument("--shift", default="24,10,3")
    ap.add_argument("--title", default="溪山行旅图（局部）· 三层剪纸")
    ap.add_argument("--captions", default="山脊 · 雾 · 边角山体,浅崖 · 坡地,松树 · 前景岩石")
    ap.add_argument("--ignore-ids", default="", help="逗号分隔的区域号，显示时剔除（如误入分组的画布边框区域）")
    args = ap.parse_args()
    ignore_ids = {int(t) for t in args.ignore_ids.replace(" ", "").split(",") if t}

    src = Path(args.src)
    meta = json.loads((src / "layers3.json").read_text(encoding="utf-8"))
    w0, h0 = meta["size"]
    caps = [c.strip() for c in args.captions.split(",")]

    card_w, gap, margin, top = 1040, 66, 96, 150
    card_h = int(round(card_w * h0 / w0))
    canvas_w = 3 * card_w + 2 * gap + 2 * margin
    canvas_h = top + card_h + 340
    canvas = Image.new("RGB", (canvas_w, canvas_h), PAPER)
    draw = ImageDraw.Draw(canvas)
    label_font = ImageFont.truetype(FONT_BOLD, 52)
    title_font = ImageFont.truetype(FONT_BOLD, 58)
    sub_font = ImageFont.truetype(FONT, 32)

    entries = [("far", "远景", caps[0]), ("mid", "中景", caps[1]), ("near", "近景", caps[2])]

    for idx, (name, label, caption) in enumerate(entries):
        x = margin + idx * (card_w + gap)
        y = top
        im = Image.open(src / f"{name}.png").convert("RGBA").resize((card_w, card_h), Image.LANCZOS)
        if name == "far" or ignore_ids:
            ids = [i for i in meta["groups"][name] if i not in ignore_ids]
            im.putalpha(mask_alpha(Path(args.labels), ids).resize((card_w, card_h), Image.LANCZOS))
        alpha = im.getchannel("A")

        draw.rectangle([x + 14, y + 18, x + card_w + 14, y + card_h + 18], fill=(205, 197, 180))
        draw.rectangle([x, y, x + card_w, y + card_h], fill=CARD_BG, outline=LINE, width=3)
        canvas.paste(im, (x, y), im)

        w = draw.textbbox((0, 0), label, font=label_font)[2]
        draw.text((x + (card_w - w) // 2, 56), label, font=label_font, fill=INK)

        cw = draw.textbbox((0, 0), caption, font=sub_font)[2]
        draw.text((x + (card_w - cw) // 2, y + card_h + 16), caption,
                  font=sub_font, fill=(128, 118, 100))

    n, m, f = (int(v) for v in args.shift.split(","))
    draw.text((margin, top + card_h + 88), args.title, font=title_font, fill=INK)
    draw.text((margin + 2, top + card_h + 164),
              f"近 {n} px ｜ 中 {m} px ｜ 远 {f} px ｜ 原画 {w0} × {h0} ｜ 分层依据：墨色区域 + 触地点定序",
              font=sub_font, fill=(120, 110, 94))
    draw.line([(margin, top + card_h + 232), (canvas_w - margin, top + card_h + 232)],
              fill=LINE, width=2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=95)
    print(f"render -> {out}  {canvas.size}")


if __name__ == "__main__":
    main()
