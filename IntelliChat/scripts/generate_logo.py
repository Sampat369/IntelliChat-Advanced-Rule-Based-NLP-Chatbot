"""Generate a crisp geometric brand mark (assets/logo.png) for IntelliChat using Pillow."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

OUT_PATH = Path(__file__).resolve().parent.parent / "assets" / "logo.png"


def generate_logo(size: int = 512) -> Path:
    """Draw a modern rounded-square chat-bubble + connected NLP-node emblem."""
    # Supersample 2x for clean anti-aliased curves.
    scale = 2
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Smooth diagonal gradient background inside a rounded square.
    bg = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    bg_draw = ImageDraw.Draw(bg)
    top_left = (15, 23, 42)      # deep slate
    mid = (14, 116, 144)         # teal cyan
    bottom_right = (56, 189, 248) # bright sky

    for y in range(s):
        t = y / (s - 1)
        if t < 0.55:
            u = t / 0.55
            r = int(top_left[0] * (1 - u) + mid[0] * u)
            g = int(top_left[1] * (1 - u) + mid[1] * u)
            b = int(top_left[2] * (1 - u) + mid[2] * u)
        else:
            u = (t - 0.55) / 0.45
            r = int(mid[0] * (1 - u) + bottom_right[0] * u)
            g = int(mid[1] * (1 - u) + bottom_right[1] * u)
            b = int(mid[2] * (1 - u) + bottom_right[2] * u)
        bg_draw.line([(0, y), (s, y)], fill=(r, g, b, 255))

    mask = Image.new("L", (s, s), 0)
    mask_draw = ImageDraw.Draw(mask)
    pad = int(s * 0.04)
    radius = int(s * 0.24)
    mask_draw.rounded_rectangle([pad, pad, s - pad, s - pad], radius=radius, fill=255)
    img.paste(bg, (0, 0), mask)

    # Subtle inner border highlight.
    draw.rounded_rectangle(
        [pad + 6, pad + 6, s - pad - 6, s - pad - 6],
        radius=radius - 6,
        outline=(255, 255, 255, 70),
        width=6,
    )

    # Crisp white speech bubble body.
    bx0, by0, bx1, by1 = int(s * 0.19), int(s * 0.22), int(s * 0.81), int(s * 0.68)
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=int(s * 0.11), fill=(255, 255, 255, 245))
    # Speech bubble tail.
    tail = [
        (int(s * 0.31), by1 - int(s * 0.03)),
        (int(s * 0.25), int(s * 0.80)),
        (int(s * 0.45), by1 - int(s * 0.01)),
    ]
    draw.polygon(tail, fill=(255, 255, 255, 245))

    # Inside bubble: tiny NLP graph (3 connected nodes symbolizing Trie / BK-Tree / intents).
    n1 = (int(s * 0.36), int(s * 0.47))
    n2 = (int(s * 0.50), int(s * 0.38))
    n3 = (int(s * 0.64), int(s * 0.47))
    n4 = (int(s * 0.50), int(s * 0.55))

    line_col = (14, 116, 144, 230)
    draw.line([n1, n2], fill=line_col, width=18)
    draw.line([n2, n3], fill=line_col, width=18)
    draw.line([n1, n4], fill=line_col, width=18)
    draw.line([n4, n3], fill=line_col, width=18)
    draw.line([n2, n4], fill=(56, 189, 248, 200), width=12)

    node_r = int(s * 0.048)
    node_colors = [
        (15, 23, 42, 255),
        (14, 116, 144, 255),
        (2, 132, 199, 255),
        (15, 23, 42, 255),
    ]
    for (cx, cy), col in zip((n1, n2, n3, n4), node_colors):
        draw.ellipse([cx - node_r, cy - node_r, cx + node_r, cy + node_r], fill=col)
        inner_r = int(node_r * 0.40)
        draw.ellipse([cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r], fill=(224, 242, 254, 255))

    final = img.resize((size, size), resample=Image.Resampling.LANCZOS)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    final.save(OUT_PATH, format="PNG")
    return OUT_PATH


if __name__ == "__main__":
    path = generate_logo()
    print(f"Generated logo at: {path}")
