#!/usr/bin/env python3
"""Generate crisp multi-resolution Windows `.ico`, `.png`, and `.svg` icons for all editions.

Editions:
  - `audio8_vc`     (Full / Unified): Obsidian-indigo tile, cyan -> azure -> violet-magenta "8"
  - `audio8_speech` (AI Speech Output): Deep sapphire tile, electric cyan -> sky -> emerald "8"
  - `audio8_rvc`    (Real-Time VC): Midnight plum tile, neon orchid -> violet -> rose-magenta "8"

Uses only the Python standard library (`math`, `struct`, `zlib`) so it runs cleanly in any
CI or local build environment without Pillow or Inkscape installed.
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import NamedTuple

ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)

RGB = tuple[float, float, float]


class IconPalette(NamedTuple):
    name: str
    svg_bg_0: str
    svg_bg_1: str
    svg_bg_2: str
    svg_glow_a: str
    svg_glow_b: str
    svg_rim_0: str
    svg_rim_1: str
    svg_rim_2: str
    svg_eight_0: str
    svg_eight_1: str
    svg_eight_2: str
    svg_left_0: str
    svg_left_1: str
    svg_right_0: str
    svg_right_1: str
    svg_dot_top: str
    svg_dot_bot: str
    bg_0: RGB
    bg_1: RGB
    bg_2: RGB
    glow_a: RGB
    glow_b: RGB
    rim_0: RGB
    rim_1: RGB
    rim_2: RGB
    eight_0: RGB
    eight_1: RGB
    eight_2: RGB
    left_0: RGB
    left_1: RGB
    right_0: RGB
    right_1: RGB
    dot_top: RGB
    dot_bot: RGB


PALETTES: dict[str, IconPalette] = {
    "audio8_vc": IconPalette(
        name="audio8_vc",
        svg_bg_0="#111a33",
        svg_bg_1="#182246",
        svg_bg_2="#261746",
        svg_glow_a="#38e8ff",
        svg_glow_b="#e056fd",
        svg_rim_0="#8ae8ff",
        svg_rim_1="#6b8cff",
        svg_rim_2="#f08cff",
        svg_eight_0="#4df5ff",
        svg_eight_1="#5c8dff",
        svg_eight_2="#ee6bff",
        svg_left_0="#88fbff",
        svg_left_1="#36c2ff",
        svg_right_0="#f794ff",
        svg_right_1="#a855f7",
        svg_dot_top="#d8fbff",
        svg_dot_bot="#ffd9ff",
        bg_0=(17.0, 26.0, 51.0),
        bg_1=(24.0, 34.0, 70.0),
        bg_2=(38.0, 23.0, 70.0),
        glow_a=(56.0, 232.0, 255.0),
        glow_b=(224.0, 86.0, 253.0),
        rim_0=(138.0, 232.0, 255.0),
        rim_1=(107.0, 140.0, 255.0),
        rim_2=(240.0, 140.0, 255.0),
        eight_0=(77.0, 245.0, 255.0),
        eight_1=(92.0, 141.0, 255.0),
        eight_2=(238.0, 107.0, 255.0),
        left_0=(136.0, 251.0, 255.0),
        left_1=(54.0, 194.0, 255.0),
        right_0=(247.0, 148.0, 255.0),
        right_1=(168.0, 85.0, 247.0),
        dot_top=(216.0, 251.0, 255.0),
        dot_bot=(255.0, 217.0, 255.0),
    ),
    "audio8_speech": IconPalette(
        name="audio8_speech",
        svg_bg_0="#0b1b36",
        svg_bg_1="#112b52",
        svg_bg_2="#0e3a4a",
        svg_glow_a="#38e8ff",
        svg_glow_b="#2ee6a6",
        svg_rim_0="#8cf5ff",
        svg_rim_1="#4aa8ff",
        svg_rim_2="#5cf2bd",
        svg_eight_0="#59f3ff",
        svg_eight_1="#3b9eff",
        svg_eight_2="#36e8a6",
        svg_left_0="#8ff9ff",
        svg_left_1="#38bdf8",
        svg_right_0="#74ffd0",
        svg_right_1="#10b981",
        svg_dot_top="#e0fcff",
        svg_dot_bot="#d8ffef",
        bg_0=(11.0, 27.0, 54.0),
        bg_1=(17.0, 43.0, 82.0),
        bg_2=(14.0, 58.0, 74.0),
        glow_a=(56.0, 232.0, 255.0),
        glow_b=(46.0, 230.0, 166.0),
        rim_0=(140.0, 245.0, 255.0),
        rim_1=(74.0, 168.0, 255.0),
        rim_2=(92.0, 242.0, 189.0),
        eight_0=(89.0, 243.0, 255.0),
        eight_1=(59.0, 158.0, 255.0),
        eight_2=(54.0, 232.0, 166.0),
        left_0=(143.0, 249.0, 255.0),
        left_1=(56.0, 189.0, 248.0),
        right_0=(116.0, 255.0, 208.0),
        right_1=(16.0, 185.0, 129.0),
        dot_top=(224.0, 252.0, 255.0),
        dot_bot=(216.0, 255.0, 239.0),
    ),
    "audio8_rvc": IconPalette(
        name="audio8_rvc",
        svg_bg_0="#1a0f30",
        svg_bg_1="#2a1447",
        svg_bg_2="#3c1342",
        svg_glow_a="#a855f7",
        svg_glow_b="#ff4fa3",
        svg_rim_0="#d8a8ff",
        svg_rim_1="#b96cff",
        svg_rim_2="#ff87c2",
        svg_eight_0="#c084fc",
        svg_eight_1="#e056fd",
        svg_eight_2="#ff5c93",
        svg_left_0="#d8b4fe",
        svg_left_1="#9333ea",
        svg_right_0="#ff99cc",
        svg_right_1="#ec4899",
        svg_dot_top="#f3e8ff",
        svg_dot_bot="#ffe0ee",
        bg_0=(26.0, 15.0, 48.0),
        bg_1=(42.0, 20.0, 71.0),
        bg_2=(60.0, 19.0, 66.0),
        glow_a=(168.0, 85.0, 247.0),
        glow_b=(255.0, 79.0, 163.0),
        rim_0=(216.0, 168.0, 255.0),
        rim_1=(185.0, 108.0, 255.0),
        rim_2=(255.0, 135.0, 194.0),
        eight_0=(192.0, 132.0, 252.0),
        eight_1=(224.0, 86.0, 253.0),
        eight_2=(255.0, 92.0, 147.0),
        left_0=(216.0, 180.0, 254.0),
        left_1=(147.0, 51.0, 234.0),
        right_0=(255.0, 153.0, 204.0),
        right_1=(236.0, 72.0, 153.0),
        dot_top=(243.0, 232.0, 255.0),
        dot_bot=(255.0, 224.0, 238.0),
    ),
}


def render_svg(palette: IconPalette) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">
  <defs>
    <linearGradient id="bgGrad" x1="12%" y1="8%" x2="88%" y2="92%">
      <stop offset="0%" stop-color="{palette.svg_bg_0}"/>
      <stop offset="52%" stop-color="{palette.svg_bg_1}"/>
      <stop offset="100%" stop-color="{palette.svg_bg_2}"/>
    </linearGradient>
    <radialGradient id="glowA" cx="26%" cy="24%" r="58%">
      <stop offset="0%" stop-color="{palette.svg_glow_a}" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="{palette.svg_glow_a}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowB" cx="76%" cy="78%" r="58%">
      <stop offset="0%" stop-color="{palette.svg_glow_b}" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="{palette.svg_glow_b}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="rimGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{palette.svg_rim_0}" stop-opacity="0.55"/>
      <stop offset="50%" stop-color="{palette.svg_rim_1}" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="{palette.svg_rim_2}" stop-opacity="0.45"/>
    </linearGradient>
    <linearGradient id="eightGrad" x1="18%" y1="12%" x2="84%" y2="88%">
      <stop offset="0%" stop-color="{palette.svg_eight_0}"/>
      <stop offset="46%" stop-color="{palette.svg_eight_1}"/>
      <stop offset="100%" stop-color="{palette.svg_eight_2}"/>
    </linearGradient>
    <linearGradient id="leftWaveGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{palette.svg_left_0}"/>
      <stop offset="100%" stop-color="{palette.svg_left_1}"/>
    </linearGradient>
    <linearGradient id="rightWaveGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="{palette.svg_right_0}"/>
      <stop offset="100%" stop-color="{palette.svg_right_1}"/>
    </linearGradient>
    <filter id="softShadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="5" stdDeviation="6" flood-color="#050814" flood-opacity="0.55"/>
    </filter>
  </defs>

  <rect x="14" y="14" width="228" height="228" rx="54" fill="url(#bgGrad)"/>
  <rect x="14" y="14" width="228" height="228" rx="54" fill="url(#glowA)"/>
  <rect x="14" y="14" width="228" height="228" rx="54" fill="url(#glowB)"/>
  <rect x="16.5" y="16.5" width="223" height="223" rx="51.5" fill="none" stroke="url(#rimGrad)" stroke-width="3"/>

  <g filter="url(#softShadow)">
    <rect x="37" y="110" width="13" height="36" rx="6.5" fill="url(#leftWaveGrad)" opacity="0.88"/>
    <rect x="57" y="92" width="14" height="72" rx="7" fill="url(#leftWaveGrad)"/>

    <rect x="185" y="92" width="14" height="72" rx="7" fill="url(#rightWaveGrad)"/>
    <rect x="206" y="110" width="13" height="36" rx="6.5" fill="url(#rightWaveGrad)" opacity="0.88"/>

    <path
      fill-rule="evenodd"
      fill="url(#eightGrad)"
      d="M 128 54
         A 37 37 0 1 0 128 128
         A 37 37 0 1 0 128 54 Z
         M 128 73.5
         A 17.5 17.5 0 1 1 128 108.5
         A 17.5 17.5 0 1 1 128 73.5 Z"
    />
    <path
      fill-rule="evenodd"
      fill="url(#eightGrad)"
      d="M 128 117
         A 43 43 0 1 0 128 203
         A 43 43 0 1 0 128 117 Z
         M 128 138
         A 22 22 0 1 1 128 182
         A 22 22 0 1 1 128 138 Z"
    />
    <circle cx="128" cy="91" r="6" fill="{palette.svg_dot_top}" opacity="0.92"/>
    <circle cx="128" cy="160" r="7.5" fill="{palette.svg_dot_bot}" opacity="0.92"/>
  </g>
</svg>
"""


def _clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _clamp01(val: float) -> float:
    return 0.0 if val <= 0.0 else (1.0 if val >= 1.0 else val)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_rgb(c1: RGB, c2: RGB, t: float) -> RGB:
    t = _clamp01(t)
    return (
        _lerp(c1[0], c2[0], t),
        _lerp(c1[1], c2[1], t),
        _lerp(c1[2], c2[2], t),
    )


def _blend_over(
    dst: tuple[float, float, float, float],
    src: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    sr, sg, sb, sa = src
    dr, dg, db, da = dst
    out_a = sa + da * (1.0 - sa)
    if out_a <= 1e-6:
        return (0.0, 0.0, 0.0, 0.0)
    inv = 1.0 - sa
    return (
        (sr * sa + dr * da * inv) / out_a,
        (sg * sa + dg * da * inv) / out_a,
        (sb * sa + db * da * inv) / out_a,
        out_a,
    )


def _sdf_rounded_box(px: float, py: float, bx: float, by: float, r: float) -> float:
    qx = abs(px) - bx + r
    qy = abs(py) - by + r
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r


def _sdf_ring(px: float, py: float, cx: float, cy: float, r_outer: float, r_inner: float) -> float:
    d = math.hypot(px - cx, py - cy)
    return max(d - r_outer, r_inner - d)


def _sdf_circle(px: float, py: float, cx: float, cy: float, r: float) -> float:
    return math.hypot(px - cx, py - cy) - r


def _sample_icon(
    nx: float,
    ny: float,
    aa: float,
    palette: IconPalette,
) -> tuple[float, float, float, float]:
    d_tile = _sdf_rounded_box(nx, ny, 0.890625, 0.890625, 0.421875)
    tile_alpha = _clamp01(0.5 - d_tile / aa)
    if tile_alpha <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    t_bg = _clamp01((nx * 0.76 + ny * 0.84 + 1.6) / 3.2)
    if t_bg < 0.52:
        bg_r, bg_g, bg_b = _lerp_rgb(palette.bg_0, palette.bg_1, t_bg / 0.52)
    else:
        bg_r, bg_g, bg_b = _lerp_rgb(palette.bg_1, palette.bg_2, (t_bg - 0.52) / 0.48)

    d_a = math.hypot(nx + 0.48, ny + 0.52)
    g_a = _clamp01(1.0 - d_a / 1.18) ** 2 * 0.34
    d_b = math.hypot(nx - 0.52, ny - 0.56)
    g_b = _clamp01(1.0 - d_b / 1.18) ** 2 * 0.34

    pixel = (bg_r, bg_g, bg_b, tile_alpha)
    if g_a > 0.001:
        pixel = _blend_over(pixel, (*palette.glow_a, g_a * tile_alpha))
    if g_b > 0.001:
        pixel = _blend_over(pixel, (*palette.glow_b, g_b * tile_alpha))

    rim_dist = abs(d_tile + 0.024) - 0.012
    rim_alpha = _clamp01(0.5 - rim_dist / aa) * tile_alpha
    if rim_alpha > 0.001:
        t_rim = _clamp01((nx + ny + 2.0) * 0.25)
        if t_rim < 0.5:
            rr, rg, rb = _lerp_rgb(palette.rim_0, palette.rim_1, t_rim * 2.0)
            ra = _lerp(0.55, 0.20, t_rim * 2.0)
        else:
            rr, rg, rb = _lerp_rgb(palette.rim_1, palette.rim_2, (t_rim - 0.5) * 2.0)
            ra = _lerp(0.20, 0.46, (t_rim - 0.5) * 2.0)
        pixel = _blend_over(pixel, (rr, rg, rb, rim_alpha * ra))

    def _emblem_sdf(x: float, y: float) -> tuple[float, float, float, float]:
        d_top = _sdf_ring(x, y, 0.0, -0.2890625, 0.2890625, 0.13671875)
        d_bot = _sdf_ring(x, y, 0.0, 0.25, 0.3359375, 0.171875)
        d_eight = min(d_top, d_bot)

        d_l1 = _sdf_rounded_box(x + 0.66015625, y, 0.05078125, 0.140625, 0.05078125)
        d_l2 = _sdf_rounded_box(x + 0.50, y, 0.0546875, 0.28125, 0.0546875)
        d_left = min(d_l1, d_l2)

        d_r1 = _sdf_rounded_box(x - 0.50, y, 0.0546875, 0.28125, 0.0546875)
        d_r2 = _sdf_rounded_box(x - 0.66015625, y, 0.05078125, 0.140625, 0.05078125)
        d_right = min(d_r1, d_r2)
        return d_eight, d_left, d_right, min(d_eight, d_left, d_right)

    _, _, _, d_sh = _emblem_sdf(nx, ny - 0.038)
    if d_sh < 0.10:
        sh_alpha = _clamp01(1.0 - max(0.0, d_sh) / 0.095) ** 2 * 0.48 * tile_alpha
        if sh_alpha > 0.001:
            pixel = _blend_over(pixel, (5.0, 8.0, 20.0, sh_alpha))

    d_eight, d_left, d_right, _ = _emblem_sdf(nx, ny)

    if 0.0 < d_eight < 0.11:
        halo = _clamp01(1.0 - d_eight / 0.11) ** 2 * 0.20 * tile_alpha
        t_h = _clamp01((nx * 0.66 + ny * 0.76 + 1.0) * 0.5)
        hr, hg, hb = _lerp_rgb(palette.eight_0, palette.eight_2, t_h)
        pixel = _blend_over(pixel, (hr, hg, hb, halo))

    a_left = _clamp01(0.5 - d_left / aa)
    if a_left > 0.001:
        ty = _clamp01((ny + 0.30) / 0.60)
        lr, lg, lb = _lerp_rgb(palette.left_0, palette.left_1, ty)
        outer_fade = 0.88 if nx < -0.58 else 1.0
        pixel = _blend_over(pixel, (lr, lg, lb, a_left * outer_fade))

    a_right = _clamp01(0.5 - d_right / aa)
    if a_right > 0.001:
        ty = _clamp01((ny + 0.30) / 0.60)
        rr, rg, rb = _lerp_rgb(palette.right_0, palette.right_1, ty)
        outer_fade = 0.88 if nx > 0.58 else 1.0
        pixel = _blend_over(pixel, (rr, rg, rb, a_right * outer_fade))

    a_eight = _clamp01(0.5 - d_eight / aa)
    if a_eight > 0.001:
        t8 = _clamp01((nx * 0.66 + ny * 0.76 + 0.86) / 1.72)
        if t8 < 0.46:
            er, eg, eb = _lerp_rgb(palette.eight_0, palette.eight_1, t8 / 0.46)
        else:
            er, eg, eb = _lerp_rgb(palette.eight_1, palette.eight_2, (t8 - 0.46) / 0.54)
        sheen = _clamp01(1.0 - abs(d_eight + 0.032) / 0.045) * _clamp01(0.65 - ny * 0.45) * 0.22
        er = _lerp(er, 255.0, sheen)
        eg = _lerp(eg, 255.0, sheen)
        eb = _lerp(eb, 255.0, sheen)
        pixel = _blend_over(pixel, (er, eg, eb, a_eight))

    d_dot_top = _sdf_circle(nx, ny, 0.0, -0.2890625, 0.046875)
    a_dot_top = _clamp01(0.5 - d_dot_top / aa) * 0.92
    if a_dot_top > 0.001:
        pixel = _blend_over(pixel, (*palette.dot_top, a_dot_top))

    d_dot_bot = _sdf_circle(nx, ny, 0.0, 0.25, 0.05859375)
    a_dot_bot = _clamp01(0.5 - d_dot_bot / aa) * 0.92
    if a_dot_bot > 0.001:
        pixel = _blend_over(pixel, (*palette.dot_bot, a_dot_bot))

    return pixel


def _render_rgba(size: int, palette: IconPalette) -> bytes:
    out = bytearray(size * size * 4)
    ss = 3 if size <= 64 else 2
    aa = 2.0 / (size * ss)
    inv_n = 1.0 / (ss * ss)
    sub_offsets = tuple((k + 0.5) / ss for k in range(ss))

    idx = 0
    for y in range(size):
        for x in range(size):
            acc_r = acc_g = acc_b = acc_a = 0.0
            for oy in sub_offsets:
                ny = (2.0 * (y + oy) / size) - 1.0
                for ox in sub_offsets:
                    nx = (2.0 * (x + ox) / size) - 1.0
                    r, g, b, a = _sample_icon(nx, ny, aa, palette)
                    acc_r += r * a
                    acc_g += g * a
                    acc_b += b * a
                    acc_a += a
            avg_a = acc_a * inv_n
            if avg_a > 1e-6:
                out[idx] = _clamp_u8(acc_r / acc_a)
                out[idx + 1] = _clamp_u8(acc_g / acc_a)
                out[idx + 2] = _clamp_u8(acc_b / acc_a)
                out[idx + 3] = _clamp_u8(avg_a * 255.0)
            idx += 4

    return bytes(out)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png(size: int, rgba: bytes) -> bytes:
    raw = bytearray()
    stride = size * 4
    for y in range(size):
        raw.append(0)
        raw.extend(rgba[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _encode_ico_dib(size: int, rgba: bytes) -> bytes:
    xor_bytes = bytearray(size * size * 4)
    stride = size * 4
    for y in range(size):
        src_row = (size - 1 - y) * stride
        dst_row = y * stride
        for x in range(size):
            si = src_row + x * 4
            di = dst_row + x * 4
            xor_bytes[di] = rgba[si + 2]
            xor_bytes[di + 1] = rgba[si + 1]
            xor_bytes[di + 2] = rgba[si]
            xor_bytes[di + 3] = rgba[si + 3]

    and_row_bytes = ((size + 31) // 32) * 4
    and_bytes = bytearray(and_row_bytes * size)
    for y in range(size):
        src_row = (size - 1 - y) * stride
        for x in range(size):
            if rgba[src_row + x * 4 + 3] < 16:
                and_bytes[y * and_row_bytes + (x // 8)] |= 0x80 >> (x % 8)

    header = struct.pack(
        "<IIIHHIIIIII",
        40,
        size,
        size * 2,
        1,
        32,
        0,
        len(xor_bytes) + len(and_bytes),
        0,
        0,
        0,
        0,
    )
    return header + bytes(xor_bytes) + bytes(and_bytes)


def _write_icon_set(
    output_dir: Path,
    palette: IconPalette,
    *,
    static_dir: Path | None = None,
    static_suffix: str = "",
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ico_path = output_dir / f"{palette.name}.ico"
    png_path = output_dir / f"{palette.name}.png"
    svg_path = output_dir / f"{palette.name}.svg"

    entries: list[tuple[int, bytes]] = []
    png_256 = b""
    for size in ICO_SIZES:
        rgba = _render_rgba(size, palette)
        if size == 256:
            png_256 = encode_png(size, rgba)
            entries.append((size, png_256))
        else:
            entries.append((size, _encode_ico_dib(size, rgba)))

    svg_text = render_svg(palette).strip() + "\n"
    png_path.write_bytes(png_256)
    svg_path.write_text(svg_text, encoding="utf-8")

    count = len(entries)
    ico_header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + count * 16
    dir_entries = bytearray()
    payloads = bytearray()
    for size, data in entries:
        dim = 0 if size >= 256 else size
        dir_entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        payloads.extend(data)
        offset += len(data)

    ico_bytes = ico_header + bytes(dir_entries) + bytes(payloads)
    ico_path.write_bytes(ico_bytes)

    if static_dir is not None:
        static_dir.mkdir(parents=True, exist_ok=True)
        (static_dir / f"favicon{static_suffix}.ico").write_bytes(ico_bytes)
        (static_dir / f"icon{static_suffix}.png").write_bytes(png_256)
        (static_dir / f"icon{static_suffix}.svg").write_text(svg_text, encoding="utf-8")

    return ico_path, png_path, svg_path


def generate_icons(output_dir: Path, *, static_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate icon sets for `audio8_vc`, `audio8_speech`, and `audio8_rvc`."""
    vc_ico, vc_png, _ = _write_icon_set(
        output_dir, PALETTES["audio8_vc"], static_dir=static_dir, static_suffix=""
    )
    _write_icon_set(
        output_dir, PALETTES["audio8_speech"], static_dir=static_dir, static_suffix="_speech"
    )
    _write_icon_set(
        output_dir, PALETTES["audio8_rvc"], static_dir=static_dir, static_suffix="_rvc"
    )
    return vc_ico, vc_png


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    out_dir = script_dir / "assets"
    static_dir = repo_root / "src" / "a8vc" / "server" / "static"
    generate_icons(out_dir, static_dir=static_dir)
    for name in ("audio8_vc", "audio8_speech", "audio8_rvc"):
        ico_p = out_dir / f"{name}.ico"
        png_p = out_dir / f"{name}.png"
        svg_p = out_dir / f"{name}.svg"
        print(
            f"Generated {name}: .ico={ico_p.stat().st_size}B "
            f".png={png_p.stat().st_size}B .svg={svg_p.stat().st_size}B"
        )
    print(f"Synced WebUI icons to {static_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
