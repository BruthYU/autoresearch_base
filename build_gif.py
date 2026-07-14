#!/usr/bin/env python3
"""Build a GIF timeline from autoresearch contact-map figures."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEFAULT_DURATION_SECONDS = 0.8
DEFAULT_SCALE = 0.5
DEFAULT_OUTPUT = "docs/contact_maps_timeline.gif"

UI_PALETTE_COLORS = [
    (32, 160, 90),
    (12, 95, 52),
    (215, 55, 55),
    (130, 24, 24),
    (218, 218, 218),
    (165, 165, 165),
    (250, 250, 250),
    (255, 255, 255),
    (210, 210, 210),
    (205, 205, 205),
    (80, 80, 80),
    (70, 70, 70),
    (120, 120, 120),
]

try:
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE_LANCZOS = Image.LANCZOS

try:
    DITHER_NONE = Image.Dither.NONE
except AttributeError:
    DITHER_NONE = Image.NONE

try:
    PALETTE_ADAPTIVE = Image.Palette.ADAPTIVE
except AttributeError:
    PALETTE_ADAPTIVE = Image.ADAPTIVE


@dataclass(frozen=True)
class FrameSpec:
    iteration: int
    timestamp: str
    status: str
    image_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a GIF from auto_records/*/figures/contact_maps_*.png in result order."
    )
    parser.add_argument("--results-tsv", type=Path, default=Path("results.tsv"))
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_SECONDS)
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    return parser.parse_args()


def read_frame_specs(results_tsv: Path) -> list[FrameSpec]:
    if not results_tsv.exists():
        raise FileNotFoundError(f"Missing results table: {results_tsv}")

    specs: list[tuple[str, str, Path]] = []
    with results_tsv.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            timestamp = str(row.get("timestamp", "")).strip()
            status = str(row.get("status", "")).strip().upper()
            output_dir = Path(str(row.get("output_dir", "")).strip())
            image_paths = sorted((output_dir / "figures").glob("contact_maps_*.png"))
            if not image_paths:
                print(f"[warn] no contact map for {timestamp}: {output_dir / 'figures'}")
                continue
            specs.append((timestamp, status, image_paths[0]))

    specs.sort(key=lambda spec: spec[0])
    return [
        FrameSpec(iteration=idx, timestamp=timestamp, status=status, image_path=image_path)
        for idx, (timestamp, status, image_path) in enumerate(specs, start=1)
    ]


def load_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def status_style(status: str) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    if status == "KEEP":
        return (32, 160, 90, 235), (12, 95, 52, 255)
    if status == "DISCARD":
        return (215, 55, 55, 235), (130, 24, 24, 255)
    return (120, 120, 120, 235), (70, 70, 70, 255)


def status_short_label(status: str) -> str:
    if status == "KEEP":
        return "K"
    if status == "DISCARD":
        return "D"
    return "?"


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    draw.text((xy[0] - width / 2, xy[1] - height / 2 - bbox[1]), text, font=font, fill=fill)


def draw_status_badge(frame: Image.Image, spec: FrameSpec) -> None:
    draw = ImageDraw.Draw(frame)
    font = load_font(max(28, frame.height // 24))
    status = spec.status or "UNKNOWN"
    label = f"ITER {spec.iteration:02d} {status}"
    fill, outline = status_style(status)

    text_bbox = draw.textbbox((0, 0), label, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    pad_x = max(18, frame.width // 90)
    pad_y = max(12, frame.height // 80)
    margin = max(18, frame.width // 90)

    box_w = text_w + 2 * pad_x
    box_h = text_h + 2 * pad_y
    x1 = frame.width - margin - box_w
    y1 = margin
    x2 = frame.width - margin
    y2 = y1 + box_h
    radius = max(8, box_h // 5)

    draw.rounded_rectangle((x1, y1, x2, y2), radius=radius, fill=fill, outline=outline, width=2)
    draw.text(
        (x1 + pad_x, y1 + pad_y - text_bbox[1]),
        label,
        fill=(255, 255, 255, 255),
        font=font,
    )


def draw_iteration_progress(frame: Image.Image, current: FrameSpec, specs: list[FrameSpec]) -> Image.Image:
    base_height = frame.height
    strip_h = max(140, base_height // 6)
    canvas = Image.new("RGBA", (frame.width, base_height + strip_h), (255, 255, 255, 255))
    canvas.alpha_composite(frame, (0, 0))

    draw = ImageDraw.Draw(canvas)
    strip_top = base_height
    strip_bottom = base_height + strip_h
    draw.rectangle((0, strip_top, frame.width, strip_bottom), fill=(250, 250, 250, 255))
    draw.line((0, strip_top, frame.width, strip_top), fill=(210, 210, 210, 255), width=2)

    n_specs = len(specs)
    margin = max(72, frame.width // 28)
    start_x = margin
    end_x = frame.width - margin
    line_y = strip_top + int(strip_h * 0.42)
    marker_radius = max(13, strip_h // 11)
    current_radius = marker_radius + 4

    font_marker = load_font(max(14, strip_h // 8))
    font_number = load_font(max(12, strip_h // 12))
    font_status = load_font(max(13, strip_h // 13))

    draw.line((start_x, line_y, end_x, line_y), fill=(205, 205, 205, 255), width=4)

    for idx, spec in enumerate(specs):
        if n_specs == 1:
            x = (start_x + end_x) / 2
        else:
            x = start_x + (end_x - start_x) * idx / (n_specs - 1)

        executed = spec.iteration <= current.iteration
        is_current = spec.iteration == current.iteration
        radius = current_radius if is_current else marker_radius

        if executed:
            fill, outline = status_style(spec.status)
            text = status_short_label(spec.status)
            text_fill = (255, 255, 255, 255)
        else:
            fill = (218, 218, 218, 255)
            outline = (165, 165, 165, 255)
            text = ""
            text_fill = (120, 120, 120, 255)

        outline_width = 4 if is_current else 2
        draw.ellipse(
            (x - radius, line_y - radius, x + radius, line_y + radius),
            fill=fill,
            outline=outline,
            width=outline_width,
        )
        if text:
            draw_centered_text(draw, (x, line_y), text, font_marker, text_fill)
        draw_centered_text(draw, (x, strip_top + int(strip_h * 0.66)), f"{spec.iteration:02d}", font_number, (80, 80, 80, 255))
        if executed:
            draw_centered_text(draw, (x, strip_top + int(strip_h * 0.86)), spec.status or "UNKNOWN", font_status, outline)

    return canvas


def annotate_frame(image: Image.Image, spec: FrameSpec, specs: list[FrameSpec]) -> Image.Image:
    frame = image.convert("RGBA")
    draw_status_badge(frame, spec)
    frame = draw_iteration_progress(frame, spec, specs)
    return frame.convert("RGB")


def scale_frame(frame: Image.Image, scale: float) -> Image.Image:
    if scale == 1:
        return frame
    size = (max(1, round(frame.width * scale)), max(1, round(frame.height * scale)))
    return frame.resize(size, RESAMPLE_LANCZOS)


def build_global_palette(frames: list[Image.Image]) -> Image.Image:
    if not frames:
        raise ValueError("Cannot build palette from no frames.")

    frame_w, frame_h = frames[0].size
    swatch_h = max(120, frame_h // 4)
    palette_source = Image.new("RGB", (frame_w, swatch_h + frame_h * len(frames)), (255, 255, 255))

    swatch_w = max(1, frame_w // len(UI_PALETTE_COLORS))
    for idx, color in enumerate(UI_PALETTE_COLORS):
        x1 = idx * swatch_w
        x2 = frame_w if idx == len(UI_PALETTE_COLORS) - 1 else (idx + 1) * swatch_w
        ImageDraw.Draw(palette_source).rectangle((x1, 0, x2, swatch_h), fill=color)

    for idx, frame in enumerate(frames):
        palette_source.paste(frame, (0, swatch_h + frame_h * idx))

    palette = palette_source.convert("P", palette=PALETTE_ADAPTIVE, colors=256, dither=DITHER_NONE)
    raw_palette = palette.getpalette()
    for idx, color in enumerate(UI_PALETTE_COLORS):
        raw_palette[idx * 3 : idx * 3 + 3] = list(color)
    palette.putpalette(raw_palette)
    return palette


def prepare_gif_frames(frames: list[Image.Image]) -> list[Image.Image]:
    palette = build_global_palette(frames)
    return [frame.quantize(palette=palette, dither=DITHER_NONE) for frame in frames]


def build_gif(specs: list[FrameSpec], output_path: Path, duration_seconds: float, scale: float) -> None:
    if not specs:
        raise ValueError("No contact-map frames found.")
    if duration_seconds <= 0:
        raise ValueError("--duration must be positive.")
    if scale <= 0:
        raise ValueError("--scale must be positive.")

    frames = []
    for spec in specs:
        with Image.open(spec.image_path) as image:
            frames.append(scale_frame(annotate_frame(image, spec, specs), scale))

    frames = prepare_gif_frames(frames)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(duration_seconds * 1000),
        loop=0,
        optimize=True,
        disposal=2,
    )


def main() -> None:
    args = parse_args()
    specs = read_frame_specs(args.results_tsv)
    build_gif(specs, args.output, args.duration, args.scale)
    print(f"Saved {args.output} with {len(specs)} frames at {args.duration:.2f}s/frame, scale={args.scale:.2f}")


if __name__ == "__main__":
    main()
