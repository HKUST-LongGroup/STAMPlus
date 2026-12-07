"""Visual-token budgets of the training images, shared by the collator and the token-cost estimate.

Qwen2-VL resizes an image to H x W, both multiples of 28 (patch 14 x merge 2), with min_pixels <= H * W <= max_pixels.
After the 2 x 2 merge the LLM sees (H / 28) x (W / 28) visual tokens, which is also the number of <|mask|> tokens
inserted after each <|seg|>. Natural images use 1024-1280 tokens, remote-sensing images 2560-3200.
"""
import math

from PIL import Image

IMAGE_FACTOR = 28   # patch size 14 x spatial merge 2: one LLM visual token covers 28 x 28 pixels

NORMAL_MIN_PIXELS = 1024 * IMAGE_FACTOR * IMAGE_FACTOR
NORMAL_MAX_PIXELS = 1280 * IMAGE_FACTOR * IMAGE_FACTOR
RS_MIN_PIXELS = 2560 * IMAGE_FACTOR * IMAGE_FACTOR
RS_MAX_PIXELS = 3200 * IMAGE_FACTOR * IMAGE_FACTOR


def budget_for(is_rs):
    """-> (min_pixels, max_pixels)."""
    return (RS_MIN_PIXELS, RS_MAX_PIXELS) if is_rs else (NORMAL_MIN_PIXELS, NORMAL_MAX_PIXELS)


def smart_resize_dims(h, w, min_pixels, max_pixels, factor=IMAGE_FACTOR):
    """smart_resize of the Qwen2-VL image processor -> (h_bar, w_bar).

    Images that are too small or have an aspect ratio above 200 are returned unchanged and left to the processor.
    """
    if h < factor or w < factor:
        return h, w
    if max(h, w) / max(1, min(h, w)) > 200:
        return h, w
    h_bar = round(h / factor) * factor
    w_bar = round(w / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = math.floor(h / beta / factor) * factor
        w_bar = math.floor(w / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return max(factor, h_bar), max(factor, w_bar)


def merged_vision_tokens(h, w, is_rs, factor=IMAGE_FACTOR):
    """LLM visual tokens of an (h, w) image resized to its budget (= <|mask|> tokens per <|seg|>)."""
    mn, mx = budget_for(is_rs)
    h_bar, w_bar = smart_resize_dims(h, w, mn, mx, factor)
    return (h_bar // factor) * (w_bar // factor)


def resize_image_to_budget(img, is_rs, factor=IMAGE_FACTOR):
    """Resizes a PIL image to the budget of its type (collator)."""
    mn, mx = budget_for(is_rs)
    w, h = img.size
    h_bar, w_bar = smart_resize_dims(h, w, mn, mx, factor)
    if (w_bar, h_bar) != (w, h):
        img = img.resize((w_bar, h_bar), Image.BICUBIC)
    return img
