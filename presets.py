CHAR_RAMPS = {
    "classic": " .:-=+*#%@",
    "dense": " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "blocks": " \u2591\u2592\u2593\u2588",
    "minimal": " .oO@",
}

# Color themes map name -> (bg_bgr, fg_rgb)
COLOR_THEMES = {
    "mono": ((5, 5, 5), (240, 240, 240)),
    "emerald": ((6, 14, 8), (110, 245, 165)),
    "amber": ((6, 10, 18), (255, 195, 90)),
    "ice": ((16, 10, 6), (175, 230, 255)),
    "matrix": ((2, 10, 2), (40, 255, 95)),
    "rose": ((12, 6, 14), (255, 165, 205)),
}


def get_char_ramp(name):
    """Returns a named ASCII character ramp or raises KeyError if unknown."""
    if name not in CHAR_RAMPS:
        raise KeyError(f"Unknown char ramp '{name}'. Available: {', '.join(sorted(CHAR_RAMPS))}")
    return CHAR_RAMPS[name]


def get_color_theme(name):
    """Returns (bg_bgr, fg_rgb) tuple for a named color theme."""
    if name not in COLOR_THEMES:
        raise KeyError(f"Unknown color theme '{name}'. Available: {', '.join(sorted(COLOR_THEMES))}")
    return COLOR_THEMES[name]


CANVAS_PRESETS = {
    "reels": (1080, 1920),
    "square": (1080, 1080),
    "landscape": (1920, 1080),
    "portrait_hd": (720, 1280),
    "wide_4k": (3840, 2160),
}


def get_canvas_preset(name):
    """Returns (width, height) tuple for a named video canvas preset."""
    if name not in CANVAS_PRESETS:
        raise KeyError(f"Unknown canvas preset '{name}'. Available: {', '.join(sorted(CANVAS_PRESETS))}")
    return CANVAS_PRESETS[name]


def list_presets():
    """Returns sorted names for character ramps, color themes, and canvas presets."""
    return {
        "ramps": sorted(CHAR_RAMPS),
        "themes": sorted(COLOR_THEMES),
        "canvases": sorted(CANVAS_PRESETS),
    }
