"""
Color palette for figures.
THESIS_MODE = True for white-background (PDF submission for Canvas).
THESIS_MODE = False for dark-background (poster / presentation figures).
"""

THESIS_MODE = True

if THESIS_MODE:
    BG        = "#ffffff"
    TEXT      = "#333333"
    EDGE      = "#333333"
    GRID_CLR  = "#cccccc"
    GRID_A    = 0.25
    AMBER     = "#d48f00"
    BLUE_UNI  = "#5a7fa8"
    C_STR     = "#c4513a"
    C_WW      = "#228577"
    C_BR      = "#d48f00"
    C_REAL    = "#c4513a"
    C_SURR    = "#5a7fa8"
    NODE_TXT  = "#ffffff"
    SIZE_CLR  = {2: "#c4513a", 3: "#d48f00", 4: "#228577", 5: "#4a90a8"}
    CMAP_HEAT = ["#f5f5f5", "#c8a050", "#c46000"]
else:
    BG        = "#1a2744"
    TEXT      = "#e6edf3"
    EDGE      = "white"
    GRID_CLR  = "#e6edf3"
    GRID_A    = 0.15
    AMBER     = "#f0a500"
    BLUE_UNI  = "#88a0c8"
    C_STR     = "#e76f51"
    C_WW      = "#2a9d8f"
    C_BR      = "#f0a500"
    C_REAL    = "#e76f51"
    C_SURR    = "#88a0c8"
    NODE_TXT  = "#0f1a33"
    SIZE_CLR  = {2: "#e76f51", 3: "#f0a500", 4: "#2a9d8f", 5: "#a8dadc"}
    CMAP_HEAT = ["#23304d", "#506080", "#f0a500"]

FAMILY_COLOR = {"strings": C_STR, "woodwinds": C_WW, "brass": C_BR}


FS_TITLE   = 22
FS_LABEL   = 19
FS_TICK    = 17
FS_LEGEND  = 16
FS_ANNOT   = 15
FS_NODE    = 15   # text inside network nodes
FS_NODELBL = 15   # full instrument names outside nodes
