"""Read and copy the game's autosave files (saves/<CLASS>.autosave)."""
import base64
import json
import os
import shutil


def save_path(game_dir, player_class):
    return os.path.join(game_dir, "saves", "%s.autosave" % player_class)


def decode(path):
    """Autosaves are base64 of the JSON XOR-ed with the string 'key' (plain JSON also accepted)."""
    with open(path, "rb") as f:
        raw = f.read().strip()
    if raw[:1] == b"{":
        return json.loads(raw)
    data = base64.b64decode(raw)
    key = b"key"
    return json.loads(bytes(b ^ key[i % len(key)] for i, b in enumerate(data)).decode("utf-8"))


def floor_of(path):
    try:
        return decode(path).get("floor_num")
    except (OSError, ValueError):
        return None


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
