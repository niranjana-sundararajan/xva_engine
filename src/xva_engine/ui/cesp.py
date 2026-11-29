"""
CESP (Coding Event Sound Pack) integration for XVA Engine.

Supports the open CESP standard — any compatible sound pack (peon, glados,
battlecruiser, …) can be dropped in and will play audio on engine lifecycle
events without any code changes.

Storage layout:
  ~/.xva_engine/packs/<pack_name>/openpeon.json
  ~/.xva_engine/packs/<pack_name>/sounds/*.wav
  ~/.xva_engine/cesp_config.json

Quick install the OG peon pack:
  python -m xva_engine.ui.cesp install peon
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
import urllib.request
import tarfile
import shutil
import tempfile
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REGISTRY_URL = "https://peonping.github.io/registry/index.json"
PACKS_DIR = Path.home() / ".xva_engine" / "packs"
CONFIG_PATH = Path.home() / ".xva_engine" / "cesp_config.json"

CORE_CATEGORIES = [
    "session.start",
    "task.acknowledge",
    "task.complete",
    "task.error",
    "input.required",
    "resource.limit",
]


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _default_config() -> dict:
    return {
        "active_pack": None,
        "volume": 0.5,
        "muted": False,
        "category_enabled": {c: True for c in CORE_CATEGORIES},
    }


def load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            # Backfill any missing keys
            default = _default_config()
            for k, v in default.items():
                if k not in cfg:
                    cfg[k] = v
            if "category_enabled" not in cfg:
                cfg["category_enabled"] = default["category_enabled"]
            else:
                for c in CORE_CATEGORIES:
                    cfg["category_enabled"].setdefault(c, True)
            return cfg
        except Exception:
            pass
    return _default_config()


def save_config(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Pack discovery
# ---------------------------------------------------------------------------

def list_installed_packs() -> list[str]:
    """Return names of all installed packs."""
    if not PACKS_DIR.exists():
        return []
    return sorted(
        d.name for d in PACKS_DIR.iterdir()
        if d.is_dir() and (d / "openpeon.json").exists()
    )


def pack_dir(name: str) -> Path:
    return PACKS_DIR / name


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

def load_manifest(name: str) -> Optional[dict]:
    """Load and return the openpeon.json manifest for *name*, or None."""
    p = pack_dir(name) / "openpeon.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _resolve_sound_files(manifest: dict, category: str, pack_root: Path) -> list[Path]:
    """
    Return absolute Paths for all sounds in *category*, applying alias fallback.
    Returns [] if not found (silent skip).
    """
    cats = manifest.get("categories", {})
    entry = cats.get(category)

    if entry is None:
        # Try alias
        alias = manifest.get("category_aliases", {}).get(category)
        if alias:
            entry = cats.get(alias)

    if not entry:
        return []

    result = []
    for snd in entry.get("sounds", []):
        rel = snd.get("file", "")
        if not rel:
            continue
        # If no slash, prefix with sounds/
        if "/" not in rel and "\\" not in rel:
            rel = f"sounds/{rel}"
        abs_path = pack_root / Path(rel)
        if abs_path.exists():
            result.append(abs_path)
    return result


# ---------------------------------------------------------------------------
# Audio playback (cross-platform, always async)
# ---------------------------------------------------------------------------

def _play_file_async(path: Path, volume: float) -> None:
    """Fire-and-forget audio playback. Never raises."""
    try:
        if sys.platform == "darwin":
            vol_str = str(round(volume, 2))
            subprocess.Popen(
                ["nohup", "afplay", "-v", vol_str, str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        elif sys.platform == "win32":
            # PowerShell MediaPlayer — fully async via Start-Job
            ps_script = (
                f"$p = New-Object System.Windows.Media.MediaPlayer;"
                f"$p.Open([Uri]::new('{path.as_posix()}'));"
                f"$p.Volume = {volume};"
                f"$p.Play();"
                f"Start-Sleep -Milliseconds 5000"
            )
            subprocess.Popen(
                ["powershell", "-WindowStyle", "Hidden", "-Command", ps_script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            # Linux — try backends in order
            vol_pa = int(volume * 65536)
            vol_pct = int(volume * 100)
            candidates = [
                ["pw-play", f"--volume={volume}", str(path)],
                ["paplay", f"--volume={vol_pa}", str(path)],
                ["ffplay", "-nodisp", "-autoexit", f"-volume", str(vol_pct), str(path)],
                ["mpv", "--no-terminal", f"--volume={vol_pct}", str(path)],
                ["play", "-v", str(volume), str(path)],
                ["aplay", str(path)],
            ]
            for cmd in candidates:
                if shutil.which(cmd[0]):
                    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
    except Exception:
        pass  # Never crash the main app over a sound


# ---------------------------------------------------------------------------
# CESP Player
# ---------------------------------------------------------------------------

class CESPPlayer:
    """
    Stateful CESP player. Holds manifest, tracks last-played per category,
    and enforces debounce.

    Instantiate once per app session (store in st.session_state).
    """

    DEBOUNCE_MS = 500  # minimum ms between sounds in the same category

    def __init__(self) -> None:
        self.cfg = load_config()
        self._manifest: Optional[dict] = None
        self._pack_root: Optional[Path] = None
        self._last_played: dict[str, str] = {}       # category -> last file stem
        self._last_time: dict[str, float] = {}        # category -> epoch seconds

        # Load active pack manifest
        active = self.cfg.get("active_pack")
        if active:
            self._load_pack(active)

    # ------------------------------------------------------------------
    # Pack management
    # ------------------------------------------------------------------

    def _load_pack(self, name: str) -> bool:
        manifest = load_manifest(name)
        if manifest is None:
            return False
        self._manifest = manifest
        self._pack_root = pack_dir(name)
        return True

    def set_active_pack(self, name: str) -> bool:
        ok = self._load_pack(name)
        if ok:
            self.cfg["active_pack"] = name
            save_config(self.cfg)
        return ok

    # ------------------------------------------------------------------
    # Volume / mute
    # ------------------------------------------------------------------

    @property
    def volume(self) -> float:
        return float(self.cfg.get("volume", 0.5))

    @volume.setter
    def volume(self, v: float) -> None:
        self.cfg["volume"] = max(0.0, min(1.0, float(v)))
        save_config(self.cfg)

    @property
    def muted(self) -> bool:
        return bool(self.cfg.get("muted", False))

    @muted.setter
    def muted(self, flag: bool) -> None:
        self.cfg["muted"] = bool(flag)
        save_config(self.cfg)

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        return self.muted

    # ------------------------------------------------------------------
    # Per-category enables
    # ------------------------------------------------------------------

    def is_category_enabled(self, category: str) -> bool:
        return bool(self.cfg.get("category_enabled", {}).get(category, True))

    def set_category_enabled(self, category: str, enabled: bool) -> None:
        self.cfg.setdefault("category_enabled", {})[category] = bool(enabled)
        save_config(self.cfg)

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------

    def play(self, category: str) -> bool:
        """
        Attempt to play a sound for *category*. Returns True if a sound fired.
        Silent failures (no pack, missing category, muted, debounced) return False.
        """
        if self.muted:
            return False
        if not self.is_category_enabled(category):
            return False
        if self._manifest is None or self._pack_root is None:
            return False

        # Debounce
        now = time.monotonic()
        last_t = self._last_time.get(category, 0.0)
        if (now - last_t) * 1000 < self.DEBOUNCE_MS:
            return False

        files = _resolve_sound_files(self._manifest, category, self._pack_root)
        if not files:
            return False  # category not in this pack — silent skip

        # No-repeat: exclude last file if alternatives exist
        last_stem = self._last_played.get(category)
        candidates = [f for f in files if f.stem != last_stem] if last_stem and len(files) > 1 else files
        chosen = random.choice(candidates)

        self._last_played[category] = chosen.stem
        self._last_time[category] = now

        _play_file_async(chosen, self.volume)
        return True

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def session_start(self) -> bool:
        return self.play("session.start")

    def task_acknowledge(self) -> bool:
        return self.play("task.acknowledge")

    def task_complete(self) -> bool:
        return self.play("task.complete")

    def task_error(self) -> bool:
        return self.play("task.error")

    def input_required(self) -> bool:
        return self.play("input.required")

    def resource_limit(self) -> bool:
        return self.play("resource.limit")


# ---------------------------------------------------------------------------
# Pack installation
# ---------------------------------------------------------------------------

def fetch_registry() -> list[dict]:
    """Fetch pack registry. Returns [] on failure."""
    try:
        with urllib.request.urlopen(REGISTRY_URL, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []


def install_pack(name: str) -> tuple[bool, str]:
    """
    Download *name* from the CESP registry and install to PACKS_DIR.
    Returns (success, message).
    """
    registry = fetch_registry()
    if not registry:
        return False, "Could not reach the CESP registry."

    entry = next((e for e in registry if e["name"] == name), None)
    if entry is None:
        available = ", ".join(e["name"] for e in registry)
        return False, f"Pack '{name}' not found. Available: {available}"

    repo = entry["source_repo"]
    ref = entry["source_ref"]
    subpath = entry["source_path"]
    url = f"https://github.com/{repo}/archive/refs/tags/{ref}.tar.gz"

    dest = PACKS_DIR / name
    dest.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tarball = Path(tmp) / "pack.tar.gz"
            urllib.request.urlretrieve(url, tarball)  # noqa: S310
            with tarfile.open(tarball, "r:gz") as tf:
                tf.extractall(tmp)  # noqa: S202

            # Find the extracted directory (e.g. og-packs-1.1.0/)
            extracted_dirs = [d for d in Path(tmp).iterdir() if d.is_dir()]
            if not extracted_dirs:
                return False, "Archive appears empty."
            src = extracted_dirs[0] / subpath
            if not src.exists():
                return False, f"Subpath '{subpath}' not found inside archive."

            # Copy to packs dir
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest)

        if not (dest / "openpeon.json").exists():
            return False, "Installed but openpeon.json missing — pack may be corrupt."

        return True, f"Pack '{name}' installed to {dest}"
    except Exception as exc:
        return False, f"Install failed: {exc}"


# ---------------------------------------------------------------------------
# CLI entry point  (python -m xva_engine.ui.cesp install peon)
# ---------------------------------------------------------------------------

def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="cesp", description="CESP sound pack manager")
    sub = parser.add_subparsers(dest="cmd")

    p_install = sub.add_parser("install", help="Install a pack from the registry")
    p_install.add_argument("pack", help="Pack name (e.g. peon, glados)")

    sub.add_parser("list", help="List installed packs")

    p_use = sub.add_parser("use", help="Set the active pack")
    p_use.add_argument("pack")

    p_vol = sub.add_parser("volume", help="Set master volume (0.0–1.0)")
    p_vol.add_argument("level", type=float)

    sub.add_parser("mute",   help="Mute all sounds")
    sub.add_parser("unmute", help="Unmute sounds")

    args = parser.parse_args()

    if args.cmd == "install":
        ok, msg = install_pack(args.pack)
        print(msg)
        if ok:
            cfg = load_config()
            if cfg.get("active_pack") is None:
                cfg["active_pack"] = args.pack
                save_config(cfg)
                print(f"Active pack set to '{args.pack}'.")
        sys.exit(0 if ok else 1)

    elif args.cmd == "list":
        packs = list_installed_packs()
        cfg = load_config()
        active = cfg.get("active_pack")
        if not packs:
            print("No packs installed. Run: python -m xva_engine.ui.cesp install peon")
        else:
            for p in packs:
                marker = " ← active" if p == active else ""
                print(f"  {p}{marker}")
        sys.exit(0)

    elif args.cmd == "use":
        player = CESPPlayer()
        ok = player.set_active_pack(args.pack)
        print(f"Active pack set to '{args.pack}'." if ok else f"Pack '{args.pack}' not installed.")
        sys.exit(0 if ok else 1)

    elif args.cmd == "volume":
        cfg = load_config()
        cfg["volume"] = max(0.0, min(1.0, args.level))
        save_config(cfg)
        print(f"Volume set to {cfg['volume']}")
        sys.exit(0)

    elif args.cmd == "mute":
        cfg = load_config()
        cfg["muted"] = True
        save_config(cfg)
        print("Sounds muted.")
        sys.exit(0)

    elif args.cmd == "unmute":
        cfg = load_config()
        cfg["muted"] = False
        save_config(cfg)
        print("Sounds unmuted.")
        sys.exit(0)

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    _cli()
