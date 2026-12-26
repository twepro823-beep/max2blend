"""Pure-Python reader for Microsoft OLE2 / Compound File Binary Format (v3 & v4).

Zero external dependencies. Used to extract streams such as ``Scene``,
``ClassDirectory3``, ``DllDirectory``, ``FileAssetMetaData3``, and
``ScriptedCustAttribDefs`` from Autodesk 3ds Max ``.max`` files.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional

OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
ENDOFCHAIN = 0xFFFFFFFE
FREESECT = 0xFFFFFFFF
FATSECT = 0xFFFFFFFD
DIFSECT = 0xFFFFFFFC
MAX_REG_SECT = 0xFFFFFFFA


@dataclass
class OLE2Entry:
    index: int
    obj_type: int  # 1=storage, 2=stream, 5=root
    name: str
    start_sector: int
    size: int


class OLE2File:
    """Minimal, fast, random-access OLE2 container reader."""

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "rb") as f:
            self._data = f.read()

        if len(self._data) < 512 or self._data[:8] != OLE2_MAGIC:
            raise ValueError(f"Not a valid OLE2 Compound Document: {path}")

        self.major_version: int = struct.unpack_from("<H", self._data, 26)[0]
        sector_shift: int = struct.unpack_from("<H", self._data, 30)[0]
        mini_sector_shift: int = struct.unpack_from("<H", self._data, 32)[0]
        self.sector_size: int = 1 << sector_shift
        self.mini_sector_size: int = 1 << mini_sector_shift

        self.num_dir_sectors: int = struct.unpack_from("<I", self._data, 40)[0]
        self.num_fat_sectors: int = struct.unpack_from("<I", self._data, 44)[0]
        self.first_dir_sector: int = struct.unpack_from("<I", self._data, 48)[0]
        self.mini_cutoff: int = struct.unpack_from("<I", self._data, 56)[0]
        self.first_minifat_sector: int = struct.unpack_from("<I", self._data, 60)[0]
        self.num_minifat_sectors: int = struct.unpack_from("<I", self._data, 64)[0]
        self.first_difat_sector: int = struct.unpack_from("<I", self._data, 68)[0]
        self.num_difat_sectors: int = struct.unpack_from("<I", self._data, 72)[0]

        self._fat: List[int] = self._load_fat()
        self.entries: List[OLE2Entry] = self._load_directory()
        self._by_name: Dict[str, OLE2Entry] = {
            e.name: e for e in self.entries if e.obj_type == 2
        }
        self._root: Optional[OLE2Entry] = next(
            (e for e in self.entries if e.obj_type == 5), None
        )
        self._ministream: Optional[bytes] = None
        self._minifat: Optional[List[int]] = None

    def _sector_offset(self, sector: int) -> int:
        return (sector + 1) * self.sector_size

    def _load_fat(self) -> List[int]:
        difat = list(struct.unpack_from("<109I", self._data, 76))
        cur = self.first_difat_sector
        per_sec = self.sector_size // 4
        seen = set()
        for _ in range(self.num_difat_sectors):
            if cur >= MAX_REG_SECT or cur in seen:
                break
            seen.add(cur)
            off = self._sector_offset(cur)
            if off + self.sector_size > len(self._data):
                break
            entries = struct.unpack_from(f"<{per_sec}I", self._data, off)
            difat.extend(entries[:-1])
            cur = entries[-1]

        fat: List[int] = []
        fat_sectors = [s for s in difat if s < MAX_REG_SECT][: self.num_fat_sectors]
        for sec in fat_sectors:
            off = self._sector_offset(sec)
            if off + self.sector_size > len(self._data):
                break
            fat.extend(struct.unpack_from(f"<{per_sec}I", self._data, off))
        return fat

    def _read_chain(self, start_sector: int) -> bytes:
        out = bytearray()
        cur = start_sector
        seen = set()
        sec_sz = self.sector_size
        data = self._data
        fat = self._fat
        while cur < MAX_REG_SECT and cur not in seen:
            seen.add(cur)
            off = (cur + 1) * sec_sz
            if off >= len(data):
                break
            out.extend(data[off : off + sec_sz])
            cur = fat[cur] if cur < len(fat) else ENDOFCHAIN
        return bytes(out)

    def _load_directory(self) -> List[OLE2Entry]:
        raw = self._read_chain(self.first_dir_sector)
        entries: List[OLE2Entry] = []
        for i in range(0, len(raw) - 127, 128):
            e = raw[i : i + 128]
            name_len = struct.unpack_from("<H", e, 64)[0]
            obj_type = e[66]
            if obj_type == 0:
                continue
            byte_len = max(0, min(64, name_len - 2))
            name = e[:byte_len].decode("utf-16le", errors="replace")
            start_sector = struct.unpack_from("<I", e, 116)[0]
            if self.major_version >= 4:
                size = struct.unpack_from("<Q", e, 120)[0]
            else:
                size = struct.unpack_from("<I", e, 120)[0]
            entries.append(
                OLE2Entry(
                    index=i // 128,
                    obj_type=obj_type,
                    name=name,
                    start_sector=start_sector,
                    size=size,
                )
            )
        return entries

    def _ensure_mini(self) -> None:
        if self._ministream is not None:
            return
        if self._root and self._root.size > 0:
            self._ministream = self._read_chain(self._root.start_sector)[
                : self._root.size
            ]
        else:
            self._ministream = b""
        if self.first_minifat_sector < MAX_REG_SECT:
            raw = self._read_chain(self.first_minifat_sector)
            self._minifat = list(struct.unpack_from(f"<{len(raw) // 4}I", raw))
        else:
            self._minifat = []

    def list_streams(self) -> List[str]:
        return [e.name for e in self.entries if e.obj_type == 2]

    def has_stream(self, name: str) -> bool:
        return name in self._by_name

    def close(self) -> None:
        """Release raw OLE2 buffer and FAT tables to free RAM immediately."""
        self._data = b""
        self._fat.clear()
        self._ministream = None
        self._minifat = None

    def read_stream(self, name: str) -> bytes:
        entry = self._by_name.get(name)
        if entry is None:
            raise KeyError(f"Stream {name!r} not found in {self.path}")
        if entry.size == 0:
            return b""
        if entry.size < self.mini_cutoff:
            self._ensure_mini()
            assert self._ministream is not None and self._minifat is not None
            out = bytearray()
            cur = entry.start_sector
            seen = set()
            msz = self.mini_sector_size
            while cur < MAX_REG_SECT and cur not in seen:
                seen.add(cur)
                off = cur * msz
                out.extend(self._ministream[off : off + msz])
                cur = self._minifat[cur] if cur < len(self._minifat) else ENDOFCHAIN
            return bytes(out[: entry.size])
        return self._read_chain(entry.start_sector)[: entry.size]
