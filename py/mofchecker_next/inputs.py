"""Turning what a user points at (files, folders, lists, globs, objects) into structures.

``expand_inputs`` resolves any mix of

* pymatgen ``Structure`` / ``IStructure`` and ASE ``Atoms`` objects (kept as they are),
* CIF files (``.cif``, ``.cif.gz``),
* extended XYZ files (``.xyz``, ``.extxyz``) with one or many frames; every frame
  becomes its own input, and the cell comes from the ``Lattice=`` header,
* VASP files (``POSCAR*``, ``CONTCAR*``, ``.vasp``, ``.poscar``) and any other file
  pymatgen's ``Structure.from_file`` reads,
* folders, searched recursively for the formats above,
* list files (``.txt``, ``.lst``, ``.list``) with one path, folder or glob per line,
* glob patterns such as ``"runs/*/samples/*.extxyz"``,

into a flat list of inputs in a stable order. Nothing is parsed here except the
frame boundaries of XYZ files; parsing happens per structure in the workers, so
one broken file only produces one error record.
"""

from __future__ import annotations

import glob
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

CIF_SUFFIXES = (".cif", ".cif.gz")
XYZ_SUFFIXES = (".xyz", ".extxyz")
VASP_SUFFIXES = (".vasp", ".poscar")
VASP_NAMES = ("POSCAR", "CONTCAR")
LIST_SUFFIXES = (".txt", ".lst", ".list")
GLOB_CHARACTERS = frozenset("*?[")


class InputFormatError(ValueError):
    """A file could not be read as a periodic structure."""


@dataclass(frozen=True)
class XyzFrame:
    """One frame of an (extended) XYZ file, located by byte range."""

    path: Path
    frame: int
    n_frames: int
    offset: int
    length: int

    @property
    def name(self) -> str:
        stem = self.path.stem
        return stem if self.n_frames == 1 else f"{stem}@{self.frame}"

    @property
    def source(self) -> str:
        location = str(self.path.absolute())
        return location if self.n_frames == 1 else f"{location}@{self.frame}"

    def read_text(self) -> str:
        with open(self.path, "rb") as handle:
            handle.seek(self.offset)
            return handle.read(self.length).decode()

    def read_atoms(self):
        return read_xyz_frame(self.read_text(), self.source)


def is_cif(path: Path) -> bool:
    return path.name.lower().endswith(CIF_SUFFIXES)


def is_xyz(path: Path) -> bool:
    return path.suffix.lower() in XYZ_SUFFIXES


def is_structure_file(path: Path) -> bool:
    name = path.name
    return (
        is_cif(path) or is_xyz(path) or path.suffix.lower() in VASP_SUFFIXES
        or name.upper().startswith(VASP_NAMES)
    )


def expand_inputs(sources) -> list:
    """Flatten ``sources`` (one source or an iterable of them) into evaluable inputs.

    Explicitly named paths that do not exist raise ``FileNotFoundError``; paths read
    from list files are kept, so a missing entry becomes one error record.
    """
    expanded: list = []
    for source in _as_sources(sources):
        expanded.extend(_expand(source, from_list=False, seen_lists=set()))
    return expanded


def _as_sources(sources) -> list:
    if isinstance(sources, (str, Path)) or _is_structure_object(sources):
        return [sources]
    if isinstance(sources, Iterable):
        return list(sources)
    return [sources]


def _is_structure_object(obj) -> bool:
    from mofchecker_next.loading import is_ase_atoms

    if is_ase_atoms(obj) or isinstance(obj, XyzFrame):
        return True
    try:
        from pymatgen.core import IStructure
    except ImportError:
        return False
    return isinstance(obj, IStructure)


def _expand(source, *, from_list: bool, seen_lists: set) -> Iterator:
    if not isinstance(source, (str, Path)):
        yield source
        return
    path = Path(source).expanduser()
    if path.is_dir():
        yield from _expand_directory(path)
    elif path.is_file():
        if path.suffix.lower() in LIST_SUFFIXES:
            yield from _expand_list(path, seen_lists)
        elif is_xyz(path):
            yield from _xyz_frames_or_path(path)
        else:
            yield path
    elif GLOB_CHARACTERS & set(str(source)):
        matches = sorted(glob.glob(str(path), recursive=True))
        if not matches and not from_list:
            raise FileNotFoundError(f"no files match {source!r}")
        for match in matches:
            yield from _expand(match, from_list=True, seen_lists=seen_lists)
    elif from_list:
        yield path
    else:
        raise FileNotFoundError(f"no such file or directory: {source!r}")


def _expand_directory(directory: Path) -> Iterator:
    files = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and is_structure_file(path)
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    )
    for path in files:
        yield from (_xyz_frames_or_path(path) if is_xyz(path) else [path])


def _xyz_frames_or_path(path: Path) -> list:
    """The file's frames, or the file itself when it cannot be split, so that the
    worker reports the problem as this input's error instead of aborting the run."""
    try:
        return index_xyz_frames(path)
    except (InputFormatError, OSError, UnicodeDecodeError):
        return [path]


def expand_list_file(list_file) -> list:
    """Inputs named in a text file (one file, folder or glob per line; ``#`` comments).
    Relative entries resolve against the working directory, then the list's folder."""
    return list(_expand_list(Path(list_file), set()))


def _expand_list(list_file: Path, seen_lists: set) -> Iterator:
    resolved = list_file.resolve()
    if resolved in seen_lists:
        return
    seen_lists = seen_lists | {resolved}
    for line in list_file.read_text().splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        candidate = Path(entry).expanduser()
        if not candidate.is_absolute() and not candidate.exists() and (list_file.parent / candidate).exists():
            candidate = list_file.parent / candidate
        yield from _expand(str(candidate), from_list=True, seen_lists=seen_lists)


def index_xyz_frames(path: Path) -> list[XyzFrame]:
    """Byte ranges of the frames of an XYZ file (atom-count line, comment, atoms)."""
    ranges = []
    with open(path, "rb") as handle:
        line_number = 0
        while True:
            start = handle.tell()
            line = handle.readline()
            line_number += 1
            if not line:
                break
            if not line.strip():
                continue
            try:
                n_atoms = int(line.split()[0])
            except ValueError:
                raise InputFormatError(f"{path}:{line_number}: expected an atom count, got {line[:40]!r}") from None
            for _ in range(n_atoms + 1):
                if not handle.readline():
                    raise InputFormatError(f"{path}: frame {len(ranges)} is truncated")
                line_number += 1
            ranges.append((start, handle.tell() - start))
    if not ranges:
        raise InputFormatError(f"{path}: no XYZ frames")
    return [XyzFrame(path, frame, len(ranges), offset, length) for frame, (offset, length) in enumerate(ranges)]


def single_xyz_frame(path: Path, frame: int | None = None) -> XyzFrame:
    frames = index_xyz_frames(path)
    if frame is None:
        if len(frames) > 1:
            raise InputFormatError(
                f"{path} holds {len(frames)} structures; pick one with frame=..., or pass the file to "
                "check_structures / mofchecker-next, which evaluate every frame"
            )
        return frames[0]
    try:
        return frames[frame]
    except IndexError:
        raise InputFormatError(f"{path} has {len(frames)} frames, no frame {frame}") from None


def read_xyz_frame(text: str, label: str = "XYZ frame"):
    """ASE ``Atoms`` for one extended-XYZ frame; the cell must be periodic."""
    from ase.io import read

    try:
        atoms = read(io.StringIO(text), format="extxyz")
    except Exception:  # noqa: BLE001 - plain XYZ comment lines are not key=value pairs
        atoms = read(io.StringIO(text), format="xyz")
    require_periodic_cell(atoms, label)
    return atoms


def require_periodic_cell(atoms, label: str) -> None:
    if atoms.cell.rank < 3 or not atoms.pbc.any():
        raise InputFormatError(
            f"{label} has no periodic cell; MOF checks need one (extended XYZ: add a Lattice=\"...\" header)"
        )
