"""Element tables shared by all checks (values mirror MOFChecker's definitions)."""

from __future__ import annotations

from statistics import median

METALS = frozenset(
    "Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge Rb Sr Y Zr Nb Mo Tc "
    "Ru Rh Pd Ag Cd In Sn Sb Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es "
    "Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn".split()
)

HALOGENS = frozenset({"F", "Cl", "Br", "I"})

# Cordero et al. 2008 (DOI:10.1039/B801115J). The carbon hybridization entries
# are never matched by a species but are part of MOFChecker's table, so they
# shift the median fallback.
COVALENT_RADII = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "C_1": 0.69, "C_2": 0.73, "C_R": 0.73, "C_3": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.7, "Ti": 1.6, "V": 1.53, "Cr": 1.39,
    "Mn": 1.61, "Fe": 1.52, "Co": 1.5, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.2, "As": 1.19, "Se": 1.2, "Br": 1.2, "Kr": 1.16,
    "Rb": 2.2, "Sr": 1.95, "Y": 1.9, "Zr": 1.5, "Nb": 1.64, "Mo": 1.54,
    "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.4,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01,
    "Pm": 1.99, "Sm": 1.98, "Eu": 1.98, "Gd": 1.96, "Tb": 1.94, "Dy": 1.92,
    "Ho": 1.92, "Er": 1.89, "Tm": 1.9, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75,
    "Ta": 1.7, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36,
    "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "Po": 1.4,
    "At": 1.5, "Rn": 1.5, "Fr": 2.6, "Ra": 2.21, "Ac": 2.15, "Th": 2.06,
    "Pa": 2.0, "U": 1.96, "Np": 1.9, "Pu": 1.87, "Am": 1.8, "Cm": 1.69,
}

# MOFChecker falls back to the table median for species it cannot look up.
COVALENT_RADIUS_FALLBACK = median(COVALENT_RADII.values())

HYDROGEN_VDW_RADIUS = 1.1


def covalent_radius(species_key: str) -> float:
    return COVALENT_RADII.get(species_key, COVALENT_RADIUS_FALLBACK)


def species_key(site, keying: str) -> str:
    """The string a profile uses to look up a site in element tables.

    ``"label"`` reproduces MOFChecker's ``str(site.specie)`` lookups, where an
    oxidation-decorated species such as ``Zn2+`` misses every table.
    ``"element"`` looks up the bare element symbol.
    """
    if keying == "label":
        return str(site.specie)
    if keying == "element":
        return site.specie.symbol
    raise ValueError(f"unknown species keying {keying!r}")
