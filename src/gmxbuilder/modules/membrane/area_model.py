"""Choose and record area estimates for initial membrane sizing.

Use a compatible, converged pure-bilayer library measurement when available.
Otherwise use a cholesterol-based partial-area estimate for sterols, the
registry area for other known lipids, or the unknown-lipid fallback.

Leaflet areas are ratio-weighted construction estimates. A hosted trajectory's
box area belongs to the mixture, not the guest lipid alone. Neither linear
mixing nor the sterol fallback certifies the equilibrium area of a new mixture."""

from __future__ import annotations

import math
from dataclasses import dataclass

from gmxbuilder.modules.membrane.lipids import LipidRegistry

#: Registry category for sterols.
STEROL_CATEGORY = "ST"

# Cholesterol partial area measured in monounsaturated PC bilayers, nm^2:
# Gallova et al., Chem Phys Lipids 163:765-770 (2010),
# doi:10.1016/j.chemphyslip.2010.08.002. Applying this value to other sterols
# or host classes is a construction approximation, not measured equivalence.
CHOLESTEROL_PARTIAL_AREA_NM2 = 0.24

CHOLESTEROL_PARTIAL_AREA_SOURCE = (
    "Gallova et al., Chem Phys Lipids 163(8):765-770 (2010), SANS, "
    "concentration-independent in monounsaturated PC"
)

#: Fallback for a lipid absent from the registry entirely.
UNKNOWN_LIPID_AREA_NM2 = 0.65


@dataclass(frozen=True)
class AreaTerm:
    """One lipid's contribution, with where its number came from."""

    lipid: str
    fraction: float
    area_nm2: float
    source: str

    def as_metadata(self) -> dict:
        return {
            "lipid": self.lipid,
            "fraction": self.fraction,
            "area_per_lipid_nm2": self.area_nm2,
            "source": self.source,
        }


@dataclass(frozen=True)
class LeafletArea:
    """A leaflet's construction area, and the terms that produced it."""

    area_per_lipid_nm2: float
    terms: tuple[AreaTerm, ...]

    def as_metadata(self) -> dict:
        return {
            "area_per_lipid_nm2": self.area_per_lipid_nm2,
            "rule": "ratio-weighted-partial-areas",
            "terms": [term.as_metadata() for term in self.terms],
        }

    def summary(self) -> str:
        parts = ", ".join(
            f"{term.lipid} {term.fraction * 100:.0f}% {term.area_nm2:.3f} ({term.source})"
            for term in self.terms
        )
        return f"area/lipid {self.area_per_lipid_nm2:.3f} nm^2 from {parts}"


def is_sterol(name: str) -> bool:
    try:
        return LipidRegistry.get(name).category == STEROL_CATEGORY
    except KeyError:
        return False


def sterol_partial_area(name: str) -> float:
    """Scale the registry cross-section using cholesterol's measured partial area.

    The same factor is applied to all sterols, preserving their registry size
    ordering. This is a construction approximation, not an experimental partial
    area measurement for each sterol and host composition."""
    reference = float(LipidRegistry.get("CHOL").area_per_lipid)
    own = float(LipidRegistry.get(name).area_per_lipid)
    return own * (CHOLESTEROL_PARTIAL_AREA_NM2 / reference)


def converged_library_area(
    name: str,
    force_field: str,
    lipid_ff: str | None = None,
    *,
    temperature_K: float | None = None,
) -> float | None:
    """Return a converged pure-bilayer area for this lipid, or None.

    Deliberately strict. It accepts only the V4 observables block, only when
    that block says it converged, and only when it measured a *pure* bilayer:
    a hosted lipid's entry is built in a mixture, so its area belongs to
    the mixture and using it as the sterol's own would repeat the error this
    module exists to correct.
    """
    from gmxbuilder.modules.membrane.area_observable import AUTOCORRELATION_METHOD
    from gmxbuilder.modules.membrane.equilibrated_library import EquilibratedLipidLibrary
    from gmxbuilder.modules.membrane.v4_availability import accepted_entry
    from gmxbuilder.modules.membrane.v4_sampling import quantitative_area

    if temperature_K is None:
        return None
    try:
        entry = accepted_entry(EquilibratedLipidLibrary(), name, force_field, lipid_ff)
        if entry is None:
            return None
        metadata = entry.metadata
        protocol = metadata["v4_protocol"]
        observables = metadata["observables"]
        if (
            metadata["lipid_name"] != name
            or protocol["environment"] != "pure"
            or not math.isclose(
                float(protocol["temperature_K"]), temperature_K, abs_tol=1e-6, rel_tol=0
            )
            or observables.get("measures") != "pure-bilayer-area-per-lipid"
            or observables.get("autocorrelation_method") != AUTOCORRELATION_METHOD
            or observables.get("converged") is not True
        ):
            return None
        pooled = quantitative_area(metadata["replica_analyses"])
        if (
            pooled["converged"]
            and pooled["area_per_lipid_nm2"]["mean"] == observables["area_per_lipid_nm2"]["mean"]
        ):
            return pooled["area_per_lipid_nm2"]["mean"]
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, IndexError):
        # Construction can still use its labelled registry estimate.
        return None
    return None


def species_area(
    name: str,
    force_field: str = "",
    lipid_ff: str | None = None,
    *,
    temperature_K: float | None = None,
) -> tuple[float, str]:
    """Return this lipid's construction area and the source it came from."""
    if force_field:
        measured = converged_library_area(name, force_field, lipid_ff, temperature_K=temperature_K)
        if measured is not None:
            return measured, "measured-converged-library"

    if is_sterol(name):
        return sterol_partial_area(name), "literature-partial-molar-area"

    try:
        return float(LipidRegistry.get(name).area_per_lipid), "registry-experimental"
    except KeyError:
        return UNKNOWN_LIPID_AREA_NM2, "default-unknown-lipid"


def leaflet_area_per_lipid(
    composition: list[tuple[str, float]],
    force_field: str = "",
    lipid_ff: str | None = None,
    *,
    temperature_K: float | None = None,
) -> LeafletArea:
    """Return the ratio-weighted construction area for one leaflet."""
    terms: list[AreaTerm] = []
    total_ratio = 0.0
    for name, ratio in composition:
        value = float(ratio)
        if value <= 0.0:
            continue
        area, source = species_area(name, force_field, lipid_ff, temperature_K=temperature_K)
        terms.append(AreaTerm(lipid=str(name), fraction=value, area_nm2=area, source=source))
        total_ratio += value

    if total_ratio <= 0.0:
        raise ValueError("Leaflet composition must contain a positive lipid ratio")

    normalised = tuple(
        AreaTerm(term.lipid, term.fraction / total_ratio, term.area_nm2, term.source)
        for term in terms
    )
    area = sum(term.fraction * term.area_nm2 for term in normalised)
    return LeafletArea(area_per_lipid_nm2=float(area), terms=normalised)


__all__ = [
    "CHOLESTEROL_PARTIAL_AREA_NM2",
    "CHOLESTEROL_PARTIAL_AREA_SOURCE",
    "AreaTerm",
    "LeafletArea",
    "converged_library_area",
    "is_sterol",
    "leaflet_area_per_lipid",
    "species_area",
    "sterol_partial_area",
]
