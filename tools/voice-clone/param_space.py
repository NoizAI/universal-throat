"""Continuous physical speaker parameterization mapping R^D <-> CHIMERA VoiceProfile.

Every dimension maps smoothly via sigmoid into physiologically valid, CFL-safe bounds
matching `crates/chimera/src/voice/profile.rs`. Leaving the anchor `base` fixed to
`"male"` or `"female"` keeps the loss landscape C^1 smooth across the `male_presence`
boundary while sculpting vocal tract proportions, wall acoustics, articulatory setting,
and Birkholz-Titze zipper glottal dynamics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ParamSpec:
    key: str
    lo: float
    hi: float
    default_male: float
    default_female: float
    log_scale: bool = False

    def default_for(self, sex: str) -> float:
        return self.default_female if sex == "female" else self.default_male

    def _soft_floor(self) -> float | None:
        if (
            not self.log_scale
            and abs(self.lo) < 1e-12
            and (abs(self.default_male - self.lo) < 1e-12 or abs(self.default_female - self.lo) < 1e-12)
        ):
            # Pad linear origin negatively so 0.0 sits around u=0.123 (z=-1.97) instead of logit plateau z=-9.2.
            return -0.14 * (self.hi - self.lo)
        return None

    def encode(self, val: float) -> float:
        """Map physical value in [lo, hi] -> normalized u in [0, 1]."""
        v = min(max(float(val), self.lo), self.hi)
        if self.log_scale:
            u = (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        else:
            lo_eff = self._soft_floor()
            base = lo_eff if lo_eff is not None else self.lo
            u = (v - base) / (self.hi - base)
        return min(max(u, 1e-3), 1.0 - 1e-3)

    def decode(self, u: float) -> float:
        """Map normalized u in [0, 1] -> physical value in [lo, hi]."""
        u = min(max(float(u), 0.0), 1.0)
        if self.log_scale:
            return math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
        lo_eff = self._soft_floor()
        base = lo_eff if lo_eff is not None else self.lo
        return min(max(base + u * (self.hi - base), self.lo), self.hi)


# Chassis v9-phys continuous pure-physical timbre dimensions aligned 1:1 with `75d1088` spoken defaults
TIMBRE_SPECS: tuple[ParamSpec, ...] = (
    # ---- Tract & side-cavity geometry (6) ----
    ParamSpec("pharynxScale", 0.85, 1.16, 1.00, 1.00, log_scale=True),
    ParamSpec("oralScale", 0.87, 1.14, 1.00, 1.00, log_scale=True),
    ParamSpec("tracheaScale", 0.82, 1.22, 1.00, 1.00, log_scale=True),
    ParamSpec("nasalScale", 0.82, 1.22, 1.00, 1.00, log_scale=True),
    ParamSpec("valleculaScale", 0.25, 1.95, 1.00, 1.00),
    ParamSpec("nasalCoupling", 0.60, 1.50, 1.00, 1.00),
    # ---- Wall, viscothermal & radiation acoustics (6) ----
    ParamSpec("pharynxWallR", 0.65, 1.75, 1.00, 1.00, log_scale=True),
    ParamSpec("oralWallR", 0.70, 1.75, 1.00, 1.00, log_scale=True),
    ParamSpec("wallMassScale", 0.68, 1.32, 1.00, 1.00, log_scale=True),
    ParamSpec("thermalLossScale", 0.62, 1.48, 1.00, 1.00),
    ParamSpec("lipRadiation", 0.95, 1.85, 1.35, 1.35),
    ParamSpec("tracheaRad", 0.06, 0.34, 0.18, 0.18),
    # ---- Habitual articulatory setting (4) ----
    ParamSpec("larynxOffset", -0.34, 0.34, 0.00, 0.00),
    ParamSpec("epilarynx", 0.38, 0.96, 0.76, 0.60),
    ParamSpec("rootOffset", -0.22, 0.22, 0.00, 0.00),
    ParamSpec("velumBias", 0.00, 0.006, 0.00, 0.00),
    # ---- Glottal voice source & dynamic zipper (11) ----
    ParamSpec("tension", 0.34, 0.72, 0.50, 0.50),
    ParamSpec("brightness", 0.16, 0.48, 0.25, 0.25),
    ParamSpec("breathiness", 0.055, 0.105, 0.08, 0.08),
    ParamSpec("roughness", 0.00, 0.015, 0.00, 0.00),
    ParamSpec("oqDelta", -0.14, 0.10, 0.00, 0.00),
    ParamSpec("chinkScale", 0.00, 0.32, 0.00, 0.00),
    ParamSpec("zipperWedgeMs", 0.12, 0.40, 0.24, 0.24, log_scale=True),
    ParamSpec("returnFilletMs", 0.048, 0.18, 0.095, 0.095, log_scale=True),
    ParamSpec("skew2", 0.52, 0.80, 0.649, 0.660),
    ParamSpec("sheenScale", 0.12, 1.25, 0.40, 0.40, log_scale=True),
    ParamSpec("tailCreak", 0.00, 0.45, 0.28, 0.28),
    # ---- Pharyngeal mucosa damping & orthogonal area morphology (5) ----
    ParamSpec("mucosaR", 0.50, 1.55, 1.00, 1.00, log_scale=True),
    ParamSpec("mucosaHz", 500.0, 860.0, 650.0, 650.0, log_scale=True),
    ParamSpec("pharynxAreaScale", 0.82, 1.24, 1.00, 1.00, log_scale=True),
    ParamSpec("oralAreaScale", 0.86, 1.18, 1.00, 1.00, log_scale=True),
    ParamSpec("lipAreaScale", 0.86, 1.22, 1.00, 1.00, log_scale=True),
    # ---- Dynamic glottal coupling slopes (3) ----
    ParamSpec("dpCouple", -0.10, 1.15, 0.65, 0.65),
    ParamSpec("onsetCouple", 0.20, 1.10, 0.60, 0.60),
    ParamSpec("f0PerCm", 0.18, 0.85, 0.45, 0.45),
    # ---- Additional existing posture/cavity/zipper dims (4) ----
    ParamSpec("sphenoidScale", 0.20, 1.90, 1.00, 1.00),
    ParamSpec("jawOffset", -0.06, 0.06, 0.00, 0.00),
    ParamSpec("lipProtOffset", -0.08, 0.08, 0.00, 0.00),
    ParamSpec("mucosalLag", -0.025, 0.045, 0.02, 0.01),
    # ---- Chassis v3: oral taper, tongue-body setting, piriform fossa, and source micro-dynamics (12) ----
    ParamSpec("oralAreaTaper", -0.14, 0.15, 0.00, 0.00),
    ParamSpec("tbXOffset", -0.12, 0.12, 0.00, 0.00),
    ParamSpec("tbYOffset", -0.12, 0.12, 0.00, 0.00),
    ParamSpec("fossaScale", 0.74, 1.32, 1.00, 1.00, log_scale=True),
    ParamSpec("fossaAreaScale", 0.58, 1.65, 1.00, 1.00, log_scale=True),
    ParamSpec("jitterFloor", 0.000, 0.0018, 0.000, 0.000),
    ParamSpec("shimmerFloor", 0.000, 0.0085, 0.000, 0.000),
    ParamSpec("glottalNoiseScale", 0.48, 1.45, 1.00, 1.00, log_scale=True),
    ParamSpec("posteriorGap", 0.000, 0.028, 0.000, 0.000),
    ParamSpec("sourceDrift", 0.000, 0.045, 0.000, 0.000),
    ParamSpec("effortSharp", 0.20, 0.78, 0.40, 0.40),
    ParamSpec("effortOq", -0.60, 0.10, -0.25, -0.25),
    # ---- Chassis v4: pitch-synchronous open jet aspiration, sheen band, F0 tilt & return jitter (4) ----
    ParamSpec("openAspiration", 0.00, 1.20, 0.00, 0.00),
    ParamSpec("sheenBandScale", 0.65, 1.40, 1.00, 1.00, log_scale=True),
    ParamSpec("f0TiltCouple", -0.55, 0.65, 0.00, 0.00),
    ParamSpec("returnJitter", 0.00, 0.075, 0.00, 0.00),
    # ---- Chassis v5: Schroeder-Fant 8-mode cosine vocal tract, lip baffle, thermal corner, sub-2kHz open jet (11) ----
    ParamSpec("tractCos1", -0.19, 0.19, 0.00, 0.00),
    ParamSpec("tractCos2", -0.19, 0.19, 0.00, 0.00),
    ParamSpec("tractCos3", -0.19, 0.19, 0.00, 0.00),
    ParamSpec("tractCos4", -0.19, 0.19, 0.00, 0.00),
    ParamSpec("tractCos5", -0.19, 0.19, 0.00, 0.00),
    ParamSpec("tractCos6", -0.19, 0.19, 0.00, 0.00),
    ParamSpec("tractCos7", -0.19, 0.19, 0.00, 0.00),
    ParamSpec("tractCos8", -0.19, 0.19, 0.00, 0.00),
    ParamSpec("lipBaffle", 0.45, 1.15, 0.62, 0.62, log_scale=True),
    ParamSpec("thermalHz", 2000.0, 4800.0, 2800.0, 2800.0, log_scale=True),
    ParamSpec("openAspLow", 0.00, 0.35, 0.00, 0.00),
    # ---- Chassis v5.2 Planner: 2×2 articulatory vowel-space affine + rhotic/rounding + speaker prosody (15) ----
    ParamSpec("vowelTbXx", 0.88, 1.22, 1.00, 1.00),
    ParamSpec("vowelTbYy", 0.88, 1.22, 1.00, 1.00),
    ParamSpec("vowelTbXy", -0.12, 0.12, 0.00, 0.00),
    ParamSpec("vowelTbYx", -0.12, 0.12, 0.00, 0.00),
    ParamSpec("vowelTbXShift", -0.12, 0.12, 0.00, 0.00),
    ParamSpec("vowelTbYShift", -0.12, 0.12, 0.00, 0.00),
    ParamSpec("vowelJawScale", 0.86, 1.20, 1.00, 1.00),
    ParamSpec("vowelJawShift", -0.10, 0.10, 0.00, 0.00),
    ParamSpec("vowelLipRound", 0.80, 1.24, 1.00, 1.00),
    ParamSpec("vowelRootShift", -0.16, 0.16, 0.00, 0.00),
    ParamSpec("rhoticCurl", 0.76, 1.24, 1.00, 1.00),
    ParamSpec("f0Decl", 0.09, 0.30, 0.195, 0.195),
    ParamSpec("vowelDurScale", 0.90, 1.12, 1.00, 1.00),
    ParamSpec("endBreath", 0.72, 0.96, 0.84, 0.84),
    ParamSpec("f0Gain", 0.76, 1.38, 1.00, 1.00),
    # ---- Chassis v6: F4-F6 cosine modes (9..16), oral mucosa damping (female B1/B2), consonant turbulence scales (11) ----
    ParamSpec("tractCos9", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("tractCos10", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("tractCos11", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("tractCos12", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("tractCos13", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("tractCos14", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("tractCos15", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("tractCos16", -0.14, 0.14, 0.00, 0.00),
    ParamSpec("oralMucosa", 0.00, 0.24, 0.00, 0.00),
    ParamSpec("teethNoiseScale", 0.72, 1.32, 1.00, 1.00, log_scale=True),
    ParamSpec("constrictionNoiseScale", 0.72, 1.32, 1.00, 1.00, log_scale=True),
    # ---- Chassis v7: asymmetric double fossa, subglottal trachea area, open skew, voicing pole,
    #      phrase creak, articulator kinematics, sibilant frequency & velar nasal coarticulation (10) ----
    ParamSpec("fossaAsym", 0.78, 1.28, 1.00, 1.00, log_scale=True),
    ParamSpec("tracheaAreaScale", 0.72, 1.42, 1.00, 1.00, log_scale=True),
    ParamSpec("openSkew", 0.85, 1.85, 1.50, 1.50, log_scale=True),
    ParamSpec("voicePoleHz", 25.0, 80.0, 45.0, 45.0, log_scale=True),
    ParamSpec("phraseRough", 0.00, 0.26, 0.15, 0.15),
    ParamSpec("articZeta", 0.95, 1.32, 1.15, 1.15),
    ParamSpec("sibilantBandScale", 0.84, 1.20, 1.00, 1.00, log_scale=True),
    ParamSpec("articSpeed", 0.88, 1.18, 1.00, 1.00, log_scale=True),
    ParamSpec("overlap", 0.86, 1.16, 1.00, 1.00),
    ParamSpec("velumCoart", 0.45, 1.65, 1.00, 1.00),
    # ---- Chassis v8: female & expressive dynamic range unlocks (5) ----
    ParamSpec("tailOq", -0.16, 0.10, 0.00, 0.00),
    ParamSpec("oqDyn", 0.68, 1.60, 1.00, 1.00, log_scale=True),
    ParamSpec("vowelSpace", 0.88, 1.24, 1.00, 1.00),
    ParamSpec("breathDyn", 0.00, 0.15, 0.00, 0.00),
    ParamSpec("breathSpan", 0.75, 1.48, 1.00, 1.00, log_scale=True),
)

# Register dimension (log-scaled F0 ratio around sex center when optimizing F0 jointly)
F0_SPEC_MALE = ParamSpec("f0Hz", 65.0, 175.0, 84.5, 84.5, log_scale=True)
F0_SPEC_FEMALE = ParamSpec("f0Hz", 130.0, 290.0, 168.0, 168.0, log_scale=True)

DIM_TIMBRE = len(TIMBRE_SPECS)


def f0_spec_for(sex: str) -> ParamSpec:
    return F0_SPEC_FEMALE if sex == "female" else F0_SPEC_MALE


def all_specs(sex: str, include_f0: bool = True) -> tuple[ParamSpec, ...]:
    return (f0_spec_for(sex),) + TIMBRE_SPECS if include_f0 else TIMBRE_SPECS


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 1e-4, 1.0 - 1e-4)
    return np.log(u / (1.0 - u))


def default_u(sex: str, include_f0: bool = True, f0_hz: float | None = None) -> np.ndarray:
    specs = all_specs(sex, include_f0)
    u = np.array([s.encode(s.default_for(sex)) for s in specs], dtype=np.float64)
    if include_f0 and f0_hz is not None:
        u[0] = specs[0].encode(f0_hz)
    return u


def u_to_z(u: np.ndarray) -> np.ndarray:
    return _logit(u)


def z_to_u(z: np.ndarray) -> np.ndarray:
    return _sigmoid(z)


def v9_f0_body_mix(sex: str, f0_hz: float) -> tuple[str | dict[str, float], float]:
    """Continuous F0-coupled laryngeal/vocal-fold BodyMix `(base, scale_ratio_vs_nominal_sex)`.

    Matches physiological fold-length & open-phase scaling across pitch (`84.5 -> 135 Hz` tenors,
    `160 -> 235 Hz` altos/sopranos) while leaving nominal `84.5 Hz` male and `168 Hz` female exact.
    """
    if sex == "male":
        if f0_hz <= 96.0:
            return "male", 1.0
        u = float(np.clip((f0_hz - 95.0) / 42.0, 0.0, 1.0))
        t = float(0.52 * (u ** 1.80))
        if t < 0.03:
            return "male", 1.0
        bm = {"female": round(t, 3), "child": 0.0}
        scale_eff = (1.0 - t) * 1.0 + t * 0.90
        return bm, float(scale_eff / 1.0)
    if f0_hz < 168.0:
        t = float(np.clip(1.40 * math.log2(168.0 / max(f0_hz, 120.0)), 0.0, 0.16))
        if t < 0.02:
            return "female", 1.0
        fem = round(1.0 - t, 3)
        scale_eff = fem * 0.90 + (1.0 - fem) * 1.0
        return {"female": fem, "child": 0.0}, float(scale_eff / 0.90)
    c = float(np.clip(0.03 + 0.20 * math.log2(f0_hz / 168.0), 0.0, 0.13)) if f0_hz > 170.0 else 0.0
    if c < 0.015:
        return "female", 1.0
    fem = round(1.0 - c, 3)
    ch = round(c, 3)
    scale_eff = fem * 0.90 + ch * 0.74
    return {"female": fem, "child": ch}, float(scale_eff / 0.90)


def u_to_profile(
    u: np.ndarray,
    sex: str,
    *,
    include_f0: bool = True,
    fixed_f0_hz: float | None = None,
    accent: float | None = None,
    rate: float | None = None,
    name: str | None = None,
    base_override: Any = None,
) -> dict[str, Any]:
    specs = all_specs(sex, include_f0)
    assert len(u) == len(specs), f"expected {len(specs)} dims, got {len(u)}"
    prof: dict[str, Any] = {"base": base_override if base_override is not None else sex}
    if name:
        prof["name"] = name
    for val_u, spec in zip(u, specs):
        prof[spec.key] = round(spec.decode(float(val_u)), 5)
    if not include_f0 and fixed_f0_hz is not None:
        prof["f0Hz"] = round(float(fixed_f0_hz), 3)
    if accent is not None:
        prof["accent"] = round(float(np.clip(accent, 0.08, 0.45)), 4)
    if rate is not None:
        prof["rate"] = round(float(np.clip(rate, 0.68, 1.45)), 4)
    return prof


def z_to_profile(z: np.ndarray, sex: str, **kwargs: Any) -> dict[str, Any]:
    return u_to_profile(z_to_u(z), sex, **kwargs)


_LEGACY_ALIASES = {"vowelTbXx": "vowelTbXX", "vowelTbYy": "vowelTbYY", "vowelTbXy": "vowelTbXY", "vowelTbYx": "vowelTbYX"}


def profile_to_u(prof: dict[str, Any], sex: str, include_f0: bool = True) -> np.ndarray:
    specs = all_specs(sex, include_f0)
    return np.array(
        [
            s.encode(prof.get(s.key, prof.get(_LEGACY_ALIASES.get(s.key, ""), s.default_for(sex))))
            for s in specs
        ],
        dtype=np.float64,
    )


def sample_random_u(
    rng: np.random.Generator,
    n: int,
    sex: str,
    *,
    include_f0: bool = True,
    spread: float = 0.85,
) -> np.ndarray:
    """Sample diverse, physically plausible normalized vectors in [0.04, 0.96]^D.

    Uses a mix of uniform coverage (to span extreme speakers) and Beta-concentrated
    samples around the conversational prior (to keep high density near natural voices).
    """
    specs = all_specs(sex, include_f0)
    d = len(specs)
    u_def = default_u(sex, include_f0)
    out = np.empty((n, d), dtype=np.float64)
    n_unif = n // 2
    # Half broad uniform across [0.05, 0.95]
    out[:n_unif] = rng.uniform(0.05, 0.95, size=(n_unif, d))
    # Half Gaussian in logit-space around default
    z_def = u_to_z(u_def)
    z_samp = z_def[None, :] + rng.normal(0.0, 1.25 * spread, size=(n - n_unif, d))
    out[n_unif:] = z_to_u(z_samp)
    # Keep F0 broadly distributed across the full sex register
    if include_f0:
        out[:, 0] = rng.uniform(0.05, 0.95, size=n)
    return out


TRACT_KEYS: frozenset[str] = frozenset(
    {
        "pharynxScale",
        "oralScale",
        "tracheaScale",
        "nasalScale",
        "valleculaScale",
        "sphenoidScale",
        "nasalCoupling",
        "mucosaR",
        "mucosaHz",
        "oralMucosa",
        "pharynxAreaScale",
        "oralAreaScale",
        "oralAreaTaper",
        "lipAreaScale",
        "jawOffset",
        "lipProtOffset",
        "tbXOffset",
        "tbYOffset",
        "fossaScale",
        "fossaAreaScale",
        "fossaAsym",
        "tracheaAreaScale",
        "velumCoart",
        "tractCos1",
        "tractCos2",
        "tractCos3",
        "tractCos4",
        "tractCos5",
        "tractCos6",
        "tractCos7",
        "tractCos8",
        "tractCos9",
        "tractCos10",
        "tractCos11",
        "tractCos12",
        "tractCos13",
        "tractCos14",
        "tractCos15",
        "tractCos16",
        "lipBaffle",
        "thermalHz",
        "vowelTbXx",
        "vowelTbYy",
        "vowelTbXy",
        "vowelTbYx",
        "vowelTbXShift",
        "vowelTbYShift",
        "vowelJawScale",
        "vowelJawShift",
        "vowelLipRound",
        "vowelRootShift",
        "rhoticCurl",
    }
)

V5_COSINE_KEYS: frozenset[str] = frozenset(f"tractCos{k}" for k in range(1, 17))
V5_AFFINE_KEYS: frozenset[str] = frozenset(
    {
        "vowelTbXx",
        "vowelTbYy",
        "vowelTbXy",
        "vowelTbYx",
        "vowelTbXShift",
        "vowelTbYShift",
        "vowelJawScale",
        "vowelJawShift",
        "vowelLipRound",
        "vowelRootShift",
        "rhoticCurl",
    }
)
PROSODY_KEYS: frozenset[str] = frozenset(
    {"f0Decl", "vowelDurScale", "endBreath", "f0Gain", "articZeta", "articSpeed", "overlap", "vowelSpace", "breathDyn", "breathSpan"}
)

# Full clean physical Chassis v5.2 basis (8-mode cosine + full 2x2 vowel affine +
# walls/bandwidth damping + side-cavity zeros + impedance area scales + female-capable glottal dynamics + F0 IQR gain).
LASER_STAGE1_KEYS: frozenset[str] = frozenset(
    {
        "pharynxScale",
        "oralScale",
        "tracheaScale",
        "nasalScale",
        "nasalCoupling",
        "pharynxAreaScale",
        "oralAreaScale",
        "oralAreaTaper",
        "lipAreaScale",
        "pharynxWallR",
        "oralWallR",
        "wallMassScale",
        "thermalLossScale",
        "thermalHz",
        "lipRadiation",
        "lipBaffle",
        "tracheaRad",
        "valleculaScale",
        "sphenoidScale",
        "mucosaR",
        "mucosaHz",
        "oralMucosa",
        "fossaScale",
        "fossaAreaScale",
        "fossaAsym",
        "tracheaAreaScale",
        "velumCoart",
        "larynxOffset",
        "epilarynx",
        "rootOffset",
        "tractCos1",
        "tractCos2",
        "tractCos3",
        "tractCos4",
        "tractCos5",
        "tractCos6",
        "tractCos7",
        "tractCos8",
        "tractCos9",
        "tractCos10",
        "tractCos11",
        "tractCos12",
        "tractCos13",
        "tractCos14",
        "tractCos15",
        "tractCos16",
        "vowelTbXx",
        "vowelTbYy",
        "vowelTbXy",
        "vowelTbYx",
        "vowelTbXShift",
        "vowelTbYShift",
        "vowelJawScale",
        "vowelLipRound",
        "rhoticCurl",
        "vowelSpace",
    }
)

LASER_ALL_KEYS: frozenset[str] = LASER_STAGE1_KEYS | frozenset(
    {
        "tension",
        "brightness",
        "breathiness",
        "oqDelta",
        "chinkScale",
        "zipperWedgeMs",
        "returnFilletMs",
        "skew2",
        "mucosalLag",
        "sheenScale",
        "sheenBandScale",
        "openAspLow",
        "openAspiration",
        "glottalNoiseScale",
        "jitterFloor",
        "shimmerFloor",
        "openSkew",
        "voicePoleHz",
        "phraseRough",
        "posteriorGap",
        "sourceDrift",
        "dpCouple",
        "onsetCouple",
        "effortSharp",
        "effortOq",
        "f0PerCm",
        "f0TiltCouple",
        "tailCreak",
        "returnJitter",
        "f0Decl",
        "vowelDurScale",
        "endBreath",
        "f0Gain",
        "articZeta",
        "articSpeed",
        "overlap",
        "teethNoiseScale",
        "constrictionNoiseScale",
        "sibilantBandScale",
        "tailOq",
        "oqDyn",
        "vowelSpace",
        "breathDyn",
        "breathSpan",
    }
)

MUFFLE_RISK_KEYS: frozenset[str] = frozenset(
    {
        "oralAreaScale",
        "lipAreaScale",
        "pharynxAreaScale",
        "larynxOffset",
        "velumBias",
        "breathiness",
        "roughness",
        "tbXOffset",
        "tbYOffset",
        "jawOffset",
        "lipProtOffset",
    }
)

WALL_DAMP_KEYS: frozenset[str] = frozenset(
    {"pharynxWallR", "oralWallR", "wallMassScale", "thermalLossScale", "thermalHz", "mucosaR", "mucosaHz", "oralMucosa"}
)

CLEAN_GLOTTAL_KEYS: frozenset[str] = frozenset(
    {
        "openAspiration",
        "openAspLow",
        "sheenScale",
        "sheenBandScale",
        "chinkScale",
        "posteriorGap",
        "f0TiltCouple",
        "returnJitter",
        "returnFilletMs",
        "zipperWedgeMs",
        "openSkew",
        "voicePoleHz",
        "phraseRough",
        "jitterFloor",
        "shimmerFloor",
        "teethNoiseScale",
        "constrictionNoiseScale",
        "sibilantBandScale",
        "tailOq",
        "oqDyn",
        "vowelSpace",
        "breathDyn",
        "breathSpan",
    }
)

# Decomposed 3-Block Subspaces (28-34D each -> ~2.7x denser CMA-ES coverage than flat 81D!):
# Block 1: Global vocal-tract geometry, walls/oralMucosa, side cavities, F1-F3 cosines (1..8) & vowel affine (32D)
BLOCK1_TRACT_KEYS: frozenset[str] = frozenset(
    {
        "pharynxScale",
        "oralScale",
        "tracheaScale",
        "nasalScale",
        "nasalCoupling",
        "pharynxAreaScale",
        "oralAreaScale",
        "oralAreaTaper",
        "lipAreaScale",
        "pharynxWallR",
        "oralWallR",
        "wallMassScale",
        "mucosaR",
        "mucosaHz",
        "oralMucosa",
        "valleculaScale",
        "fossaScale",
        "fossaAreaScale",
        "fossaAsym",
        "tracheaAreaScale",
        "velumCoart",
        "larynxOffset",
        "epilarynx",
        "rootOffset",
        "tractCos1",
        "tractCos2",
        "tractCos3",
        "tractCos4",
        "tractCos5",
        "tractCos6",
        "tractCos7",
        "tractCos8",
        "vowelTbXx",
        "vowelTbYy",
        "vowelTbXy",
        "vowelTbYx",
        "vowelTbXShift",
        "vowelTbYShift",
        "vowelJawScale",
        "vowelLipRound",
        "rhoticCurl",
        "vowelSpace",
    }
)

# Block 2: Glottal voice source, soft female closure/breathiness, F4-F6 cosines (9..16), lip/thermal radiation & prosody (36D)
BLOCK2_SOURCE_HI_KEYS: frozenset[str] = frozenset(
    {
        "tension",
        "brightness",
        "breathiness",
        "oqDelta",
        "chinkScale",
        "posteriorGap",
        "zipperWedgeMs",
        "returnFilletMs",
        "skew2",
        "mucosalLag",
        "sheenScale",
        "sheenBandScale",
        "openAspiration",
        "openAspLow",
        "glottalNoiseScale",
        "jitterFloor",
        "shimmerFloor",
        "openSkew",
        "voicePoleHz",
        "phraseRough",
        "sourceDrift",
        "dpCouple",
        "onsetCouple",
        "effortSharp",
        "effortOq",
        "f0PerCm",
        "f0TiltCouple",
        "tailCreak",
        "returnJitter",
        "lipRadiation",
        "lipBaffle",
        "thermalLossScale",
        "thermalHz",
        "tracheaRad",
        "tractCos9",
        "tractCos10",
        "tractCos11",
        "tractCos12",
        "tractCos13",
        "tractCos14",
        "tractCos15",
        "tractCos16",
        "teethNoiseScale",
        "constrictionNoiseScale",
        "sibilantBandScale",
        "f0Decl",
        "vowelDurScale",
        "endBreath",
        "f0Gain",
        "articZeta",
        "articSpeed",
        "overlap",
        "tailOq",
        "oqDyn",
        "vowelSpace",
        "breathDyn",
        "breathSpan",
    }
)

# Block 3 (96 kHz FDTD joint polish): highest-leverage tract + F3-F6 + glottal + prosody jointly (34D)
BLOCK3_POLISH_KEYS: frozenset[str] = frozenset(
    {
        "pharynxScale",
        "oralScale",
        "mucosaR",
        "oralMucosa",
        "wallMassScale",
        "pharynxWallR",
        "oralWallR",
        "fossaScale",
        "fossaAreaScale",
        "fossaAsym",
        "tracheaAreaScale",
        "velumCoart",
        "valleculaScale",
        "epilarynx",
        "larynxOffset",
        "lipRadiation",
        "lipBaffle",
        "thermalHz",
        "tractCos1",
        "tractCos2",
        "tractCos3",
        "tractCos4",
        "tractCos5",
        "tractCos6",
        "tractCos7",
        "tractCos8",
        "tractCos9",
        "tractCos10",
        "tractCos11",
        "tractCos12",
        "tension",
        "brightness",
        "oqDelta",
        "chinkScale",
        "posteriorGap",
        "returnFilletMs",
        "zipperWedgeMs",
        "skew2",
        "openSkew",
        "voicePoleHz",
        "jitterFloor",
        "shimmerFloor",
        "openAspiration",
        "openAspLow",
        "sheenScale",
        "sheenBandScale",
        "f0TiltCouple",
        "teethNoiseScale",
        "constrictionNoiseScale",
        "sibilantBandScale",
        "f0Gain",
        "tailOq",
        "oqDyn",
        "vowelSpace",
        "breathDyn",
        "breathSpan",
    }
)


def sample_realistic_v7_u(
    rng: np.random.Generator,
    n: int,
    sex: str,
    *,
    include_f0: bool = True,
) -> np.ndarray:
    """Sample diverse, high-naturalness Chassis v9-phys voices for Encoder & Forward Surrogate training.

    Samples only the active clean physical dimensions (`LASER_ALL_KEYS` + `f0Hz`), keeping
    noise/muffle-risk traps tight around v9-phys stock defaults, enforcing F0-coupled pharynx/oral
    length correlation, decaying high-order tract cosine modes, and mixing 3 tiers so the
    Differentiable Forward Surrogate learns crisp partial derivatives along every axis.
    """
    specs = all_specs(sex, include_f0=include_f0)
    d = len(specs)
    u_def = default_u(sex, include_f0=include_f0)
    z_def = u_to_z(u_def)

    active = np.array([s.key in LASER_ALL_KEYS for s in specs], dtype=bool)
    if include_f0:
        active[0] = True
    _NOISE_SMEAR_KEYS = frozenset(
        {"jitterFloor", "shimmerFloor", "returnJitter", "openAspiration", "openAspLow", "oralMucosa", "zipperWedgeMs", "returnFilletMs"}
    )
    dim_scale = np.zeros(d, dtype=np.float64)
    key_to_idx = {s.key: i for i, s in enumerate(specs)}
    for i, s in enumerate(specs):
        if not active[i]:
            continue
        if s.key in MUFFLE_RISK_KEYS or s.key in _NOISE_SMEAR_KEYS:
            dim_scale[i] = 0.42
        elif s.key == "tension" and sex == "female":
            dim_scale[i] = 0.90
        elif s.key in CLEAN_GLOTTAL_KEYS or s.key in WALL_DAMP_KEYS:
            dim_scale[i] = 1.05
        elif s.key in V5_COSINE_KEYS:
            mode_k = int(s.key[8:])
            dim_scale[i] = max(0.55, 1.10 - 0.035 * mode_k)
        elif s.key in PROSODY_KEYS:
            dim_scale[i] = 0.90
        elif s.key in V5_AFFINE_KEYS:
            dim_scale[i] = 0.85
        else:
            dim_scale[i] = 1.00

    n1 = int(round(n * 0.30))  # tight natural neighborhood
    n2 = int(round(n * 0.45))  # broad expressive speaker diversity
    n3 = n - n1 - n2           # targeted subspace & frontier perturbations

    z_all = np.repeat(z_def[None, :], n, axis=0)
    # Tier 1: tight natural neighborhood around v9-phys origin
    z_all[:n1] += rng.normal(0.0, 0.50, size=(n1, d)) * dim_scale[None, :]
    # Tier 2: broad expressive diversity
    z_all[n1 : n1 + n2] += rng.normal(0.0, 0.95, size=(n2, d)) * dim_scale[None, :]
    # Tier 3: sparse/subspace strong perturbations (teaches sharp Jacobian gradients!)
    block_masks = [
        np.array([s.key in BLOCK1_TRACT_KEYS for s in specs], dtype=bool),
        np.array([s.key in BLOCK2_SOURCE_HI_KEYS for s in specs], dtype=bool),
        np.array([s.key in CLEAN_GLOTTAL_KEYS or s.key in WALL_DAMP_KEYS for s in specs], dtype=bool),
        np.array([s.key in V5_COSINE_KEYS for s in specs], dtype=bool),
        np.array([s.key in V5_AFFINE_KEYS for s in specs], dtype=bool),
    ]
    for r in range(n3):
        bm = block_masks[r % len(block_masks)]
        # Small global background + strong subspace move
        dz = rng.normal(0.0, 0.28, size=d) * dim_scale
        dz[bm] = rng.normal(0.0, 1.25, size=int(bm.sum())) * dim_scale[bm]
        z_all[n1 + n2 + r] += dz

    if include_f0:
        # Broad realistic F0 coverage across the full sex register (before tract length coupling)
        u0 = rng.uniform(0.06, 0.94, size=n)
        z_all[:, 0] = u_to_z(u0)
        f0_vals = np.array([specs[0].decode(float(u)) for u in u0], dtype=np.float64)
        f0_ref = float(specs[0].default_for(sex))
        len_ratio = np.clip((f0_ref / np.maximum(f0_vals, 50.0)) ** 0.22, 0.90, 1.12)
    else:
        len_ratio = np.ones(n, dtype=np.float64)

    # Enforce anatomical F0-coupled pharynxScale/oralScale correlation so tract proportions stay human
    if "pharynxScale" in key_to_idx and "oralScale" in key_to_idx:
        ip, io = key_to_idx["pharynxScale"], key_to_idx["oralScale"]
        sp_p, sp_o = specs[ip], specs[io]
        zp_base = u_to_z(np.array([sp_p.encode(float(lr)) for lr in len_ratio], dtype=np.float64))
        zo_base = u_to_z(np.array([sp_o.encode(float(lr)) for lr in len_ratio], dtype=np.float64))
        common = rng.normal(0.0, 0.72, size=n)
        diff = rng.normal(0.0, 0.40, size=n)
        z_all[:, ip] = zp_base + common + 0.5 * diff
        z_all[:, io] = zo_base + common - 0.5 * diff

    # Lock inactive keys strictly to stock default
    z_all[:, ~active] = z_def[~active]
    u_all = np.clip(z_to_u(z_all), 0.01, 0.99)
    u_all[:, ~active] = u_def[~active]
    return u_all


_HI_COS_KEYS: frozenset[str] = frozenset(f"tractCos{k}" for k in range(9, 17))


def blend_profile(
    prof: dict[str, Any],
    sex: str,
    *,
    tract_strength: float = 1.0,
    source_strength: float = 0.50,
    hi_cos_strength: float | None = None,
    wall_strength: float | None = None,
    keep_rate: bool = False,
) -> dict[str, Any]:
    """Smoothly interpolate a cloned VoiceProfile toward the spoken baseline in normalized u-space.

    Keeping `tract_strength=1.0` preserves anatomical speaker identity (formant spacing / VTLN)
    while moderating `source_strength` (0.25..0.65), `hi_cos_strength`, and `wall_strength` preserves
    4.0+ UTMOS naturalness and low Whisper WER.
    """
    out: dict[str, Any] = {"base": prof.get("base", sex)}
    if "name" in prof:
        out["name"] = prof["name"]
    if "f0Hz" in prof:
        out["f0Hz"] = prof["f0Hz"]
    if "accent" in prof:
        out["accent"] = round(0.22 + source_strength * (float(prof["accent"]) - 0.22), 4)
    if keep_rate and "rate" in prof:
        out["rate"] = prof["rate"]
    for spec in TIMBRE_SPECS:
        if spec.key not in prof:
            continue
        if wall_strength is not None and spec.key in WALL_DAMP_KEYS:
            a = wall_strength
        elif hi_cos_strength is not None and spec.key in _HI_COS_KEYS:
            a = hi_cos_strength
        elif spec.key in TRACT_KEYS or (keep_rate and spec.key in PROSODY_KEYS):
            a = tract_strength
        else:
            a = source_strength
        u_def = spec.encode(spec.default_for(sex))
        u_src = spec.encode(float(prof[spec.key]))
        out[spec.key] = round(spec.decode(u_def + a * (u_src - u_def)), 5)
    for key, lo, hi, neut in V9_EXT_SPECS[:12]:
        if key not in prof:
            continue
        a = tract_strength if key.startswith("dyn") else source_strength
        out[key] = round(float(np.clip(neut + a * (float(prof[key]) - neut), lo, hi)), 5)
    if "phoneShift" in prof and isinstance(prof["phoneShift"], dict) and prof["phoneShift"]:
        ps_out: dict[str, dict[str, float]] = {}
        for ipa, shifts in prof["phoneShift"].items():
            if not isinstance(shifts, dict):
                continue
            sc = {k: round(float(v) * tract_strength, 4) for k, v in shifts.items() if abs(float(v) * tract_strength) >= 0.003}
            if sc:
                ps_out[ipa] = sc
        if ps_out:
            out["phoneShift"] = ps_out
    return out


# ---- Chassis v9 physical extensions (14D delta overlay around zero-neutral) ----
# Keeping 108D TIMBRE_SPECS intact preserves exact 108D compatibility with encoder_v9_wild.pt
# and v9/v10/v11 datasets (which all sit cleanly at v9_ext = zeros(14)).
V9_EXT_SPECS: tuple[tuple[str, float, float, float], ...] = (
    # (key, lo, hi, neutral)
    ("foldLengthScale",     0.65,  1.48,  1.0),   # 0: P0 fold geometry decoupled from BodyMix
    ("foldOpenPhaseBias",  -0.15,  0.15,  0.0),   # 1: P0 modal open phase offset decoupled from BodyMix
    ("glottalReturnAsym",  -0.48,  0.38,  0.0),   # 2: P1 closing-edge mucosal acceleration asym
    ("subglottalCouple",   -0.35,  0.90,  0.0),   # 3: P1 transglottal acoustic fold compliance
    ("chestTilt",          -0.58,  0.72,  0.0),   # 4: P1 torso 200 Hz / 750 Hz chest balance
    ("chestSubharm",        0.00,  0.34,  0.0),   # 5: P1 low-F0 alternating chest periodicity
    ("dynJawCos1",         -0.34,  0.34,  0.0),   # 6: P2 open-vs-close vowel cos(pi*u) (F1 & UTMOS)
    ("dynJawCos2",         -0.32,  0.32,  0.0),   # 7: P2 open-vs-close vowel cos(2pi*u)
    ("dynJawCos3",         -0.28,  0.28,  0.0),   # 8: P2 open-vs-close vowel cos(3pi*u)
    ("dynTbxCos1",         -0.32,  0.32,  0.0),   # 9: P2 front-vs-back vowel cos(pi*u)
    ("dynTbxCos2",         -0.30,  0.30,  0.0),   # 10: P2 front-vs-back vowel cos(2pi*u)
    ("dynOpenDamp",        -0.55,  1.25,  0.0),   # 11: P2 open-vowel pharyngeal/oral viscous BW
    ("roughnessDelta",      0.00,  0.095, 0.0),   # 12: P1 unlocked roughness > 0.015
    ("f0GainDelta",        -0.22,  0.08,  0.0),   # 13: P2 unlocked f0Gain down to 0.54
)
V9_EXT_DIM: int = len(V9_EXT_SPECS)
V9_EXT_KEYS: tuple[str, ...] = tuple(k for k, _, _, _ in V9_EXT_SPECS)
V9_EXT_BOUNDS: tuple[tuple[float, float], ...] = tuple((lo - neut, hi - neut) for _, lo, hi, neut in V9_EXT_SPECS)
V9_EXT_SCALES: np.ndarray = np.array([max(abs(lo - neut), abs(hi - neut)) for _, lo, hi, neut in V9_EXT_SPECS], dtype=np.float32)


def encode_v9_ext_norm(v9_delta: np.ndarray | list[float]) -> np.ndarray:
    """Normalize 14D raw Chassis v9 delta vector roughly into [-1, 1] with 0.0 = exact neutral."""
    v = np.asarray(v9_delta, dtype=np.float32)
    return v / np.maximum(V9_EXT_SCALES, 1e-6)


def apply_v9_ext_to_profile(prof: dict[str, Any], v9_delta: np.ndarray | list[float] | None) -> dict[str, Any]:
    """Apply 14D Chassis v9 P0/P1/P2 physical deltas cleanly on top of a VoiceProfile dict."""
    if v9_delta is None:
        return prof
    v = np.asarray(v9_delta, dtype=np.float64)
    if len(v) != V9_EXT_DIM or float(np.max(np.abs(v))) < 1e-4:
        return prof
    out = dict(prof)
    for i, (key, lo, hi, neut) in enumerate(V9_EXT_SPECS[:12]):
        dv = float(np.clip(v[i], V9_EXT_BOUNDS[i][0], V9_EXT_BOUNDS[i][1]))
        if abs(dv) > 1e-4:
            out[key] = round(float(np.clip(neut + dv, lo, hi)), 5)
    dr = float(np.clip(v[12], V9_EXT_BOUNDS[12][0], V9_EXT_BOUNDS[12][1]))
    if dr > 1e-4:
        r0 = float(out.get("roughness", 0.0))
        out["roughness"] = round(float(np.clip(r0 + dr, 0.0, 0.12)), 5)
    dfg = float(np.clip(v[13], V9_EXT_BOUNDS[13][0], V9_EXT_BOUNDS[13][1]))
    if abs(dfg) > 1e-4:
        fg0 = float(out.get("f0Gain", 1.0))
        out["f0Gain"] = round(float(np.clip(fg0 + dfg, 0.54, 1.42)), 5)
    return out


def extract_v9_ext_from_profile(prof: dict[str, Any]) -> np.ndarray:
    """Extract 14D Chassis v9 delta vector from a profile (0.0 for absent neutral fields)."""
    out = np.zeros(V9_EXT_DIM, dtype=np.float64)
    for i, (key, lo, hi, neut) in enumerate(V9_EXT_SPECS[:12]):
        if key in prof:
            out[i] = float(np.clip(float(prof[key]) - neut, V9_EXT_BOUNDS[i][0], V9_EXT_BOUNDS[i][1]))
    if "roughness" in prof:
        # Approximate extra above baseline 0.015 if > 0.015
        r = float(prof["roughness"])
        if r > 0.015:
            out[12] = float(np.clip(r - 0.015, V9_EXT_BOUNDS[12][0], V9_EXT_BOUNDS[12][1]))
    if "f0Gain" in prof:
        fg = float(prof["f0Gain"])
        if fg < 0.76:
            out[13] = float(np.clip(fg - 0.76, V9_EXT_BOUNDS[13][0], V9_EXT_BOUNDS[13][1]))
    return out


# ---- Unlocked F1 & Wide-Tract Physical Extensions (12D delta overlay around zero-neutral) ----
# All 12 targets are EXISTING physical parameters in crates/chimera/src/voice/profile.rs whose
# legacy 108D param_space boxes were too tight to reach human F1 (480-660 Hz) and full +/-0.35
# cosine modes. Keeping them as an additive zero-neutral overlay preserves exact compatibility
# with all 14,400 legacy v9/v10/v11/v12 pure-physical synthetic voices (f1_ext = zeros(12)).
F1_EXT_SPECS: tuple[tuple[str, float, float, float, float, float], ...] = (
    # (profile_key, lo_delta, hi_delta, clamp_lo, clamp_hi, default_base)
    ("pharynxAreaScale", -0.36,  0.38,  0.55, 1.72, 1.0),   # 0: pharynx area unlock
    ("oralAreaScale",    -0.32,  0.48,  0.55, 1.72, 1.0),   # 1: oral area unlock (raises F1!)
    ("lipAreaScale",     -0.34,  0.54,  0.50, 1.80, 1.0),   # 2: lip area unlock (raises F1!)
    ("mucosaR",          -0.25,  1.30,  0.20, 2.40, 1.0),   # 3: 650 Hz pharyngeal damper unload
    ("oralMucosa",       -0.18,  0.16,  0.00, 0.38, 0.0),   # 4: oral mucosa damping unlock
    ("vowelJawShift",    -0.18,  0.42, -0.25, 0.45, 0.0),   # 5: dynamic vowel jaw F1 unlock
    ("jawOffset",        -0.18,  0.26, -0.24, 0.28, 0.0),   # 6: static jaw F1 unlock
    ("lipProtOffset",    -0.26,  0.26, -0.30, 0.30, 0.0),   # 7: lip retraction F1/F2 unlock
    ("tractCos1",        -0.24,  0.24, -0.35, 0.35, 0.0),   # 8: full +/-0.35 tractCos1
    ("tractCos2",        -0.22,  0.22, -0.35, 0.35, 0.0),   # 9: full +/-0.35 tractCos2
    ("tractCos3",        -0.20,  0.20, -0.35, 0.35, 0.0),   # 10: full +/-0.35 tractCos3
    ("tractCos4",        -0.20,  0.20, -0.35, 0.35, 0.0),   # 11: full +/-0.35 tractCos4
)
F1_EXT_DIM: int = len(F1_EXT_SPECS)
F1_EXT_KEYS: tuple[str, ...] = tuple(k for k, _, _, _, _, _ in F1_EXT_SPECS)
F1_EXT_BOUNDS: tuple[tuple[float, float], ...] = tuple((lo, hi) for _, lo, hi, _, _, _ in F1_EXT_SPECS)
F1_EXT_SCALES: np.ndarray = np.array([max(abs(lo), abs(hi)) for _, lo, hi, _, _, _ in F1_EXT_SPECS], dtype=np.float32)


def encode_f1_ext_norm(f1_delta: np.ndarray | list[float]) -> np.ndarray:
    """Normalize 12D raw F1-unlock delta vector into [-1, 1] with 0.0 = exact neutral."""
    v = np.asarray(f1_delta, dtype=np.float32)
    return v / np.maximum(F1_EXT_SCALES, 1e-6)


def apply_f1_ext_to_profile(prof: dict[str, Any], f1_delta: np.ndarray | list[float] | None) -> dict[str, Any]:
    """Apply 12D unlocked F1/tract physical deltas on top of a VoiceProfile dict."""
    if f1_delta is None:
        return prof
    v = np.asarray(f1_delta, dtype=np.float64)
    if len(v) != F1_EXT_DIM or float(np.max(np.abs(v))) < 1e-4:
        return prof
    out = dict(prof)
    for i, (key, lo_d, hi_d, c_lo, c_hi, base_v) in enumerate(F1_EXT_SPECS):
        dv = float(np.clip(v[i], lo_d, hi_d))
        if abs(dv) > 1e-4:
            cur = float(out.get(key, base_v))
            out[key] = round(float(np.clip(cur + dv, c_lo, c_hi)), 5)
    return out


# ---- Chassis v10 (SIM-o) physical & prosodic extensions (8D zero-neutral delta overlay) ----
# All 8 targets map directly to Chassis v10 optional VoiceProfile fields (profile.rs slots 99..104 + planner).
# Keeping them zero-neutral maintains bit-identity and backward compatibility with v9/v12/v13 checkpoints.
V10_EXT_SPECS: tuple[tuple[str, float, float, float, float, float], ...] = (
    # (profile_key, lo_delta, hi_delta, clamp_lo, clamp_hi, default_base; for aspirationHz base is sex-dependent)
    ("aspirationHz",       -700.0, 1200.0, 950.0, 4400.0, 2100.0),  # 0: glottal aspiration bandpass center delta (M:1700, F:2500)
    ("voicedNoiseScale",     -0.65,   0.95,  0.30,   2.00,    1.0),  # 1: voiced fricative turbulence multiplier
    ("directivityDb",        -4.50,   4.50, -5.50,   5.50,    0.0),  # 2: off-axis 4.8 kHz high-shelf delta (dB)
    ("chestFreqHz",         -80.0,  110.0, 115.0,  320.0,  200.0),  # 3: torso chest shelf corner Hz (120..310)
    ("sonorantShadeScale",   -0.80,   0.60,  0.15,   1.70,    1.0),  # 4: sonorant closure sharpness / sheen shading multiplier
    ("glottalSlitScale",     -0.40,   0.65,  0.55,   1.75,    1.0),  # 5: independent glottic slit width multiplier
    ("stressedDurScale",     -0.22,   0.25,  0.76,   1.32,    1.0),  # 6: stressed-vs-unstressed vowel duration rhythm ratio
    ("rate",                 -0.22,   0.26,  0.74,   1.35,    1.0),  # 7: global speaking rate multiplier (around READING_RATE=0.86)
)
V10_EXT_DIM: int = len(V10_EXT_SPECS)
V10_EXT_KEYS: tuple[str, ...] = tuple(k for k, _, _, _, _, _ in V10_EXT_SPECS)
V10_EXT_BOUNDS: tuple[tuple[float, float], ...] = tuple((lo, hi) for _, lo, hi, _, _, _ in V10_EXT_SPECS)
V10_EXT_SCALES: np.ndarray = np.array([max(abs(lo), abs(hi)) for _, lo, hi, _, _, _ in V10_EXT_SPECS], dtype=np.float32)


def _v10_base_val(key: str, default_base: float, sex: str) -> float:
    if key == "aspirationHz":
        return 1700.0 if str(sex).lower().startswith("m") else 2500.0
    return default_base


def encode_v10_ext_norm(v10_delta: np.ndarray | list[float]) -> np.ndarray:
    """Normalize 8D raw Chassis v10 delta vector roughly into [-1, 1] with 0.0 = exact neutral."""
    v = np.asarray(v10_delta, dtype=np.float32)
    return v / np.maximum(V10_EXT_SCALES, 1e-6)


def apply_v10_ext_to_profile(
    prof: dict[str, Any],
    v10_delta: np.ndarray | list[float] | None,
    sex: str = "female",
) -> dict[str, Any]:
    """Apply 8D Chassis v10 physical & prosodic deltas cleanly on top of a VoiceProfile dict."""
    if v10_delta is None:
        return prof
    v = np.asarray(v10_delta, dtype=np.float64)
    if len(v) != V10_EXT_DIM or float(np.max(np.abs(v))) < 1e-4:
        return prof
    out = dict(prof)
    for i, (key, lo_d, hi_d, c_lo, c_hi, base_v) in enumerate(V10_EXT_SPECS):
        dv = float(np.clip(v[i], lo_d, hi_d))
        if abs(dv) > 1e-4:
            b0 = _v10_base_val(key, base_v, sex)
            cur = float(out.get(key, b0))
            out[key] = round(float(np.clip(cur + dv, c_lo, c_hi)), 5)
    return out


def extract_v10_ext_from_profile(prof: dict[str, Any], sex: str = "female") -> np.ndarray:
    """Extract 8D Chassis v10 delta vector from a profile (0.0 for absent neutral fields)."""
    out = np.zeros(V10_EXT_DIM, dtype=np.float64)
    for i, (key, lo_d, hi_d, _c_lo, _c_hi, base_v) in enumerate(V10_EXT_SPECS):
        if key in prof:
            b0 = _v10_base_val(key, base_v, sex)
            out[i] = float(np.clip(float(prof[key]) - b0, lo_d, hi_d))
    return out


