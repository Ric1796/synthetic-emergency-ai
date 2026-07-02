"""
gpm.py
Radiological dispersion based on the Gaussian Plume Model (GPM).

Methodological references:
  - Gifford (1961) — Pasquill-Gifford dispersion coefficients
  - Turner Workbook on Atmospheric Dispersion Estimates (1970)
  - IAEA EPR-METHOD (2019) — Emergency Preparedness and Response
  - ICRP Publication 74 — DCF for cloud immersion (adult)

Basic usage:
  from src.simulation.gpm import evaluar_estacion, get_stability_class

  clase = get_stability_class(wind_speed_ms=2.1, is_daytime=True, insolation='moderate')
  resultado = evaluar_estacion(
      id="REA_001",
      Q_Bq_s=5e8,
      lat_fuente=39.231, lon_fuente=-1.062,
      lat_estacion=39.310, lon_estacion=-1.005,
      v_viento_ms=2.1,
      dir_viento_deg=152.0,
      clase_estabilidad=clase,
  )
  print(resultado.tasa_dosis_uSv_h, resultado.eta_min)
"""

import math
from dataclasses import dataclass

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 1. PASQUILL-GIFFORD DISPERSION COEFFICIENTS
#    σy = a · x · (1 + b · x)^(-0.5)   [meters; x in meters]
#    σz varies by segment according to stability class (Slade 1968)
# ─────────────────────────────────────────────────────────────────────────────

_SY_PARAMS: dict[str, tuple[float, float]] = {
    'A': (0.22, 0.0001),
    'B': (0.16, 0.0001),
    'C': (0.11, 0.0001),
    'D': (0.08, 0.0001),
    'E': (0.06, 0.0001),
    'F': (0.04, 0.0001),
}

# Practical limit for σz (plume well-mixed within the mixing layer)
_SZ_MAX_M = 5_000.0


def sigma_y(x_m: float, clase: str) -> float:
    """Lateral standard deviation of the plume (m)."""
    a, b = _SY_PARAMS[clase]
    return a * x_m * (1.0 + b * x_m) ** -0.5


def sigma_z(x_m: float, clase: str) -> float:
    """Vertical standard deviation of the plume (m)."""
    if   clase == 'A': sz = 0.20  * x_m
    elif clase == 'B': sz = 0.12  * x_m
    elif clase == 'C': sz = 0.08  * x_m * (1.0 + 0.0002  * x_m) ** -0.5
    elif clase == 'D': sz = 0.06  * x_m * (1.0 + 0.0015  * x_m) ** -0.5
    elif clase == 'E': sz = 0.03  * x_m * (1.0 + 0.0003  * x_m) ** -1.0
    elif clase == 'F': sz = 0.016 * x_m * (1.0 + 0.0003  * x_m) ** -1.0
    else:
        raise ValueError(f"Clase de estabilidad no reconocida: '{clase}'. Usa A-F.")
    return min(sz, _SZ_MAX_M)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ATMOSPHERIC STABILITY CLASS DETERMINATION
#    Pasquill (1961) — table summarized by Turner (1970)
# ─────────────────────────────────────────────────────────────────────────────

_TABLA_DIA: dict[str, list[str]] = {
    #              u<2   2-3   3-5   5-6   >=6
    'strong':    ['A', 'A',  'B',  'C',  'C'],
    'moderate':  ['A', 'B',  'C',  'D',  'D'],
    'slight':    ['B', 'C',  'C',  'D',  'D'],
}

_TABLA_NOCHE: list[str] = ['F', 'F', 'E', 'D', 'D']  # u<2, 2-3, 3-5, 5-6, >=6

def _indice_viento(u: float) -> int:
    if u < 2:   return 0
    if u < 3:   return 1
    if u < 5:   return 2
    if u < 6:   return 3
    return 4


def get_stability_class(
    wind_speed_ms: float,
    is_daytime: bool = True,
    insolation: str = 'moderate',
) -> str:
    """
    Pasquill-Gifford stability class (A=very unstable … F=very stable).

    A-B: strong convection — plume disperses fast (safer far from source)
    D:   neutral conditions (strong wind or overcast)
    E-F: thermal inversion — high concentration (more dangerous far from source)

    Parameters
    ----------
    wind_speed_ms : wind speed in m/s
    is_daytime    : True = day, False = night
    insolation    : 'strong' | 'moderate' | 'slight'  (only relevant during day)
    """
    idx = _indice_viento(wind_speed_ms)
    if is_daytime:
        if insolation not in _TABLA_DIA:
            raise ValueError(f"insolation debe ser 'strong', 'moderate' o 'slight', no '{insolation}'")
        return _TABLA_DIA[insolation][idx]
    return _TABLA_NOCHE[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 3. GEOGRAPHIC GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance in meters between two geographic points (Haversine)."""
    R = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi    = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2.0 * R * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def azimut_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Azimuth (°) from point 1 towards point 2 (0=N, 90=E, 180=S, 270=W)."""
    dlon   = math.radians(lon2 - lon1)
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    y = math.sin(dlon) * math.cos(lat2_r)
    x = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(lat2_r) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def proyectar_en_pluma(
    dist_m: float,
    azimut_estacion: float,
    dir_viento_desde: float,
) -> tuple[float, float]:
    """
    Projects the station position onto the plume's reference frame.

    Meteorological convention: dir_viento_desde is where the wind is blowing
    FROM (e.g. 152° = wind blows from the NNW, plume travels towards SSE).

    Returns
    -------
    x_m : downwind distance (meters) — positive = downwind
    y_m : lateral offset (meters)
    """
    # The plume advances in the direction the wind is blowing towards
    dir_pluma = (dir_viento_desde + 180.0) % 360.0
    theta = math.radians(azimut_estacion - dir_pluma)
    x_m = dist_m * math.cos(theta)
    y_m = dist_m * math.sin(theta)
    return x_m, y_m


# ─────────────────────────────────────────────────────────────────────────────
# 4. GAUSSIAN PLUME MODEL (GPM)
#    With ground reflection (z=0) and source elevated at height H
#    χ(x,y,0) = Q/(π·σy·σz·u) · exp(-y²/2σy²) · exp(-H²/2σz²)
# ─────────────────────────────────────────────────────────────────────────────

def concentracion_gpm(
    Q_Bq_s: float,
    x_m: float,
    y_m: float,
    u_ms: float,
    clase: str,
    H_m: float = 10.0,
    fondo_Bq_m3: float = 0.0,
) -> float:
    """
    Ground-level (z=0) concentration per GPM with ground reflection.

    Parameters
    ----------
    Q_Bq_s      : source emission rate (Bq/s)
    x_m         : downwind distance (m) — must be > 0
    y_m         : lateral offset relative to the plume axis (m)
    u_ms        : wind speed in m/s
    clase       : Pasquill-Gifford stability class ('A'-'F')
    H_m         : effective release height (m); 0 = ground level
    fondo_Bq_m3 : radiological background level (Bq/m³)

    Returns
    -------
    Concentration in Bq/m³
    """
    if x_m <= 0.0 or u_ms <= 0.0:
        return fondo_Bq_m3

    sy = sigma_y(x_m, clase)
    sz = sigma_z(x_m, clase)

    # Lateral factor (gaussian distribution in y)
    f_lateral  = math.exp(-y_m ** 2 / (2.0 * sy ** 2))
    # Vertical factor with ground reflection (H=0 -> factor = 1, max at ground)
    f_vertical = math.exp(-H_m ** 2 / (2.0 * sz ** 2))

    chi = (Q_Bq_s / (math.pi * sy * sz * u_ms)) * f_lateral * f_vertical
    return fondo_Bq_m3 + max(chi, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. CONCENTRATION -> DOSE RATE CONVERSION
#    ICRP 74 DCF for cloud immersion, adult (reference mode)
#    Cs-137: ~1.8e-3 μSv/h per Bq/m³
#    I-131:  ~3.2e-3 μSv/h per Bq/m³
#    For an unspecified radionuclide mix, DCF_MIXTO is used as an estimate
# ─────────────────────────────────────────────────────────────────────────────

DCF_CS137  = 1.8e-3   # μSv/h per Bq/m³
DCF_I131   = 3.2e-3
DCF_MIXTO  = 2.0e-3   # conservative reference value for the mix

FONDO_NATURAL_uSv_h = 0.18   # typical radiological background in Spain (μSv/h)


def tasa_dosis_uSv_h(
    chi_Bq_m3: float,
    dcf: float = DCF_MIXTO,
    fondo_uSv_h: float = FONDO_NATURAL_uSv_h,
) -> float:
    """Effective dose rate in μSv/h from an air concentration."""
    return fondo_uSv_h + chi_Bq_m3 * dcf


# ─────────────────────────────────────────────────────────────────────────────
# 6. GROUND DEPOSITION (for NIO_Alimentos)
# ─────────────────────────────────────────────────────────────────────────────

V_DEP_SECA   = 1.0e-3   # m/s — Cs-137 dry, reference
V_DEP_HUMEDA = 1.0e-2   # m/s — with precipitation


def contaminacion_suelo_Bq_m2(
    chi_Bq_m3: float,
    tiempo_exposicion_s: float = 3_600.0,
    lluvia: bool = False,
    v_dep_seca: float = V_DEP_SECA,
    v_dep_humeda: float = V_DEP_HUMEDA,
) -> float:
    """
    Accumulated surface deposition in Bq/m².
    Deposition velocity model (dry/wet deposition velocity).
    """
    v_dep = v_dep_humeda if lluvia else v_dep_seca
    return chi_Bq_m3 * v_dep * tiempo_exposicion_s


def factor_depleccion(
    x_m: float,
    u_ms: float,
    clase: str,
    H_m: float = 10.0,
    lluvia: bool = False,
    v_dep_seca: float = V_DEP_SECA,
    v_dep_humeda: float = V_DEP_HUMEDA,
    n_pasos: int = 30,
) -> float:
    """
    Fraction of Q still airborne in the plume at distance x_m, after
    subtracting (approximate mass balance) what has already deposited
    on the ground upwind. Without this factor (default behaviour
    everywhere else in the module: equivalent to factor_depleccion=1.0
    always), the air concentration never decays due to deposition — with
    heavy rain and long travel distances this overestimates the remaining
    cloud, because material that falls to the ground
    (contaminacion_suelo_Bq_m2) is not subtracted from the plume that
    keeps advancing.

    Numerically integrates the classic plume depletion model
    (Van der Hoven; NRC Reg. Guide 1.111):
        dQ/dx = -Q(x) · vg · sqrt(2/π) / (u · σz(x)) · f_vertical(x, H)
    The integral is evaluated from x_m/n_pasos (not from 0): σz(0)=0 is a
    removable singularity of the model near the origin, not a physical effect.
    """
    if x_m <= 0.0 or u_ms <= 0.0:
        return 1.0
    v_dep = v_dep_humeda if lluvia else v_dep_seca
    xs = np.linspace(x_m / n_pasos, x_m, n_pasos)
    sz = np.array([sigma_z(xi, clase) for xi in xs])
    f_vert = np.exp(-(H_m ** 2) / (2.0 * sz ** 2))
    integrando = math.sqrt(2.0 / math.pi) * v_dep * f_vert / (u_ms * sz)
    integral = float(np.trapezoid(integrando, xs))
    return math.exp(-integral)


# ─────────────────────────────────────────────────────────────────────────────
# 7. PLUME ARRIVAL TIME (ETA)
# ─────────────────────────────────────────────────────────────────────────────

def eta_minutos(dist_m: float, u_ms: float) -> float:
    """
    Estimated arrival time of the plume front (minutes).
    The front travels at wind speed; dispersion does not outrun it.
    Returns inf if the station is upwind or wind speed is zero.
    """
    if u_ms <= 0.0:
        return float('inf')
    return (dist_m / u_ms) / 60.0


# ─────────────────────────────────────────────────────────────────────────────
# 8. FULL RESULT FOR A STATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ResultadoEstacion:
    """Full radiological evaluation of a REA station or locality."""
    id: str
    dist_m: float
    azimut_deg: float
    x_downwind_m: float          # distance along the plume axis (>0 = downwind)
    y_crosswind_m: float         # lateral offset from the axis
    sigma_y_m: float             # lateral dispersion at that point
    sigma_z_m: float             # vertical dispersion at that point
    concentracion_Bq_m3: float   # ground-level air concentration
    tasa_dosis_uSv_h: float      # effective dose rate
    contam_suelo_Bq_m2: float    # accumulated deposition over 1 hour
    eta_min: float               # minutes until the plume front arrives
    en_pluma: bool                # True if the station is within 2·σy of the axis
    clase_estabilidad: str


def evaluar_estacion(
    id: str,
    Q_Bq_s: float,
    lat_fuente: float,
    lon_fuente: float,
    lat_estacion: float,
    lon_estacion: float,
    v_viento_ms: float,
    dir_viento_deg: float,
    clase_estabilidad: str,
    H_m: float = 10.0,
    dcf: float = DCF_MIXTO,
    fondo_uSv_h: float = FONDO_NATURAL_uSv_h,
    fondo_Bq_m3: float = 0.0,
    lluvia: bool = False,
    tiempo_acum_s: float = 3_600.0,
    incluir_deposicion: bool = False,
) -> ResultadoEstacion:
    """
    Full radiological evaluation of a REA station or locality.

    Key parameters
    ----------------
    Q_Bq_s         : source emission rate (Bq/s)
    dir_viento_deg : meteorological direction the wind blows FROM (°)
    clase_estabilidad : use get_stability_class() to obtain it
    H_m            : effective stack/release height (m)
    dcf            : dose conversion factor (μSv/h per Bq/m³); see DCF_* constants
    lluvia         : True enables wet deposition (10x faster)
    tiempo_acum_s  : time window for computing ground contamination (s)
    incluir_deposicion : False by default (compatibility with the rest of
        the project, e.g. Identificacion_fuente/estimacion_q.py assumes
        concentration linear in Q with no depletion). If True, subtracts
        the accumulated deposition loss from Q up to each station
        (see factor_depleccion).

    Returns
    -------
    ResultadoEstacion with all computed physical and operational parameters.
    """
    dist  = haversine_m(lat_fuente, lon_fuente, lat_estacion, lon_estacion)
    az    = azimut_deg(lat_fuente, lon_fuente, lat_estacion, lon_estacion)
    x, y  = proyectar_en_pluma(dist, az, dir_viento_deg)

    if x > 0.0:
        sy    = sigma_y(x, clase_estabilidad)
        sz    = sigma_z(x, clase_estabilidad)
        Q_eff = Q_Bq_s
        if incluir_deposicion:
            Q_eff *= factor_depleccion(x, v_viento_ms, clase_estabilidad, H_m, lluvia)
        chi   = concentracion_gpm(Q_eff, x, y, v_viento_ms, clase_estabilidad, H_m, fondo_Bq_m3)
        dosis = tasa_dosis_uSv_h(chi, dcf, fondo_uSv_h)
        suelo = contaminacion_suelo_Bq_m2(chi, tiempo_acum_s, lluvia)
        eta   = eta_minutos(x, v_viento_ms)           # ETA along the plume axis
        en_p  = abs(y) <= 2.0 * sy
    else:
        sy = sz = chi = suelo = 0.0
        dosis = fondo_uSv_h
        eta   = float('inf')
        en_p  = False

    return ResultadoEstacion(
        id=id,
        dist_m=dist,
        azimut_deg=az,
        x_downwind_m=x,
        y_crosswind_m=y,
        sigma_y_m=sy,
        sigma_z_m=sz,
        concentracion_Bq_m3=chi,
        tasa_dosis_uSv_h=dosis,
        contam_suelo_Bq_m2=suelo,
        eta_min=eta,
        en_pluma=en_p,
        clase_estabilidad=clase_estabilidad,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 9. VECTORIZED (BATCH) EVALUATION
#    Same formulas as evaluar_estacion but over NumPy arrays.
#    Useful for evaluating hundreds of stations or a geographic grid
#    in a single operation instead of a Python loop.
# ─────────────────────────────────────────────────────────────────────────────

_CLASE_IDX: dict[str, int] = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5}
_AY_BATCH = np.array([0.22, 0.16, 0.11, 0.08, 0.06, 0.04])


def _haversine_batch(lat1: float, lon1: float,
                     lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    R = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = np.radians(lats2)
    dphi = np.radians(lats2 - lat1)
    dlambda = np.radians(lons2 - lon1)
    a = np.sin(dphi / 2) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2.0 * R * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def _azimut_batch(lat1: float, lon1: float,
                  lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    dlon = np.radians(lons2 - lon1)
    lat1_r = math.radians(lat1)
    lat2_r = np.radians(lats2)
    y = np.sin(dlon) * np.cos(lat2_r)
    x = math.cos(lat1_r) * np.sin(lat2_r) - math.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def _proyectar_batch(dists: np.ndarray, azimuts: np.ndarray,
                     dir_viento: float) -> tuple[np.ndarray, np.ndarray]:
    dir_pluma = (dir_viento + 180.0) % 360.0
    theta = np.radians(azimuts - dir_pluma)
    return dists * np.cos(theta), dists * np.sin(theta)


def _sigma_y_batch(x: np.ndarray, ci: np.ndarray) -> np.ndarray:
    return _AY_BATCH[ci] * x * (1.0 + 1e-4 * x) ** -0.5


def _sigma_z_batch(x: np.ndarray, ci: np.ndarray) -> np.ndarray:
    sz = np.select(
        [ci == 0, ci == 1, ci == 2, ci == 3, ci == 4, ci == 5],
        [
            0.20  * x,
            0.12  * x,
            0.08  * x * (1.0 + 0.0002 * x) ** -0.5,
            0.06  * x * (1.0 + 0.0015 * x) ** -0.5,
            0.03  * x * (1.0 + 0.0003 * x) ** -1.0,
            0.016 * x * (1.0 + 0.0003 * x) ** -1.0,
        ],
        default=0.06 * x,
    )
    return np.minimum(sz, _SZ_MAX_M)


def evaluar_estaciones_batch(
    ids: list[str],
    Q_Bq_s: float,
    lat_fuente: float,
    lon_fuente: float,
    lats: np.ndarray,
    lons: np.ndarray,
    v_viento_ms: float,
    dir_viento_deg: float,
    clase_estabilidad: str,
    H_m: float = 10.0,
    dcf: float = DCF_MIXTO,
    fondo_uSv_h: float = FONDO_NATURAL_uSv_h,
    fondo_Bq_m3: float = 0.0,
    lluvia: bool = False,
    tiempo_acum_s: float = 3_600.0,
    incluir_deposicion: bool = False,
) -> list[ResultadoEstacion]:
    """
    Vectorized version of evaluar_estacion: same formulas, all stations
    computed in a single NumPy pass.

    Parameters
    ----------
    ids               : list of station identifiers
    lats, lons        : arrays shape (N,) with station coordinates
    incluir_deposicion : see evaluar_estacion. False by default (no
        behaviour change for the rest of the project).
    All other parameters match evaluar_estacion (scalars).

    Returns
    -------
    List of ResultadoEstacion in the same order as ids/lats/lons.
    """
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    n = len(lats)
    ci = _CLASE_IDX.get(clase_estabilidad, 3)
    ci_arr = np.full(n, ci, dtype=np.intp)

    dists   = _haversine_batch(lat_fuente, lon_fuente, lats, lons)
    azimuts = _azimut_batch(lat_fuente, lon_fuente, lats, lons)
    xs, ys  = _proyectar_batch(dists, azimuts, dir_viento_deg)

    downwind = xs > 0.0
    x_safe   = np.where(downwind, np.maximum(xs, 1.0), 1.0)

    sy = np.where(downwind, _sigma_y_batch(x_safe, ci_arr), 0.0)
    sz = np.where(downwind, _sigma_z_batch(x_safe, ci_arr), 0.0)

    # Avoid division by zero upwind or with zero wind speed
    sy_safe = np.where(sy > 0.0, sy, 1.0)
    sz_safe = np.where(sz > 0.0, sz, 1.0)
    u_safe  = max(v_viento_ms, 1e-9)

    f_lat  = np.exp(-ys ** 2 / (2.0 * sy_safe ** 2))
    f_vert = np.exp(-H_m ** 2 / (2.0 * sz_safe ** 2))

    if incluir_deposicion:
        Q_eff = np.array([
            Q_Bq_s * factor_depleccion(float(xs[i]), v_viento_ms, clase_estabilidad, H_m, lluvia)
            if downwind[i] else Q_Bq_s
            for i in range(n)
        ])
    else:
        Q_eff = Q_Bq_s

    chi_gpm = np.maximum(Q_eff / (math.pi * sy_safe * sz_safe * u_safe) * f_lat * f_vert, 0.0)
    chi = np.where(downwind & (v_viento_ms > 0.0), chi_gpm + fondo_Bq_m3, fondo_Bq_m3)

    dosis = fondo_uSv_h + chi * dcf

    v_dep = V_DEP_HUMEDA if lluvia else V_DEP_SECA
    suelo = chi * v_dep * tiempo_acum_s

    eta = np.where(
        downwind & (v_viento_ms > 0.0),
        xs / v_viento_ms / 60.0,
        np.inf,
    )

    en_pluma = downwind & (np.abs(ys) <= 2.0 * sy)

    return [
        ResultadoEstacion(
            id=ids[i],
            dist_m=float(dists[i]),
            azimut_deg=float(azimuts[i]),
            x_downwind_m=float(xs[i]),
            y_crosswind_m=float(ys[i]),
            sigma_y_m=float(sy[i]),
            sigma_z_m=float(sz[i]),
            concentracion_Bq_m3=float(chi[i]),
            tasa_dosis_uSv_h=float(dosis[i]),
            contam_suelo_Bq_m2=float(suelo[i]),
            eta_min=float(eta[i]),
            en_pluma=bool(en_pluma[i]),
            clase_estabilidad=clase_estabilidad,
        )
        for i in range(n)
    ]
