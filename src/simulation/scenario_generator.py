"""
scenario_generator.py  —  GPM physics + SINERGEIA temporal dataset
====================================================================
Contains the vectorized GPM dispersion model and two generators:

  generar_dataset()          -> static dataset (feeds src/gan)
  generar_dataset_temporal() -> predictive dataset (feeds src/classifier)

The temporal dataset adds a time dimension on top of the static one:
  - random t_obs: before or after the plume front arrives
  - dosis_actual can be at background level even if the plume is 15 min away
  - Targets: NIO_X_en_30min / NIO_X_en_60min (forecast, not current state)

References:
  - Gifford (1961), Turner Workbook (1970) — Pasquill-Gifford coefficients
  - ICRP Publication 74 — cloud immersion DCF, adult
  - PLABEN (RD 1546/2004) / IAEA GSG-2 / ICRP-63 — NIO thresholds
"""

import os

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS — identical to src/simulation/gpm.py to guarantee consistency
# ──────────────────────────────────────────────────────────────────────────────
FONDO_NAT   = 0.18       # µSv/h  — radiological background in Spain
DCF_MIXTO   = 2.0e-3     # µSv/h / (Bq/m³)  — ICRP-74, Cs-137/I-131 mix
MU_HORMIG   = 0.1        # cm⁻¹  — gamma attenuation in concrete
V_DEP_SECA  = 1.0e-3     # m/s   — dry deposition velocity
V_DEP_HUM   = 1.0e-2     # m/s   — wet deposition velocity
T_ACUM_S    = 3_600.0    # s     — accumulation window (1 hour)
SZ_MAX      = 5_000.0    # m     — mixing layer ceiling

# Pasquill-Gifford σy: σy = a·x·(1 + 1e-4·x)^(-0.5)  [index 0=A…5=F]
_AY = np.array([0.22, 0.16, 0.11, 0.08, 0.06, 0.04])

# ──────────────────────────────────────────────────────────────────────────────
# VECTORIZED GPM DISPERSION
# Formulas identical to gpm.py so the PINN and the dashboard share the
# same underlying physics.
# ──────────────────────────────────────────────────────────────────────────────

def _sy(x: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """Lateral σy (m). ci ∈ {0..5} = class A..F."""
    return _AY[ci] * x * (1.0 + 1e-4 * x) ** -0.5


def _sz(x: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """Vertical σz (m) with mixing-layer ceiling. Same as gpm.py."""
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
        default=0.06 * x,  # class D fallback (should never be used)
    )
    return np.minimum(sz, SZ_MAX)


def _chi(
    Q: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    H: np.ndarray,
) -> np.ndarray:
    """
    Ground-level concentration (z=0) — GPM with ground reflection.
    χ = Q / (π·σy·σz·u) · exp(−y²/2σy²) · exp(−H²/2σz²)
    """
    f_lat  = np.exp(-y ** 2 / (2.0 * sy ** 2))
    f_vert = np.exp(-H ** 2 / (2.0 * sz ** 2))
    return np.maximum(Q / (np.pi * sy * sz * u) * f_lat * f_vert, 0.0)


# ──────────────────────────────────────────────────────────────────────────────
# PER-ARCHETYPE GENERATOR
# ──────────────────────────────────────────────────────────────────────────────

def _arq(
    rng: np.random.Generator,
    n: int,
    Q_rng: tuple,
    x_rng: tuple,
    ci_arg,        # int -> fixed class; (lo, hi) -> rng.integers [lo, hi)
    u_rng: tuple,
    H_rng: tuple,
    lluvia_p: float,
) -> pd.DataFrame:
    """Computes n full GPM scenarios for one severity archetype."""
    Q   = rng.uniform(*Q_rng, n)
    x   = rng.uniform(*x_rng, n)
    ci  = (np.full(n, ci_arg, dtype=np.intp)
           if isinstance(ci_arg, int)
           else rng.integers(*ci_arg, size=n))
    u   = rng.uniform(*u_rng, n)
    H   = rng.uniform(*H_rng, n)
    esp = rng.uniform(0, 40, n)                   # cm of concrete (shielding)
    llu = rng.choice([0, 1], size=n,
                     p=[1.0 - lluvia_p, lluvia_p])
    hora = rng.integers(0, 24, n)                 # hour of day 0-23

    sy  = _sy(x, ci)
    sz  = _sz(x, ci)

    # Lateral position sampled as N(0, σy): ~68% within the gaussian width
    y   = rng.normal(0.0, 1.0, n) * sy

    chi   = _chi(Q, x, y, u, sy, sz, H)
    atten = np.exp(-MU_HORMIG * esp)               # Beer-Lambert
    dosis = FONDO_NAT + chi * DCF_MIXTO * atten
    v_dep = np.where(llu == 1, V_DEP_HUM, V_DEP_SECA)
    suelo = chi * v_dep * T_ACUM_S
    eta   = x / u / 60.0                           # minutes

    return pd.DataFrame({
        'Q_emision_Bq_s'      : Q,
        'x_downwind_m'        : x,
        'y_crosswind_m'       : y,
        'H_m'                 : H,
        'viento_u_ms'         : u,
        'clase_estabilidad'   : ci.astype(np.int8),
        'hora_del_dia'        : hora.astype(np.int8),
        'espesor_cm'          : esp,
        'lluvia'              : llu.astype(np.int8),
        'sigma_y_m'           : sy,
        'sigma_z_m'           : sz,
        'actividad_aire_Bq_m3': chi,
        'tasa_dosis_uSv_h'    : dosis,
        'contam_suelo_Bq_m2'  : suelo,
        'eta_min'             : eta,
    })


# ──────────────────────────────────────────────────────────────────────────────
# MAIN GENERATOR
# ──────────────────────────────────────────────────────────────────────────────

def generar_dataset(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """
    Seed dataset stratified across 5 severity archetypes.

    Archetype 0 — Normal/Background (20 %) : low Q, far, strong wind, A-C
    Archetype 1 — Pre-alert         (25 %) : mid Q, mid distance, B-D
    Archetype 2 — Iodine/Food       (20 %) : high Q + frequent rain, D-F
    Archetype 3 — Shelter           (20 %) : very high Q, close, calm, E-F
    Archetype 4 — Evacuation        (15 %) : max Q, very close, E-F

    Archetypes 3-4 model the release with a small H (0-30 m), representing
    containment failures (ground-level or low-height release), where the
    vertical factor exp(-H²/2σz²) ≈ 1.
    """
    rng = np.random.default_rng(seed)

    n0 = int(n * 0.20)
    n1 = int(n * 0.25)
    n2 = int(n * 0.20)
    n3 = int(n * 0.20)
    n4 = n - n0 - n1 - n2 - n3

    df = pd.concat([
        # Archetype 0 — Normal
        _arq(rng, n0,
             Q_rng=(1e5, 1e8),    x_rng=(2_000, 30_000),
             ci_arg=(0, 3),       u_rng=(4.0, 15.0),  H_rng=(20, 150),
             lluvia_p=0.10),

        # Archetype 1 — Pre-alert
        _arq(rng, n1,
             Q_rng=(1e8, 5e9),    x_rng=(1_000, 10_000),
             ci_arg=(1, 4),       u_rng=(2.0, 6.0),   H_rng=(10, 100),
             lluvia_p=0.20),

        # Archetype 2 — Iodine / Food
        _arq(rng, n2,
             Q_rng=(5e8, 5e10),   x_rng=(300, 3_000),
             ci_arg=(3, 6),       u_rng=(1.0, 4.0),   H_rng=(5, 50),
             lluvia_p=0.50),

        # Archetype 3 — Shelter
        _arq(rng, n3,
             Q_rng=(1e9, 5e11),   x_rng=(150, 1_200),
             ci_arg=(4, 6),       u_rng=(0.5, 2.0),   H_rng=(0, 30),
             lluvia_p=0.30),

        # Archetype 4 — Evacuation
        _arq(rng, n4,
             Q_rng=(5e9, 1e13),   x_rng=(100, 800),
             ci_arg=(4, 6),       u_rng=(0.3, 1.5),   H_rng=(0, 15),
             lluvia_p=0.20),

    ], ignore_index=True)

    # ── NIO labels ─────────────────────────────────────────────────────────
    # Sources: PLABEN (RD 1546/2004) · IAEA GSG-2 · ICRP-63
    #
    # NIO_Alerta_Temprana : dose > 1 µSv/h  (5x background; CSN reinforced monitoring)
    # NIO_Yodo            : [air] > 10 000 Bq/m³  (100 mGy thyroid; PLABEN Annex II)
    # NIO_Refugio         : dose > 200 µSv/h  (10 mSv avertable / 48 h)
    # NIO_Evacuacion      : dose > 1 000 µSv/h  (IAEA OIL1 urgent evacuation)
    # NIO_Alimentos       : ground > 2 000 Bq/m²  (IAEA OIL6 I-131; intake restriction)
    # NIO_Fuente          : Q > 1e11 Bq/s  (indicator of partial core melt)
    df['NIO_Alerta_Temprana'] = (df['tasa_dosis_uSv_h']      >      1.0).astype(int)
    df['NIO_Yodo']            = (df['actividad_aire_Bq_m3']  > 10_000.0).astype(int)
    df['NIO_Refugio']         = (df['tasa_dosis_uSv_h']      >    200.0).astype(int)
    df['NIO_Evacuacion']      = (df['tasa_dosis_uSv_h']      >  1_000.0).astype(int)
    df['NIO_Alimentos']       = (df['contam_suelo_Bq_m2']    >  2_000.0).astype(int)
    df['NIO_Fuente']          = (df['Q_emision_Bq_s']        >    1e11 ).astype(int)

    # Alias for compatibility with src/pinn (which uses 'distancia_m')
    df['distancia_m'] = df['x_downwind_m']

    return df


# ──────────────────────────────────────────────────────────────────────────────
# TEMPORAL DATASET (future NIO forecast)
# ──────────────────────────────────────────────────────────────────────────────

_UMBRALES = {
    'NIO_Alerta_Temprana':  1.0,
    'NIO_Refugio':        200.0,
    'NIO_Evacuacion':   1_000.0,
    'NIO_Yodo':        10_000.0,   # Bq/m³
    'NIO_Alimentos':    2_000.0,   # Bq/m²
}

HORIZONTES_MIN = (30, 60)


def generar_dataset_temporal(
    n: int = 20_000,
    seed: int = 42,
    horizontes_min: tuple = HORIZONTES_MIN,
) -> pd.DataFrame:
    """
    Generates n temporal scenarios for the predictive classifier.

    For each base scenario:
      t_obs ~ Uniform(0, 2*eta_min)
      If t_obs < eta_min: dosis_actual = background  (plume hasn't arrived yet)
      If t_obs >= eta_min: dosis_actual = GPM(x) (plume present)

    Targets: NIO_X_en_30min and NIO_X_en_60min for X in {Alerta, Refugio,
             Evacuacion, Yodo, Alimentos} + NIO_Fuente (static).

    Features: only variables observable in production (no Q, no H).
    """
    rng = np.random.default_rng(seed)

    df_base   = generar_dataset(n, seed)
    eta_min   = df_base['eta_min'].values
    dosis_gpm = df_base['tasa_dosis_uSv_h'].values
    chi_gpm   = df_base['actividad_aire_Bq_m3'].values
    u         = df_base['viento_u_ms'].values
    x         = df_base['x_downwind_m'].values
    esp       = df_base['espesor_cm'].values
    llu       = df_base['lluvia'].values
    ci        = df_base['clase_estabilidad'].values.astype(np.intp)

    t_obs        = rng.uniform(0.0, 2.0 * eta_min)
    pluma_llegada = t_obs >= eta_min
    dosis_actual  = np.where(pluma_llegada, dosis_gpm, FONDO_NAT)
    eta_restante  = np.maximum(eta_min - t_obs, 0.0)

    out = pd.DataFrame({
        'dosis_actual_uSv_h': dosis_actual,
        'eta_restante_min':   eta_restante,
        'viento_u_ms':        u,
        'clase_estabilidad':  ci.astype(np.int8),
        'hora_del_dia':       df_base['hora_del_dia'].values,
        'distancia_m':        x,
        'espesor_cm':         esp,
        'lluvia':             llu.astype(np.int8),
    })

    v_dep = np.where(llu == 1, V_DEP_HUM, V_DEP_SECA)

    for dt in horizontes_min:
        sufijo       = f'_{dt}min'
        llegara      = (t_obs + dt) >= eta_min
        dosis_futura = np.where(llegara, dosis_gpm, FONDO_NAT)
        chi_futura   = np.where(llegara, chi_gpm,   0.0)
        t_exp_s      = np.where(
            llegara,
            np.minimum((t_obs + dt - eta_min) * 60.0, T_ACUM_S),
            0.0,
        )
        suelo_futura = chi_futura * v_dep * t_exp_s

        out[f'NIO_Alerta_Temprana{sufijo}'] = (dosis_futura > _UMBRALES['NIO_Alerta_Temprana']).astype(int)
        out[f'NIO_Refugio{sufijo}']         = (dosis_futura > _UMBRALES['NIO_Refugio']).astype(int)
        out[f'NIO_Evacuacion{sufijo}']      = (dosis_futura > _UMBRALES['NIO_Evacuacion']).astype(int)
        out[f'NIO_Yodo{sufijo}']            = (chi_futura   > _UMBRALES['NIO_Yodo']).astype(int)
        out[f'NIO_Alimentos{sufijo}']       = (suelo_futura > _UMBRALES['NIO_Alimentos']).astype(int)

    out['NIO_Fuente'] = df_base['NIO_Fuente'].values
    return out


# ──────────────────────────────────────────────────────────────────────────────
# DIRECT EXECUTION — generates both datasets:
#   data/seed_scenarios.csv      -> used by the GAN (pipeline step 3)
#   data/temporal_scenarios.csv  -> used by src/classifier (pipeline step 5)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    from src.config import DATA_DIR, SEED_SCENARIOS_CSV, TEMPORAL_SCENARIOS_CSV

    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Static dataset (physical seed for the GAN)
    print("Generando dataset semilla SINERGEIA (GPM)...")
    df_seed = generar_dataset(10_000)
    df_seed.to_csv(SEED_SCENARIOS_CSV, index=False)
    print(f"  Guardado: {SEED_SCENARIOS_CSV}  ({len(df_seed):,} escenarios)")

    # 2. Temporal dataset (for the predictive classifier)
    print("\nGenerando dataset temporal SINERGEIA...")
    df_temp = generar_dataset_temporal(n=20_000)
    df_temp.to_csv(TEMPORAL_SCENARIOS_CSV, index=False)

    print(f"\n{'='*60}")
    print("   SINERGEIA - Dataset Temporal (prediccion NIO futura)")
    print(f"{'='*60}")
    print(f"Escenarios: {len(df_temp):,}  |  Features: 8  |  Horizontes: {HORIZONTES_MIN} min")
    print()
    print(f"  {'NIO':<28} {'30 min':>8} {'60 min':>8}  (% activos)")
    print(f"  {'-'*48}")
    for nio in ['NIO_Alerta_Temprana', 'NIO_Refugio', 'NIO_Evacuacion', 'NIO_Yodo', 'NIO_Alimentos']:
        p30 = df_temp[f'{nio}_30min'].mean()
        p60 = df_temp[f'{nio}_60min'].mean()
        print(f"  {nio:<28} {p30:>7.1%} {p60:>7.1%}")
    print(f"  {'NIO_Fuente':<28} {'---':>8} {df_temp['NIO_Fuente'].mean():>7.1%}  (estatico)")
    print(f"{'='*60}")
    print(f"  Guardado: {TEMPORAL_SCENARIOS_CSV}")
