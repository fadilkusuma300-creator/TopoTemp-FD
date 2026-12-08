"""Domain constants, Bench C channel definitions, and physical winding topology.

All physical winding definitions, terminal mappings, insertion-point turn
percentages, and Bench C measurement variable names follow the published
Generators-Dataset specification (Tominaga et al., 2024, Data in Brief 57:111018).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# Six observed stator winding fault configurations in Bench C.
FAULT_CLASSES: Tuple[str, ...] = (
    "AB",
    "AC",
    "INTERBRANCH_A",
    "INTERTURN_A",
    "INTERTURN_B",
    "INTERTURN_C",
)
FAULT_CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(FAULT_CLASSES)}

# Nine torque-speed operating conditions (TRQ in N*m, SPD in rad/s).
OPERATING_CONDITIONS: Tuple[Tuple[float, float], ...] = (
    (0.4, 150.0),
    (0.4, 377.0),
    (0.6, 200.0),
    (0.6, 300.0),
    (0.6, 377.0),
    (0.8, 377.0),
    (1.0, 350.0),
    (1.0, 377.0),
    (1.0, 400.0),
)

# Eight electrical measurement channels in canonical order:
#   [Ia, Ib, Ic, Va, Vb, Vc, If, Inp]
# Each entry maps a canonical symbol to accepted Bench C CSV header aliases.
ELECTRICAL_CHANNEL_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Ia", ("Ia_gen", "Ia", "IA_GEN")),
    ("Ib", ("Ib_gen", "Ib", "IB_GEN")),
    ("Ic", ("Ic_gen", "Ic", "IC_GEN")),
    ("Va", ("Va_conv_gen", "Va", "VA_CONV_GEN")),
    ("Vb", ("Vb_conv_gen", "Vb", "VB_CONV_GEN")),
    # Table 5 of Tominaga et al. (2024) spells phase-C converter-generator voltage as Vc_conv_genr.
    ("Vc", ("Vc_conv_genr", "Vc_conv_gen", "Vc", "VC_CONV_GEN")),
    ("If", ("If_gen", "If", "IF_GEN")),
    ("Inp", ("I_np", "Inp", "I_NP")),
)
ELECTRICAL_CHANNELS: Tuple[str, ...] = tuple(name for name, _ in ELECTRICAL_CHANNEL_ALIASES)

ANGLE_COLUMN_ALIASES: Tuple[str, ...] = ("Ang_enc_cur", "ANG_ENC_CUR")
SPEED_COLUMN_ALIASES: Tuple[str, ...] = ("G_Spd_ref", "G_SPD_REF")
TORQUE_COLUMN_ALIASES: Tuple[str, ...] = ("G_Torque", "G_TORQUE")
TIME_COLUMN_ALIASES: Tuple[str, ...] = ("Time", "TIME", "time")

# Columns explicitly excluded from all model inputs and feature extractors.
EXCLUDED_COLUMNS: Tuple[str, ...] = ("Time", "time", "fault", "FAULT", "I_fault", "I_FAULT")

# Twelve-channel input layout per time step:
#   0..7:  Ia, Ib, Ic, Va, Vb, Vc, If, Inp
#   8..9:  sin(Ang_enc_cur), cos(Ang_enc_cur)
#   10..11: G_Spd_ref, G_Torque
INPUT_CHANNEL_NAMES: Tuple[str, ...] = (
    "Ia",
    "Ib",
    "Ic",
    "Va",
    "Vb",
    "Vc",
    "If",
    "Inp",
    "sin_angle",
    "cos_angle",
    "G_Spd_ref",
    "G_Torque",
)
ELECTRICAL_INDICES: Tuple[int, ...] = tuple(range(8))
ANGLE_INDICES: Tuple[int, ...] = (8, 9)
CONDITION_INDICES: Tuple[int, ...] = (10, 11)
CONTINUOUS_STANDARDIZE_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11)

# Stator phases and six physical windings with terminal pairs (100% terminal -> 0% terminal).
PHASES: Tuple[str, ...] = ("PH_A", "PH_B", "PH_C")
WINDINGS: Tuple[Dict[str, str], ...] = (
    {"id": "W_A1", "phase": "PH_A", "terminals": "T01-T04"},
    {"id": "W_A2", "phase": "PH_A", "terminals": "T07-T10"},
    {"id": "W_B1", "phase": "PH_B", "terminals": "T02-T05"},
    {"id": "W_B2", "phase": "PH_B", "terminals": "T08-T11"},
    {"id": "W_C1", "phase": "PH_C", "terminals": "T03-T06"},
    {"id": "W_C2", "phase": "PH_C", "terminals": "T09-T12"},
)
WINDING_IDS: Tuple[str, ...] = tuple(w["id"] for w in WINDINGS)
WINDING_TO_IDX: Dict[str, int] = {wid: i for i, wid in enumerate(WINDING_IDS)}
WINDING_TO_PHASE: Dict[str, str] = {w["id"]: w["phase"] for w in WINDINGS}

# Twenty-four fault insertion points (D01-D24) with physical winding assignment
# and turn percentage along each winding (0% neutral-side terminal to 100% line-side terminal),
# transcribed from Tominaga et al. (2024), Fig. 8.
INSERTION_POINTS: Tuple[Dict[str, object], ...] = (
    # Phase A, Winding W_A1 (T01-T04), ascending turn percentage
    {"id": "D06", "winding": "W_A1", "phase": "PH_A", "turn_pct": 14.8},
    {"id": "D07", "winding": "W_A1", "phase": "PH_A", "turn_pct": 22.2},
    {"id": "D11", "winding": "W_A1", "phase": "PH_A", "turn_pct": 42.2},
    {"id": "D12", "winding": "W_A1", "phase": "PH_A", "turn_pct": 44.9},
    {"id": "D18", "winding": "W_A1", "phase": "PH_A", "turn_pct": 64.8},
    {"id": "D19", "winding": "W_A1", "phase": "PH_A", "turn_pct": 72.2},
    {"id": "D23", "winding": "W_A1", "phase": "PH_A", "turn_pct": 92.1},
    {"id": "D24", "winding": "W_A1", "phase": "PH_A", "turn_pct": 94.9},
    # Phase A, Winding W_A2 (T07-T10), ascending turn percentage
    {"id": "D01", "winding": "W_A2", "phase": "PH_A", "turn_pct": 0.46},
    {"id": "D04", "winding": "W_A2", "phase": "PH_A", "turn_pct": 12.5},
    {"id": "D09", "winding": "W_A2", "phase": "PH_A", "turn_pct": 29.6},
    {"id": "D10", "winding": "W_A2", "phase": "PH_A", "turn_pct": 32.4},
    {"id": "D13", "winding": "W_A2", "phase": "PH_A", "turn_pct": 50.0},
    {"id": "D16", "winding": "W_A2", "phase": "PH_A", "turn_pct": 61.6},
    {"id": "D21", "winding": "W_A2", "phase": "PH_A", "turn_pct": 79.6},
    {"id": "D22", "winding": "W_A2", "phase": "PH_A", "turn_pct": 82.4},
    # Phase B, Winding W_B2 (T08-T11), ascending turn percentage
    {"id": "D02", "winding": "W_B2", "phase": "PH_B", "turn_pct": 2.32},
    {"id": "D03", "winding": "W_B2", "phase": "PH_B", "turn_pct": 9.72},
    {"id": "D14", "winding": "W_B2", "phase": "PH_B", "turn_pct": 52.3},
    {"id": "D15", "winding": "W_B2", "phase": "PH_B", "turn_pct": 59.7},
    # Phase C, Winding W_C1 (T03-T06), ascending turn percentage
    {"id": "D05", "winding": "W_C1", "phase": "PH_C", "turn_pct": 12.9},
    {"id": "D08", "winding": "W_C1", "phase": "PH_C", "turn_pct": 25.0},
    {"id": "D17", "winding": "W_C1", "phase": "PH_C", "turn_pct": 62.5},
    {"id": "D20", "winding": "W_C1", "phase": "PH_C", "turn_pct": 74.1},
)

INSERTION_POINT_IDS: Tuple[str, ...] = tuple(f"D{i:02d}" for i in range(1, 25))
INSERTION_POINT_META: Dict[str, Dict[str, object]] = {
    str(item["id"]): dict(item) for item in INSERTION_POINTS
}

# Three general fault mechanism entities and their relation links.
MECHANISMS: Tuple[str, ...] = ("M_PHASE_PHASE", "M_INTERBRANCH", "M_INTERTURN")

FAULT_CONFIG_TO_MECHANISM: Dict[str, str] = {
    "AB": "M_PHASE_PHASE",
    "AC": "M_PHASE_PHASE",
    "INTERBRANCH_A": "M_INTERBRANCH",
    "INTERTURN_A": "M_INTERTURN",
    "INTERTURN_B": "M_INTERTURN",
    "INTERTURN_C": "M_INTERTURN",
}

# Fourteen mechanism-to-winding general associations (6 + 2 + 6 = 14).
MECHANISM_TO_WINDINGS: Dict[str, Tuple[str, ...]] = {
    "M_PHASE_PHASE": ("W_A1", "W_A2", "W_B1", "W_B2", "W_C1", "W_C2"),
    "M_INTERBRANCH": ("W_A1", "W_A2"),
    "M_INTERTURN": ("W_A1", "W_A2", "W_B1", "W_B2", "W_C1", "W_C2"),
}

# Measurement channel metadata links (observed-by: 8 facts, excluded from E_mp).
MEASUREMENT_TARGETS: Tuple[Tuple[str, str, str], ...] = (
    ("Ia", "PH_A", "Ia_gen"),
    ("Ib", "PH_B", "Ib_gen"),
    ("Ic", "PH_C", "Ic_gen"),
    ("Va", "PH_A", "Va_conv_gen"),
    ("Vb", "PH_B", "Vb_conv_gen"),
    ("Vc", "PH_C", "Vc_conv_genr"),
    ("If", "GENERATOR", "If_gen"),
    ("Inp", "GENERATOR", "I_np"),
)

NODE_TYPES: Tuple[str, ...] = (
    "generator",
    "phase",
    "winding",
    "insertion_point",
    "fault_config",
    "mechanism",
    "measurement",
)
NODE_TYPE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(NODE_TYPES)}

# First five canonical relation families form E_fact (73 edges); observed-by is metadata only.
FACT_RELATION_TYPES: Tuple[str, ...] = (
    "part-of",
    "belongs-to-phase",
    "connected-to",
    "insertion-point-of",
    "associated-with-fault",
)
ALL_RELATION_TYPES: Tuple[str, ...] = FACT_RELATION_TYPES + ("observed-by",)

# Ten directed computational relations in E_mp = E_fact U E_fact^{-1}.
MP_RELATION_TYPES: Tuple[str, ...] = FACT_RELATION_TYPES + tuple(
    f"inv:{rel}" for rel in FACT_RELATION_TYPES
)
MP_RELATION_TO_IDX: Dict[str, int] = {r: i for i, r in enumerate(MP_RELATION_TYPES)}


def canonicalize_pos_pair(ep1: str, ep2: str) -> Tuple[str, str]:
    """Return a canonical unordered endpoint pair sorted by ascending Dxx identifier."""
    a, b = ep1.strip().upper(), ep2.strip().upper()
    if a == b:
        raise ValueError(f"Short-circuit endpoint pair must have two distinct points, got ({a}, {b}).")
    if a not in INSERTION_POINT_META or b not in INSERTION_POINT_META:
        raise ValueError(f"Unknown insertion point in pair ({a}, {b}).")
    return (a, b) if a < b else (b, a)


def is_physically_compatible(fault_class: str, pair: Tuple[str, str]) -> bool:
    """Evaluate physical compatibility indicator kappa(c, p) using fixed winding topology.

    Rules:
      - AB: one endpoint in Phase A and one in Phase B
      - AC: one endpoint in Phase A and one in Phase C
      - INTERBRANCH_A: both endpoints in Phase A, in distinct windings (W_A1 and W_A2)
      - INTERTURN_{A,B,C}: both endpoints in the same physical winding of the corresponding phase
    """
    ep_a, ep_b = canonicalize_pos_pair(pair[0], pair[1])
    meta_a = INSERTION_POINT_META[ep_a]
    meta_b = INSERTION_POINT_META[ep_b]
    phase_a, phase_b = str(meta_a["phase"]), str(meta_b["phase"])
    winding_a, winding_b = str(meta_a["winding"]), str(meta_b["winding"])

    if fault_class == "AB":
        return {phase_a, phase_b} == {"PH_A", "PH_B"}
    if fault_class == "AC":
        return {phase_a, phase_b} == {"PH_A", "PH_C"}
    if fault_class == "INTERBRANCH_A":
        return phase_a == "PH_A" and phase_b == "PH_A" and winding_a != winding_b
    if fault_class == "INTERTURN_A":
        return phase_a == "PH_A" and phase_b == "PH_A" and winding_a == winding_b
    if fault_class == "INTERTURN_B":
        return phase_a == "PH_B" and phase_b == "PH_B" and winding_a == winding_b
    if fault_class == "INTERTURN_C":
        return phase_a == "PH_C" and phase_b == "PH_C" and winding_a == winding_b
    raise ValueError(f"Unsupported fault class: {fault_class}")


def get_winding_ordered_points() -> Dict[str, List[str]]:
    """Return insertion point IDs grouped by physical winding, ordered by ascending turn %."""
    grouped: Dict[str, List[Tuple[float, str]]] = {w: [] for w in WINDING_IDS}
    for item in INSERTION_POINTS:
        grouped[str(item["winding"])].append((float(item["turn_pct"]), str(item["id"])))
    return {
        w: [ep_id for _, ep_id in sorted(items, key=lambda x: x[0])]
        for w, items in grouped.items()
    }
