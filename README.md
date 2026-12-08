# TopoTemp-FD

**Topology-Aware Temporal Fault Diagnosis for Variable-Speed Synchronous Generator Stator Windings**

`TopoTemp-FD` implements a joint stator-winding fault classification and unordered short-circuit endpoint localization framework that integrates multi-channel temporal evidence with a source-grounded fixed device knowledge graph.

## Method Overview

1. **Source-Grounded Device Knowledge Graph (`51 nodes`, `81 canonical facts`)**
   - Seven node types: `generator` (1), `phase` (3), `winding` (6), `insertion_point` (24: `D01`–`D24`), `fault_config` (6), `mechanism` (3), and `measurement` (8).
   - Six directed relation families: `part-of` (3), `belongs-to-phase` (6), `connected-to` (20), `insertion-point-of` (24), `associated-with-fault` (20), and `observed-by` (8 metadata facts excluded from message passing).
   - Bidirectional message passing over $E_{\text{mp}} = E_{\text{fact}} \cup E_{\text{fact}}^{-1}$ (`146` directed edges across `10` relation types) using a one-layer relation-aware attention encoder with residual connection and LayerNorm.
2. **Temporal Evidence Encoding**
   - Twelve-channel aligned input per time step: 8 electrical channels (`Ia_gen`, `Ib_gen`, `Ic_gen`, `Va_conv_gen`, `Vb_conv_gen`, `Vc_conv_genr`, `If_gen`, `I_np`), 2 periodic rotor-angle components (`sin(Ang_enc_cur)`, `cos(Ang_enc_cur)`), and 2 operating-condition channels (`G_Spd_ref`, `G_Torque`).
   - Strictly excludes `Time`, `fault`, and dedicated fault-branch current `I_fault`.
   - Record-level partitioning strictly precedes windowing (`512` samples, stride `256`, zero-padded tail masking). A 3-block residual TCN (64 channels, kernel size 5, dilations 1/2/4) followed by masked window-level (128-D) and record-level (256-D) mean/max pooling produces the shared record representation.
3. **Class-Conditioned Unordered Endpoint-Pair Diagnosis**
   - Independent six-class linear classification head (`L_type`).
   - Permutation-invariant endpoint-pair encoder over `[h_a + h_b, |h_a - h_b|, h_a * h_b]` (`192–128–64`, GELU, dropout `0.10`) and class-conditioned pair scorer over `[z_i, e_c, e_p, z_i * U(e_p)]` (`640–256–128–1`, GELU, dropout `0.20`), evaluated strictly within training-supported, physically compatible candidate sets (`L_loc`).
   - Joint objective: $L = L_{\text{type}} + \lambda_{\text{loc}} L_{\text{loc}}$ with $\lambda_{\text{loc}} = 0.20$.

## Repository Layout

```text
TopoTemp-FD/
├── configs/
│   └── default.yaml                  # Model, graph, training, and offline LLM configuration
├── data/
│   └── knowledge_graph/
│       ├── device_kg_nodes.json      # 51 canonical device entities
│       ├── device_kg_edges.json      # 81 canonical facts with source evidence
│       └── winding_topology.json     # D01-D24 winding assignments, terminals, and turn percentages
├── scripts/
│   ├── build_knowledge_graph.py      # Build, verify, and export KG and rewiring control
│   ├── llm_knowledge_extract.py      # Offline Qwen/Qwen3.8-27B candidate extraction and checks
│   ├── run_experiments.py            # Nine-fold leave-one-condition-out evaluation CLI
│   └── analyze_predictions.py        # Paired McNemar tests, per-fold & stratum diagnostics
└── src/
    └── topotemp_fd/
        ├── constants.py              # Bench C channel schema, fault classes, physical rules
        ├── data/                     # CSV loader, 52-D tabular features, LOCO & group splits
        ├── graph/                    # Fixed device KG and degree-preserving rewiring control
        ├── models/                   # Residual TCN, graph encoders, joint model, and baselines
        └── evaluation/               # Classification/location metrics, McNemar test, trainer
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Optional extras:
- Offline LLM document assistance: `pip install -e ".[llm]"`
- MultiRocket-Hydra baseline: `pip install -e ".[ts]"`

## Dataset Preparation (Bench C)

This project uses the publicly available **Generators-Dataset** (Tominaga et al., 2024; Zenodo DOI: `10.5281/zenodo.13685630`).

1. Download the Bench C archive (`GEN_2KVA_4_SALIENT_POLES_VARIABLE_SPEED`, 618 CSV recordings).
2. Extract the CSV files into:
   ```text
   data/raw/GEN_2KVA_4_SALIENT_POLES_VARIABLE_SPEED/
   ```

## Usage

### 1. Export and Audit the Fixed Device Knowledge Graph

```bash
python scripts/build_knowledge_graph.py --output-dir data/knowledge_graph
```

### 2. Run Nine-Fold Leave-One-Condition-Out Evaluation

Evaluate the full relation-aware KG model:
```bash
python scripts/run_experiments.py --model relation_aware_kg --seeds 2026
```

Evaluate comparison controls and baselines (`tcn_44`, `xgboost_44`, `attribute_only`, `attribute_endpoint_id`, `two_layer_gcn`, `rewired_kg`, `tcn`, `tcn_no_angle`, `tcn_no_condition`, `decision_tree`, `random_forest`, `xgboost`, `rbf_svm`, `1d_cnn`, `inception_time`, `litemv`, `temporal_transformer`, `multirocket_hydra`, or `all`):
```bash
python scripts/run_experiments.py --model tcn_44 --seeds 2026
python scripts/run_experiments.py --model attribute_endpoint_id --seeds 2026
python scripts/run_experiments.py --model all --seeds 2026
```

### 3. Run Post-Hoc Paired Statistical and Fold-Level Analysis

```bash
python scripts/analyze_predictions.py \
    --primary outputs/relation_aware_kg_seed2026.json \
    --compare outputs/tcn_44_seed2026.json outputs/attribute_only_seed2026.json outputs/attribute_endpoint_id_seed2026.json
```

## License

Released under the [MIT License](LICENSE).
