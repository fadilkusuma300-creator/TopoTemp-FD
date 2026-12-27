# TopoTemp-FD

**Topology-Aware Temporal Fault Diagnosis for Variable-Speed Synchronous Generator Stator Windings**

TopoTemp-FD jointly identifies stator-winding fault configurations and localizes the corresponding unordered endpoint pairs by combining record-level temporal evidence with a fixed device knowledge graph.

## Method overview

### Device knowledge graph

The fixed graph contains 51 entities and 81 canonical facts across seven node types and six relation families, constructed from the generator wiring diagrams and measurement specifications. The five computational relation families contribute 73 facts, expanded into 146 directed message-passing edges across ten directed relation types; the eight `observed-by` facts are retained as measurement provenance and excluded from message passing.

The one-layer relation-aware attention encoder updates the 24 insertion-point nodes and six fault-class nodes used by the endpoint-pair scorer. Their direct incoming neighborhoods contain 64 endpoint messages and six class-mechanism messages. Other graph facts preserve device hierarchy and provenance information without participating in one-hop message passing.

### Temporal evidence

Each time step contains twelve aligned channels: eight electrical measurements (`Ia_gen`, `Ib_gen`, `Ic_gen`, `Va_conv_gen`, `Vb_conv_gen`, `Vc_conv_genr`, `If_gen`, `I_np`), two periodic rotor-angle components (`sin`, `cos` of `Ang_enc_cur`), and two operating-condition variables (`G_Spd_ref`, `G_Torque`). `Time`, `fault`, and the dedicated fault-branch current `I_fault` are excluded from model inputs.

Records are partitioned before windowing. The default window length is 512 samples with a stride of 256; incomplete final windows are zero-padded and masked. A three-block residual TCN produces window representations, followed by masked window-level and record-level mean/max pooling to obtain a 256-dimensional record representation.

### Class-conditioned endpoint localization

An independent six-class head estimates the fault configuration. The location branch scores unordered endpoint pairs only within the training-supported, physically verified candidate set for the corresponding fault class. The pair representation is permutation-invariant, using the endpoint sum, absolute difference, and element-wise product.

The two branches are optimized with a class-balanced joint negative log-likelihood. The same inverse-frequency class weights, estimated from the current training partition, are applied to the classification and conditional-location losses. Validation weights are held fixed from inner-train; final-model weights are recomputed on the full outer-development set.

## Repository layout

```text
TopoTemp-FD/
├── configs/
│   └── default.yaml
├── data/
│   └── knowledge_graph/
│       ├── device_kg_nodes.json
│       ├── device_kg_edges.json
│       └── winding_topology.json
├── scripts/
│   ├── build_knowledge_graph.py
│   ├── run_experiments.py
│   ├── summarize_condition_groups.py
│   └── summarize_error_breakdown.py
└── src/
    └── topotemp_fd/
        ├── constants.py
        ├── data/
        ├── graph/
        ├── models/
        └── evaluation/
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Optional dependency for the MultiRocket-Hydra baseline:

```bash
pip install -e ".[ts]"
```

## Dataset

The evaluation uses the Bench C subset of the public **Generators-Dataset** (Tominaga et al., 2024; DOI: `10.1016/j.dib.2024.111018`). Obtain the `GEN_2KVA_4_SALIENT_POLES_VARIABLE_SPEED` directory from the source repository (`https://github.com/InnovaPower/MitDev-Eletrica`, commit `b091742bb802e675887cfc49b4cd6f8792e04a9e`).

Place the 618 Bench C CSV recordings in:

```text
data/raw/GEN_2KVA_4_SALIENT_POLES_VARIABLE_SPEED/
```

## Usage

### Build and inspect the fixed graph

```bash
python scripts/build_knowledge_graph.py --output-dir data/knowledge_graph
```

This exports the canonical device graph JSON files and prints the relation inventory (51 nodes, 81 canonical facts, 146 directed computational edges, 30 scoring nodes, and 70 direct incoming messages) along with the degree-preserving rewiring control summary for topology seed `2026`.

### Run the evaluation

Run TopoTemp-FD with the five initialization seeds (`2026`–`2030`):

```bash
python scripts/run_experiments.py --model relation_aware_kg
```

Run the full comparison suite:

```bash
python scripts/run_experiments.py --model all
```

By default, five initialization seeds (`2026`–`2030`) are used for `tcn`, `tcn_44`, `attribute_only`, `attribute_endpoint_id`, `two_layer_gcn`, `rewired_kg`, and `relation_aware_kg`, while other comparison models run once under their fixed configuration. Within each outer fold, the inner-split seed is `2026 + 100 × fold_index`, the selection seed is `run_seed + 100 × fold_index`, and the outer-development refit uses `selection_seed + 1` (with five-member `inception_time` offsetting members by `17 × member_index`). The rewired topology is held fixed at topology seed `2026` across its five model-initialization runs.

To run a specific model with custom seeds:

```bash
python scripts/run_experiments.py --model tcn_44 --seeds 2026 2027 2028 2029 2030
python scripts/run_experiments.py --model xgboost_44
```

Each run writes a `MODEL_seedSEED.json` file containing pooled out-of-fold predictions, fold metadata, selected epochs or hyperparameters, and class-weight summaries, together with a `MODEL_summary.json` aggregate file.

### Summarize operating-condition groups and error breakdown

Summarize the four operating-condition exposure groups across the five TopoTemp-FD runs:

```bash
python scripts/summarize_condition_groups.py \
    --predictions outputs/relation_aware_kg_seed2026.json \
                 outputs/relation_aware_kg_seed2027.json \
                 outputs/relation_aware_kg_seed2028.json \
                 outputs/relation_aware_kg_seed2029.json \
                 outputs/relation_aware_kg_seed2030.json \
    --output outputs/condition_groups_summary.json
```

Summarize the pooled error breakdown and row-normalized confusion matrix:

```bash
python scripts/summarize_error_breakdown.py \
    --predictions outputs/relation_aware_kg_seed2026.json \
                 outputs/relation_aware_kg_seed2027.json \
                 outputs/relation_aware_kg_seed2028.json \
                 outputs/relation_aware_kg_seed2029.json \
                 outputs/relation_aware_kg_seed2030.json \
    --output outputs/error_breakdown_summary.json
```

## License

Released under the [MIT License](LICENSE).
