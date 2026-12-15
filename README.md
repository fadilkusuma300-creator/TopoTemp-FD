# TopoTemp-FD

**Topology-Aware Temporal Fault Diagnosis for Variable-Speed Synchronous Generator Stator Windings**

TopoTemp-FD jointly identifies stator-winding fault configurations and localizes the corresponding unordered endpoint pairs by combining record-level temporal evidence with a source-grounded device knowledge graph.

## Method overview

### Device knowledge graph

The fixed graph contains 51 entities and 81 canonical facts across seven node types and six relation families. The five computational relation families contribute 73 facts, expanded into 146 directed message-passing edges across ten directed relation types; the eight `observed-by` facts are retained as measurement provenance and excluded from message passing.

The relation-aware scorer updates the 24 insertion-point nodes and six fault-class nodes used by the endpoint-pair scorer. Their direct incoming neighborhoods contain 64 endpoint messages and six class-mechanism messages. Other graph facts preserve device-schema and provenance information but are not treated as multi-hop evidence in the one-layer scorer.

### Temporal evidence

Each time step contains twelve aligned channels: eight electrical measurements (`Ia_gen`, `Ib_gen`, `Ic_gen`, `Va_conv_gen`, `Vb_conv_gen`, `Vc_conv_genr`, `If_gen`, `I_np`), two periodic rotor-angle components, and two operating-condition variables (`G_Spd_ref`, `G_Torque`). `Time`, `fault`, and the dedicated fault-branch current `I_fault` are excluded from model inputs.

Records are partitioned before windowing. The default window length is 512 samples with a stride of 256; incomplete final windows are zero-padded and masked. A three-block residual TCN produces window representations, followed by masked window-level and record-level mean/max pooling to obtain a 256-dimensional record representation.

### Class-conditioned endpoint localization

An independent six-class head estimates the fault configuration. The location branch scores unordered endpoint pairs only within the training-supported candidate set for the corresponding fault class. The pair representation is permutation-invariant, using the endpoint sum, absolute difference, and element-wise product.

The two branches are optimized with a class-balanced joint negative log-likelihood. The same inverse-frequency class weights, estimated from the current training partition, are applied to the classification and conditional-location losses. No free task-weight coefficient is used. Validation weights are fixed from inner-train; final-model weights are recomputed from the full outer-development set.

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
│   ├── llm_knowledge_extract.py
│   ├── run_experiments.py
│   └── summarize_condition_groups.py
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

Optional dependencies:

- MultiRocket-Hydra: `pip install -e ".[ts]"`
- Document-candidate organization utility: `pip install -e ".[llm]"`

The document-candidate utility is separate from the model evaluation pipeline. Physical winding assignments and local topology are transcribed from the equipment documentation and checked against the fixed graph schema.

## Dataset

The evaluation uses the public **Generators-Dataset** (Tominaga et al., 2024; Zenodo DOI: `10.5281/zenodo.13685630`). Use the `GEN_2KVA_4_SALIENT_POLES_VARIABLE_SPEED` subset from repository commit `b091742bb802e675887cfc49b4cd6f8792e04a9e`.

Place the 618 Bench C CSV recordings in:

```text
data/raw/GEN_2KVA_4_SALIENT_POLES_VARIABLE_SPEED/
```

## Usage

### Build and inspect the fixed graph

```bash
python scripts/build_knowledge_graph.py --output-dir data/knowledge_graph
```

The command exports the canonical graph and reports the relation inventory, the 146 computational edges, the 30 scoring nodes, and their 70 direct incoming messages. It also reports the fixed degree-preserving rewiring control using topology seed 2026.

### Run the evaluation

Run the full model with the five common initialization seeds:

```bash
python scripts/run_experiments.py --model relation_aware_kg
```

Run the full comparison set:

```bash
python scripts/run_experiments.py --model all
```

The default seed protocol uses five common initialization seeds (`2026`–`2030`) for `tcn`, `tcn_44`, `attribute_only`, `attribute_endpoint_id`, `two_layer_gcn`, `rewired_kg`, and `relation_aware_kg`. Within each outer fold, the inner-split seed is `2026 + 100 × fold_index`; the model-selection initialization seed is `run_seed + 100 × fold_index`, shared across models in that fold. Joint and direct 44-class refitting use the next seed; other final fits retain the fold initialization seed. Other comparison models are run once under their fixed-point protocol. The rewired topology is held fixed at topology seed `2026` across its five model-initialization runs.

To run a selected model with explicit seeds:

```bash
python scripts/run_experiments.py --model tcn_44 --seeds 2026 2027 2028 2029 2030
python scripts/run_experiments.py --model xgboost_44
```

Each run writes a `MODEL_seedSEED.json` file containing the pooled out-of-fold predictions, fold-level split and candidate-coverage metadata, selected epochs or hyperparameters, and fold-specific class-weight metadata where weighting is used. A `MODEL_summary.json` file reports the mean and sample standard deviation across the runs supplied for that model; single-run comparison models retain a point estimate.

Summarize the four operating-condition exposure groups for the five TopoTemp-FD initialization runs:

```bash
python scripts/summarize_condition_groups.py \
    --predictions outputs/relation_aware_kg_seed2026.json \
                 outputs/relation_aware_kg_seed2027.json \
                 outputs/relation_aware_kg_seed2028.json \
                 outputs/relation_aware_kg_seed2029.json \
                 outputs/relation_aware_kg_seed2030.json \
    --output outputs/condition_groups_summary.json
```

## License

Released under the [MIT License](LICENSE).
