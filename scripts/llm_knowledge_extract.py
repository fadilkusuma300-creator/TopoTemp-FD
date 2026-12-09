"""Offline LLM-assisted text candidate extraction and ontology verification.

Uses Qwen/Qwen3.8-27B (Hugging Face revision 1d4bf0f) with 4-bit NF4 quantization,
double quantization, bfloat16 compute, disabled thinking mode, and greedy decoding
(max 2048 tokens) as an offline documentation helper to propose candidate entities
and `associated-with-fault` mechanism links from technical texts.

Physical winding topology (`part-of`, `belongs-to-phase`, `connected-to`,
`insertion-point-of`) is transcribed directly from equipment diagrams rather than
inferred from text. Every text candidate retains its source document, evidence span,
and verbatim excerpt and undergoes ontology, relation-direction, and winding
compatibility verification prior to graph inclusion.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from topotemp_fd.constants import (  # noqa: E402
    FAULT_CONFIG_TO_MECHANISM,
    MECHANISM_TO_WINDINGS,
)

SYSTEM_PROMPT = (
    "You are an electrical-machine documentation assistant. Extract only explicit "
    "fault-configuration, fault-mechanism, and stator-winding associations grounded "
    "in the supplied text excerpt. Return a JSON array of objects with keys: "
    "'source', 'relation', 'target', 'source_doc', 'evidence_location', 'verbatim_excerpt'. "
    "Restrict 'relation' strictly to 'associated-with-fault'."
)


def verify_text_candidates(candidates: List[Dict[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    """Filter text-derived candidate triples against ontology types, direction, and provenance."""
    accepted: List[Dict[str, str]] = []
    rejected: List[Dict[str, str]] = []
    seen = set()

    for item in candidates:
        src = str(item.get("source", "")).strip()
        rel = str(item.get("relation", "")).strip()
        dst = str(item.get("target", "")).strip()
        evidence = str(item.get("verbatim_excerpt", "")).strip()
        evidence_loc = str(item.get("evidence_location", "")).strip()
        source_doc = str(item.get("source_doc", "")).strip()

        valid_provenance = bool(evidence and evidence_loc and source_doc)
        valid_relation = rel == "associated-with-fault"
        valid_direction = (
            (src in FAULT_CONFIG_TO_MECHANISM and FAULT_CONFIG_TO_MECHANISM[src] == dst)
            or (src in MECHANISM_TO_WINDINGS and dst in MECHANISM_TO_WINDINGS[src])
        )

        triple = (src, rel, dst)
        if valid_provenance and valid_relation and valid_direction and triple not in seen:
            seen.add(triple)
            accepted.append(item)
        else:
            rejected.append(item)

    return {"accepted": accepted, "rejected": rejected}


def run_llm_extraction(
    passages: List[Dict[str, str]],
    llm_cfg: Dict[str, object],
) -> List[Dict[str, str]]:
    """Run offline quantized Qwen3.8-27B extraction over supplied documentation passages."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(llm_cfg["load_in_4bit"]),
        bnb_4bit_quant_type=str(llm_cfg["bnb_4bit_quant_type"]),
        bnb_4bit_use_double_quant=bool(llm_cfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=getattr(torch, str(llm_cfg["bnb_4bit_compute_dtype"])),
    )

    model_id = str(llm_cfg["model_id"])
    revision = str(llm_cfg["revision"])

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()

    proposals: List[Dict[str, str]] = []
    for passage in passages:
        user_msg = (
            f"Source document: {passage['source_doc']}\n"
            f"Location: {passage['evidence_location']}\n"
            f"Excerpt:\n{passage['text']}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=bool(llm_cfg["enable_thinking"]),
        ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=bool(llm_cfg["do_sample"]),
                max_new_tokens=int(llm_cfg["max_new_tokens"]),
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        decoded = processor.decode(gen_tokens, skip_special_tokens=True).strip()

        start = decoded.find("[")
        end = decoded.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(decoded[start : end + 1])
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                proposals.extend(parsed)
    return proposals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline LLM candidate extraction and ontology verification."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument(
        "--passages-json",
        type=Path,
        required=True,
        help="JSON list of {'source_doc', 'evidence_location', 'text'} entries.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "outputs" / "verified_text_candidates.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with args.passages_json.open("r", encoding="utf-8") as f:
        passages = json.load(f)

    raw_candidates = run_llm_extraction(passages=passages, llm_cfg=cfg["llm_extraction"])
    verified = verify_text_candidates(raw_candidates)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(verified, f, indent=2)
    print(
        f"Accepted {len(verified['accepted'])} candidates; "
        f"rejected {len(verified['rejected'])} candidates -> {args.output_json}"
    )


if __name__ == "__main__":
    main()
