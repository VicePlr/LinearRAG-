import json
import os
import subprocess
import sys
import time
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")


def run_cmd(cmd):
    print(f"[CMD] {cmd}", flush=True)
    subprocess.check_call(cmd, shell=True)


def setup_environment():
    run_cmd(f"{sys.executable} -m pip install -q python-igraph spacy-transformers huggingface_hub")
    run_cmd(f"{sys.executable} -m spacy download en_core_web_trf")


def evaluate_gold_triple_coverage(questions, ent_to_sents_fn, normalize_fn):
    """
    Evaluate intrinsic indexing connectivity on 2WikiMultiHopQA gold triples (s, r, o):
      - Hop-1 Entity-Bridge Triples: (s, r, o) where `o` is the intermediate entity of a 2-hop chain
      - All Triples: whether `s` is linked to at least one sentence whose text contains `o`
    """
    total_triples = 0
    all_hit = 0
    bridge_triples = 0
    bridge_hit = 0
    by_qtype = defaultdict(lambda: {"tot": 0, "hit": 0})

    for q in questions:
        ev = q.get("evidence") or []
        qtype = q.get("question_type") or "unknown"
        # Identify intermediate bridge entities (entities appearing as `o` in one triple and `s` in another)
        subjects_norm = {normalize_fn(str(tr[0])) for tr in ev if isinstance(tr, list) and len(tr) >= 3}

        for tr in ev:
            if not isinstance(tr, list) or len(tr) < 3:
                continue
            s_raw, _r, o_raw = str(tr[0]), str(tr[1]), str(tr[2])
            o_norm = normalize_fn(o_raw)
            if not o_norm:
                continue

            total_triples += 1
            by_qtype[qtype]["tot"] += 1
            is_bridge_hop = o_norm in subjects_norm
            if is_bridge_hop:
                bridge_triples += 1

            sents = ent_to_sents_fn(s_raw)
            matched = any(o_norm in normalize_fn(st) for st in sents)
            if matched:
                all_hit += 1
                by_qtype[qtype]["hit"] += 1
                if is_bridge_hop:
                    bridge_hit += 1

    return {
        "total_gold_triples": total_triples,
        "all_triple_sentence_recall_pct": round(all_hit / max(1, total_triples) * 100.0, 2),
        "bridge_hop_triples": bridge_triples,
        "bridge_hop_sentence_recall_pct": round(bridge_hit / max(1, bridge_triples) * 100.0, 2),
        "by_question_type_triple_recall_pct": {
            qt: round(v["hit"] / max(1, v["tot"]) * 100.0, 2) for qt, v in by_qtype.items()
        },
    }


def main():
    if "--worker" not in sys.argv:
        setup_environment()
        run_cmd(f"{sys.executable} {os.path.abspath(__file__)} --worker")
        return

    work_repo = "/tmp/LinearRAG_exp"
    if not os.path.exists(work_repo):
        run_cmd(f"git clone --depth 1 -b exp/innovation https://github.com/VicePlr/LinearRAG-.git {work_repo}")
    sys.path.insert(0, work_repo)

    import spacy
    import torch
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer

    from src.entity_sentence_indexer import DiscourseEntitySentenceIndexer, canonicalize_entity_text
    from src.ner import SpacyNER
    from src.utils import compute_mdhash_id, normalize_answer

    gpu_spacy = False
    try:
        gpu_spacy = bool(spacy.prefer_gpu())
    except Exception:
        pass

    chunks_file = hf_hub_download("Zly0523/linear-rag", "2wikimultihop/chunks.json", repo_type="dataset", local_dir="/tmp/dataset")
    questions_file = hf_hub_download("Zly0523/linear-rag", "2wikimultihop/questions.json", repo_type="dataset", local_dir="/tmp/dataset")
    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)
    passages = [f"{idx}:{chunk}" for idx, chunk in enumerate(chunks)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

    # 1. Run Our New Centering-Aware Entity-Sentence Indexer (and persist to /kaggle/working/import_dag for Step 3!)
    nlp = spacy.load("en_core_web_trf")
    indexer = DiscourseEntitySentenceIndexer(
        spacy_nlp=nlp,
        embedding_model=embedding_model,
        working_dir="/kaggle/working/import_dag",
        dataset_name="2wikimultihop",
        batch_size=128,
    )
    t0 = time.perf_counter()
    new_stats = indexer.build_index(passages, pipe_batch_size=24, embed=True)
    new_idx_sec = time.perf_counter() - t0

    # 2. Run Baseline SpacyNER extraction on the exact same passages for direct intrinsic comparison
    t_base = time.perf_counter()
    base_ner = SpacyNER("en_core_web_trf")
    base_ner.spacy_model = nlp  # reuse loaded pipeline fairly
    pid_to_p = {compute_mdhash_id(p, prefix="passage-"): p for p in passages}
    _, base_sent_to_ents = base_ner.batch_ner(pid_to_p, max_workers=max(1, len(passages) // 24))
    base_ent_to_sents = defaultdict(set)
    for sent_txt, ents in base_sent_to_ents.items():
        for e in ents:
            base_ent_to_sents[e.lower().strip()].add(sent_txt)
    base_ner_sec = time.perf_counter() - t_base

    # 3. Evaluate Intrinsic Gold-Triple Sentence Connectivity: Baseline vs. New Indexer
    def lookup_baseline(s_raw):
        k = s_raw.lower().strip()
        out = set(base_ent_to_sents.get(k, set()))
        if k.startswith("the "):
            out |= base_ent_to_sents.get(k[4:], set())
        else:
            out |= base_ent_to_sents.get("the " + k, set())
        return out

    def lookup_new(s_raw):
        ck = canonicalize_entity_text(s_raw)
        out = set(indexer.entity_to_sentences.get(ck, set()))
        for alias in indexer.entity_alias_map.get(ck, set()):
            out |= indexer.entity_to_sentences.get(alias, set())
        return out

    base_cov = evaluate_gold_triple_coverage(questions, lookup_baseline, normalize_answer)
    new_cov = evaluate_gold_triple_coverage(questions, lookup_new, normalize_answer)

    # 4. Inspect Pilot Case Study: "lothair ii" & "835"
    lothair_base_sents = sorted(lookup_baseline("Lothair II"))
    lothair_new_sents = sorted(lookup_new("Lothair II"))

    audit = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "spacy_gpu": gpu_spacy,
        "dataset": "2wikimultihop",
        "new_indexer_full_time_sec": round(new_idx_sec, 2),
        "baseline_pilot_ref_time_sec": 218.81,
        "new_indexer_stats": new_stats,
        "baseline_ner_stats": {
            "num_linked_sentences": len(base_sent_to_ents),
            "num_lowercased_entities": len(base_ent_to_sents),
            "total_entity_sentence_links": sum(len(v) for v in base_sent_to_ents.values()),
        },
        "intrinsic_gold_triple_coverage": {
            "baseline_spacy_ner": base_cov,
            "new_discourse_indexer": new_cov,
            "bridge_hop_gain_pct": round(
                new_cov["bridge_hop_sentence_recall_pct"] - base_cov["bridge_hop_sentence_recall_pct"], 2
            ),
            "all_triple_gain_pct": round(
                new_cov["all_triple_sentence_recall_pct"] - base_cov["all_triple_sentence_recall_pct"], 2
            ),
        },
        "case_study_lothair_ii": {
            "baseline_sentences_for_lothair_ii": lothair_base_sents,
            "new_indexer_sentences_for_lothair_ii": lothair_new_sents,
            "year_835_is_bridgeable_in_new_indexer": indexer.entity_is_bridgeable.get("835", None),
            "lothair_ii_idf_specificity": indexer.entity_idf.get("lothair ii", None),
            "ermengarde_of_tours_idf_specificity": indexer.entity_idf.get("ermengarde of tours", None),
        },
    }

    with open("/kaggle/working/indexer_audit_2wiki.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
