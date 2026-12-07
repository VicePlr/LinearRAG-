import json
import os
import subprocess
import sys
import time
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")

DATASET_NAME = "medical"
PRESET = {
    "spacy_model": "en_core_sci_scibert",
    "max_iterations": 3,
    "passage_ratio": 1.5,
    "iteration_threshold": 0.5,
    "top_k_sentence": 1,
    "paper_contain_acc": None,
    "paper_gpt_acc": 63.72,
    "paper_dpr_top5_contain": None,
}


def run_cmd(cmd):
    print(f"[CMD] {cmd}", flush=True)
    subprocess.check_call(cmd, shell=True)


def setup_environment():
    run_cmd(f"{sys.executable} -m pip install -q python-igraph spacy-transformers huggingface_hub conllu pysbd joblib")
    run_cmd(
        f"{sys.executable} -m pip install -q --no-deps scispacy "
        f"https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_scibert-0.5.4.tar.gz"
    )


def has_answer(gold_answer, passages_k, normalize_fn):
    if not gold_answer or not str(gold_answer).strip():
        return 0
    ng = normalize_fn(str(gold_answer))
    if not ng:
        return 0
    return 1 if ng in normalize_fn(" ".join(passages_k)) else 0


def has_medical_evidence(evidence, passages_k, normalize_fn):
    if not evidence or not isinstance(evidence, list):
        return None
    evs = [normalize_fn(str(e)) for e in evidence if normalize_fn(str(e))]
    if not evs:
        return None
    joined = normalize_fn(" ".join(passages_k))
    return 1 if all(e in joined for e in evs) else 0


def main():
    if "--worker" not in sys.argv:
        setup_environment()
        run_cmd(f"{sys.executable} {os.path.abspath(__file__)} --worker")
        return

    work_repo = "/tmp/LinearRAG"
    if not os.path.exists(work_repo):
        run_cmd(f"git clone --depth 1 https://github.com/DEEP-PolyU/LinearRAG.git {work_repo}")
    sys.path.insert(0, work_repo)

    import numpy as np
    import spacy
    import torch
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer

    from src.config import LinearRAGConfig
    from src.LinearRAG import LinearRAG
    from src.utils import normalize_answer, setup_logging

    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs("/kaggle/working/logs", exist_ok=True)
    setup_logging(f"/kaggle/working/logs/{DATASET_NAME}.log")

    spacy_model_name = PRESET["spacy_model"]
    try:
        spacy.load(spacy_model_name)
    except Exception as e:
        print(f"[WARN] {spacy_model_name} failed ({e}), installing en_core_web_trf fallback", flush=True)
        run_cmd(f"{sys.executable} -m spacy download en_core_web_trf")
        spacy_model_name = "en_core_web_trf"

    chunks_file = hf_hub_download("Zly0523/linear-rag", f"{DATASET_NAME}/chunks.json", repo_type="dataset", local_dir="/tmp/dataset")
    questions_file = hf_hub_download("Zly0523/linear-rag", f"{DATASET_NAME}/questions.json", repo_type="dataset", local_dir="/tmp/dataset")
    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)
    passages = [f"{idx}:{chunk}" for idx, chunk in enumerate(chunks)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

    safe_max_workers = max(1, len(passages) // 16)
    config = LinearRAGConfig(
        dataset_name=DATASET_NAME,
        embedding_model=embedding_model,
        spacy_model=spacy_model_name,
        working_dir="/tmp/import",
        batch_size=64,
        max_workers=safe_max_workers,
        llm_model=None,
        retrieval_top_k=5,
        max_iterations=PRESET["max_iterations"],
        iteration_threshold=PRESET["iteration_threshold"],
        passage_ratio=PRESET["passage_ratio"],
        top_k_sentence=PRESET["top_k_sentence"],
        use_vectorized_retrieval=False,
    )

    rag = LinearRAG(global_config=config)
    t_idx = time.perf_counter()
    rag.index(passages)
    idx_sec = time.perf_counter() - t_idx

    t_ret = time.perf_counter()
    res = rag.retrieve(questions)
    ret_sec = time.perf_counter() - t_ret

    t_dpr = time.perf_counter()
    q_embs = embedding_model.encode([q["question"] for q in questions], normalize_embeddings=True, show_progress_bar=False, batch_size=64)
    dpr_sims = np.dot(q_embs, rag.passage_embeddings.T)
    dpr_top5 = np.argsort(dpr_sims, axis=1)[:, ::-1][:, :5]
    dpr_sec = time.perf_counter() - t_dpr

    n = len(questions)
    lin_hits = {1: 0, 3: 0, 5: 0}
    dpr_hits = {1: 0, 3: 0, 5: 0}
    med_ev_lin, med_ev_dpr = [], []
    by_qtype = defaultdict(lambda: {"count": 0, "lin_hit5": 0, "dpr_hit5": 0, "lin_ev5": 0})

    for idx, (q, r) in enumerate(zip(questions, res)):
        ans = q["answer"]
        qtype = q.get("question_type") or "all"
        lin_p = r["sorted_passage"]
        dpr_p = [rag.passage_embedding_store.texts[i] for i in dpr_top5[idx]]
        for k in (1, 3, 5):
            lin_hits[k] += has_answer(ans, lin_p[:k], normalize_answer)
            dpr_hits[k] += has_answer(ans, dpr_p[:k], normalize_answer)
        el = has_medical_evidence(q.get("evidence"), lin_p[:5], normalize_answer)
        ed = has_medical_evidence(q.get("evidence"), dpr_p[:5], normalize_answer)
        if el is not None:
            med_ev_lin.append(el)
            med_ev_dpr.append(ed)
        by_qtype[qtype]["count"] += 1
        by_qtype[qtype]["lin_hit5"] += has_answer(ans, lin_p[:5], normalize_answer)
        by_qtype[qtype]["dpr_hit5"] += has_answer(ans, dpr_p[:5], normalize_answer)
        if el is not None:
            by_qtype[qtype]["lin_ev5"] += el

    summary = {
        "dataset": DATASET_NAME,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"Kaggle Cloud Xeon ({os.cpu_count()} vCPU)",
        "spacy_model_used": spacy_model_name,
        "num_chunks": len(passages),
        "num_questions": n,
        "graph_stats": {
            "num_passages": len(rag.passage_embedding_store.hash_ids),
            "num_sentences": len(rag.sentence_embedding_store.hash_ids),
            "num_entities": len(rag.entity_embedding_store.hash_ids),
            "graph_vertices": rag.graph.vcount(),
            "graph_edges": rag.graph.ecount(),
        },
        "timing": {
            "indexing_sec": round(idx_sec, 2),
            "retrieval_total_sec": round(ret_sec, 2),
            "retrieval_avg_ms_per_query": round(ret_sec / n * 1000, 2),
            "vanilla_dpr_total_sec": round(dpr_sec, 2),
        },
        "linearrag_answer_hit": {f"hit@{k}": round(lin_hits[k] / n * 100, 2) for k in (1, 3, 5)},
        "vanilla_dpr_answer_hit": {f"hit@{k}": round(dpr_hits[k] / n * 100, 2) for k in (1, 3, 5)},
        "medical_evidence_recall@5": {
            "linearrag": round(sum(med_ev_lin) / len(med_ev_lin) * 100, 2) if med_ev_lin else None,
            "vanilla_dpr": round(sum(med_ev_dpr) / len(med_ev_dpr) * 100, 2) if med_ev_dpr else None,
        },
        "by_question_type": {
            qt: {
                "count": st["count"],
                "linearrag_hit@5": round(st["lin_hit5"] / st["count"] * 100, 2),
                "vanilla_dpr_hit@5": round(st["dpr_hit5"] / st["count"] * 100, 2),
                "linearrag_evidence@5": round(st["lin_ev5"] / st["count"] * 100, 2),
            }
            for qt, st in by_qtype.items()
        },
        "paper_reported_reference": {"linearrag_gpt_acc": 63.72},
    }
    with open(f"/kaggle/working/{DATASET_NAME}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
