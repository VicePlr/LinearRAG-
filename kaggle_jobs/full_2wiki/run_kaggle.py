import json
import os
import shutil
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


def has_answer(gold_answer, passages_k, normalize_fn):
    if not gold_answer or not str(gold_answer).strip():
        return 0
    ng = normalize_fn(str(gold_answer))
    if not ng:
        return 0
    return 1 if ng in normalize_fn(" ".join(passages_k)) else 0


def has_all_2wiki_entities(evidence, passages_k, normalize_fn):
    if not evidence or not isinstance(evidence, list):
        return None
    ents = []
    for triple in evidence:
        if isinstance(triple, list) and len(triple) >= 3:
            ents.extend([str(triple[0]), str(triple[2])])
    ents = [normalize_fn(e) for e in ents if normalize_fn(e)]
    if not ents:
        return None
    joined = normalize_fn(" ".join(passages_k))
    return 1 if all(e in joined for e in ents) else 0


def evaluate_results(questions, retrieval_results, dpr_top5_indices, passage_texts, normalize_fn):
    n = len(questions)
    lin_hits = {1: 0, 3: 0, 5: 0}
    dpr_hits = {1: 0, 3: 0, 5: 0}
    lin_ev, dpr_ev = [], []
    by_qtype = defaultdict(lambda: {"count": 0, "lin_hit5": 0, "dpr_hit5": 0, "lin_ev5": 0})

    for idx, (q, r) in enumerate(zip(questions, retrieval_results)):
        ans = q["answer"]
        qtype = q.get("question_type") or "unknown"
        lin_p = r["sorted_passage"]
        dpr_p = [passage_texts[i] for i in dpr_top5_indices[idx]]

        for k in (1, 3, 5):
            lin_hits[k] += has_answer(ans, lin_p[:k], normalize_fn)
            dpr_hits[k] += has_answer(ans, dpr_p[:k], normalize_fn)

        el = has_all_2wiki_entities(q.get("evidence"), lin_p[:5], normalize_fn)
        ed = has_all_2wiki_entities(q.get("evidence"), dpr_p[:5], normalize_fn)
        if el is not None:
            lin_ev.append(el)
            dpr_ev.append(ed)

        by_qtype[qtype]["count"] += 1
        by_qtype[qtype]["lin_hit5"] += has_answer(ans, lin_p[:5], normalize_fn)
        by_qtype[qtype]["dpr_hit5"] += has_answer(ans, dpr_p[:5], normalize_fn)
        if el is not None:
            by_qtype[qtype]["lin_ev5"] += el

    qtype_summary = {}
    for qt, stats in by_qtype.items():
        c = stats["count"]
        qtype_summary[qt] = {
            "count": c,
            "linearrag_hit@5": round(stats["lin_hit5"] / c * 100, 2),
            "vanilla_dpr_hit@5": round(stats["dpr_hit5"] / c * 100, 2),
            "linearrag_all_evidence@5": round(stats["lin_ev5"] / c * 100, 2),
        }

    return {
        "linearrag_answer_hit": {f"hit@{k}": round(lin_hits[k] / n * 100, 2) for k in (1, 3, 5)},
        "vanilla_dpr_answer_hit": {f"hit@{k}": round(dpr_hits[k] / n * 100, 2) for k in (1, 3, 5)},
        "all_bridge_entity_recall@5": {
            "linearrag": round(sum(lin_ev) / len(lin_ev) * 100, 2) if lin_ev else None,
            "vanilla_dpr": round(sum(dpr_ev) / len(dpr_ev) * 100, 2) if dpr_ev else None,
        },
        "by_question_type": qtype_summary,
    }


def main():
    if "--worker" not in sys.argv:
        setup_environment()
        run_cmd(f"{sys.executable} {os.path.abspath(__file__)} --worker")
        return
    work_repo = "/tmp/LinearRAG"
    if not os.path.exists(work_repo):
        run_cmd(f"git clone --depth 1 https://github.com/DEEP-PolyU/LinearRAG.git {work_repo}")
    sys.path.insert(0, work_repo)

    from huggingface_hub import hf_hub_download
    chunks_file = hf_hub_download("Zly0523/linear-rag", "2wikimultihop/chunks.json", repo_type="dataset", local_dir="/tmp/dataset")
    questions_file = hf_hub_download("Zly0523/linear-rag", "2wikimultihop/questions.json", repo_type="dataset", local_dir="/tmp/dataset")

    import numpy as np
    import spacy
    import torch
    from sentence_transformers import SentenceTransformer

    from src.config import LinearRAGConfig
    from src.LinearRAG import LinearRAG
    from src.utils import normalize_answer, setup_logging

    os.makedirs("/kaggle/working/logs", exist_ok=True)
    setup_logging("/kaggle/working/logs/full_2wiki.log")
    try:
        spacy.prefer_gpu()
    except Exception:
        pass

    # Reuse indexed KB from Pilot kernel if mounted (store in /tmp/import so /kaggle/working stays lightweight!)
    os.makedirs("/tmp/import", exist_ok=True)
    for cand in ["/kaggle/input/linearrag-pilot-2wiki-1q/import/2wikimultihop", "/kaggle/input/kernels/hongtrnghiu/linearrag-pilot-2wiki-1q/import/2wikimultihop"]:
        if os.path.exists(cand):
            shutil.copytree(cand, "/tmp/import/2wikimultihop", dirs_exist_ok=True)
            print(f"[CACHE] Reused indexed KB from {cand}", flush=True)
            break

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)
    passages = [f"{idx}:{chunk}" for idx, chunk in enumerate(chunks)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

    safe_max_workers = max(1, len(passages) // 24)
    config_bfs = LinearRAGConfig(
        dataset_name="2wikimultihop",
        embedding_model=embedding_model,
        spacy_model="en_core_web_trf",
        working_dir="/tmp/import",
        batch_size=128,
        max_workers=safe_max_workers,
        llm_model=None,
        retrieval_top_k=5,
        max_iterations=3,
        iteration_threshold=0.4,
        passage_ratio=0.05,
        top_k_sentence=1,
        use_vectorized_retrieval=False,
    )

    rag_bfs = LinearRAG(global_config=config_bfs)
    t_idx = time.perf_counter()
    rag_bfs.index(passages)
    idx_sec = time.perf_counter() - t_idx

    # 1. Default BFS Retrieval on all 1000 questions
    t_bfs = time.perf_counter()
    res_bfs = rag_bfs.retrieve(questions)
    bfs_sec = time.perf_counter() - t_bfs

    # 2. Vanilla DPR baseline on exact same embeddings
    t_dpr = time.perf_counter()
    q_embs = embedding_model.encode([q["question"] for q in questions], normalize_embeddings=True, show_progress_bar=False, batch_size=128)
    dpr_sims = np.dot(q_embs, rag_bfs.passage_embeddings.T)
    dpr_top5 = np.argsort(dpr_sims, axis=1)[:, ::-1][:, :5]
    dpr_sec = time.perf_counter() - t_dpr

    eval_bfs = evaluate_results(questions, res_bfs, dpr_top5, rag_bfs.passage_embedding_store.texts, normalize_answer)

    # 3. Also test GPU Vectorized Retrieval (--use_vectorized_retrieval)
    rag_bfs.config.use_vectorized_retrieval = True
    t_vec = time.perf_counter()
    res_vec = rag_bfs.retrieve(questions)
    vec_sec = time.perf_counter() - t_vec
    eval_vec = evaluate_results(questions, res_vec, dpr_top5, rag_bfs.passage_embedding_store.texts, normalize_answer)

    summary = {
        "dataset": "2wikimultihop",
        "num_chunks": len(passages),
        "num_questions": len(questions),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "graph_stats": {
            "num_passages": len(rag_bfs.passage_embedding_store.hash_ids),
            "num_sentences": len(rag_bfs.sentence_embedding_store.hash_ids),
            "num_entities": len(rag_bfs.entity_embedding_store.hash_ids),
            "graph_vertices": rag_bfs.graph.vcount(),
            "graph_edges": rag_bfs.graph.ecount(),
        },
        "timing": {
            "index_or_cache_load_sec": round(idx_sec, 2),
            "bfs_total_retrieval_sec": round(bfs_sec, 2),
            "bfs_avg_ms_per_query": round(bfs_sec / len(questions) * 1000, 2),
            "vectorized_total_retrieval_sec": round(vec_sec, 2),
            "vectorized_avg_ms_per_query": round(vec_sec / len(questions) * 1000, 2),
            "vanilla_dpr_total_sec": round(dpr_sec, 2),
        },
        "bfs_mode_metrics": eval_bfs,
        "vectorized_mode_metrics": {
            "linearrag_answer_hit": eval_vec["linearrag_answer_hit"],
            "all_bridge_entity_recall@5": eval_vec["all_bridge_entity_recall@5"],
        },
        "paper_reported_reference": {
            "linearrag_contain_acc": 70.20,
            "linearrag_gpt_acc": 63.70,
            "vanilla_dpr_top5_contain_acc": 48.60,
            "vanilla_dpr_top3_contain_acc": 44.90,
            "vanilla_dpr_top1_contain_acc": 36.60,
        },
    }

    with open("/kaggle/working/full_2wiki_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== FULL 2WIKIMULTIHOP (1000 Q) SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
