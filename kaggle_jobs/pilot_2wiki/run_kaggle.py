import json
import os
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")


def run_cmd(cmd):
    print(f"[CMD] {cmd}", flush=True)
    subprocess.check_call(cmd, shell=True)


def setup_environment():
    # Exact commands proven on Kaggle Python 3.13 + spaCy 3.8.16:
    # spacy download en_core_web_trf automatically installs compatible spacy-curated-transformers==0.3.1
    run_cmd(f"{sys.executable} -m pip install -q python-igraph spacy-transformers huggingface_hub")
    run_cmd(f"{sys.executable} -m spacy download en_core_web_trf")


def main():
    if "--worker" not in sys.argv:
        setup_environment()
        run_cmd(f"{sys.executable} {os.path.abspath(__file__)} --worker")
        return

    t0 = time.perf_counter()
    import spacy
    import torch
    print(f"[ENV] Python={sys.version.split()[0]}, spaCy={spacy.__version__}, PyTorch={torch.__version__}", flush=True)
    if torch.cuda.is_available():
        print(f"[ENV] GPU={torch.cuda.get_device_name(0)}", flush=True)

    work_repo = "/tmp/LinearRAG"
    if not os.path.exists(work_repo):
        run_cmd(f"git clone --depth 1 https://github.com/DEEP-PolyU/LinearRAG.git {work_repo}")
    sys.path.insert(0, work_repo)

    # Download 2wikimultihop dataset from official HuggingFace repo
    from huggingface_hub import hf_hub_download
    os.makedirs("/tmp/dataset/2wikimultihop", exist_ok=True)
    chunks_file = hf_hub_download(
        repo_id="Zly0523/linear-rag",
        filename="2wikimultihop/chunks.json",
        repo_type="dataset",
        local_dir="/tmp/dataset",
    )
    questions_file = hf_hub_download(
        repo_id="Zly0523/linear-rag",
        filename="2wikimultihop/questions.json",
        repo_type="dataset",
        local_dir="/tmp/dataset",
    )

    import numpy as np
    import spacy
    import torch
    from sentence_transformers import SentenceTransformer

    from src.config import LinearRAGConfig
    from src.LinearRAG import LinearRAG
    from src.utils import normalize_answer, setup_logging

    os.makedirs("/kaggle/working/logs", exist_ok=True)
    setup_logging("/kaggle/working/logs/pilot_2wiki.log")

    gpu_spacy = False
    try:
        gpu_spacy = bool(spacy.prefer_gpu())
    except Exception as e:
        print(f"[WARN] spacy.prefer_gpu(): {e}", flush=True)
    print(f"[ENV] spaCy using GPU: {gpu_spacy}", flush=True)

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    with open(questions_file, "r", encoding="utf-8") as f:
        all_questions = json.load(f)

    passages = [f"{idx}:{chunk}" for idx, chunk in enumerate(chunks)]
    pilot_questions = all_questions[:1]  # Strictly 1 question for Pilot!

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

    # Exact 2wikimultihop hyperparameters from scripts/run.sh
    # Keep working_dir in /kaggle/working/import so Step 2 (1000 questions) can reuse the indexed KB!
    safe_max_workers = max(1, len(passages) // 24)
    config = LinearRAGConfig(
        dataset_name="2wikimultihop",
        embedding_model=embedding_model,
        spacy_model="en_core_web_trf",
        working_dir="/kaggle/working/import",
        batch_size=128,
        max_workers=safe_max_workers,
        llm_model=None,  # Strictly NO GPT / LLM generation
        retrieval_top_k=5,
        max_iterations=3,
        iteration_threshold=0.4,
        passage_ratio=0.05,
        top_k_sentence=1,
        use_vectorized_retrieval=False,
    )

    rag_model = LinearRAG(global_config=config)

    # 1. Index 2wikimultihop corpus (658 chunks)
    t_idx = time.perf_counter()
    rag_model.index(passages)
    indexing_time_s = time.perf_counter() - t_idx

    graph_stats = {
        "num_passages": len(rag_model.passage_embedding_store.hash_ids),
        "num_sentences": len(rag_model.sentence_embedding_store.hash_ids),
        "num_entities": len(rag_model.entity_embedding_store.hash_ids),
        "graph_vertices": rag_model.graph.vcount(),
        "graph_edges": rag_model.graph.ecount(),
    }
    print(f"[INDEX] Completed in {indexing_time_s:.2f}s | {graph_stats}", flush=True)

    # 2. Retrieve on Pilot Question #1
    t_ret = time.perf_counter()
    retrieval_results = rag_model.retrieve(pilot_questions)
    retrieval_time_ms = (time.perf_counter() - t_ret) * 1000.0

    q0 = pilot_questions[0]
    r0 = retrieval_results[0]
    question_text = q0["question"]
    gold_answer = q0["answer"]

    # Trace internal Stage 1 & Vanilla DPR for Pilot inspection
    q_emb = embedding_model.encode(question_text, normalize_embeddings=True, show_progress_bar=False)
    seed_indices, seed_texts, seed_hash_ids, seed_scores = rag_model.get_seed_entities(question_text)
    entity_weights, actived_entities = rag_model.calculate_entity_scores(
        q_emb, seed_indices, seed_texts, seed_hash_ids, seed_scores
    )

    activated_trace = []
    for ehid, (eidx, escore, tier) in actived_entities.items():
        node_idx = rag_model.node_name_to_vertex_idx[ehid]
        activated_trace.append({
            "entity": rag_model.entity_embedding_store.hash_id_to_text[ehid],
            "last_hop_score": round(float(escore), 4),
            "accumulated_node_weight": round(float(entity_weights[node_idx]), 4),
            "tier": int(tier),
        })
    activated_trace.sort(key=lambda x: (x["tier"], -x["accumulated_node_weight"]))

    dpr_indices, dpr_scores = rag_model.dense_passage_retrieval(q_emb)
    dpr_top5 = [rag_model.passage_embedding_store.texts[i] for i in dpr_indices[:5]]

    def has_text(target, docs):
        nt = normalize_answer(str(target))
        return bool(nt and nt in normalize_answer(" ".join(docs)))

    pilot_summary = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "spacy_gpu": gpu_spacy,
        "dataset": "2wikimultihop",
        "pilot_num_questions": 1,
        "indexing_time_sec": round(indexing_time_s, 2),
        "pilot_retrieval_time_ms": round(retrieval_time_ms, 2),
        "total_wall_time_sec": round(time.perf_counter() - t0, 2),
        "graph_stats": graph_stats,
        "question_id": q0.get("id"),
        "question_type": q0.get("question_type"),
        "question": question_text,
        "gold_answer": gold_answer,
        "gold_evidence_triples": q0.get("evidence"),
        "seed_entities": [
            {"entity": t, "score": round(float(s), 4)} for t, s in zip(seed_texts, seed_scores)
        ],
        "stage1_activated_entities": activated_trace,
        "linearrag_top5": [
            {
                "rank": rank + 1,
                "ppr_score": round(float(sc), 6),
                "contains_gold_answer": has_text(gold_answer, [psg]),
                "passage": psg,
            }
            for rank, (psg, sc) in enumerate(zip(r0["sorted_passage"], r0["sorted_passage_scores"]))
        ],
        "vanilla_dpr_top5": [
            {
                "rank": rank + 1,
                "cosine_score": round(float(dpr_scores[rank]), 4),
                "contains_gold_answer": has_text(gold_answer, [psg]),
                "passage": psg,
            }
            for rank, psg in enumerate(dpr_top5)
        ],
        "metrics_1q": {
            "linearrag_hit@1": int(has_text(gold_answer, r0["sorted_passage"][:1])),
            "linearrag_hit@3": int(has_text(gold_answer, r0["sorted_passage"][:3])),
            "linearrag_hit@5": int(has_text(gold_answer, r0["sorted_passage"][:5])),
            "vanilla_dpr_hit@1": int(has_text(gold_answer, dpr_top5[:1])),
            "vanilla_dpr_hit@3": int(has_text(gold_answer, dpr_top5[:3])),
            "vanilla_dpr_hit@5": int(has_text(gold_answer, dpr_top5[:5])),
        },
    }

    out_path = "/kaggle/working/pilot_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pilot_summary, f, ensure_ascii=False, indent=2)

    print("\n=== PILOT 1-QUESTION SUMMARY ===")
    print(json.dumps(pilot_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
