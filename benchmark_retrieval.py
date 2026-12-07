import argparse
import json
import os
import time
import warnings
from datetime import datetime

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
warnings.filterwarnings("ignore")

import numpy as np
import spacy
import torch
from sentence_transformers import SentenceTransformer

from src.config import LinearRAGConfig
from src.LinearRAG import LinearRAG
from src.utils import normalize_answer, setup_logging

# Official dataset hyperparameters from scripts/run.sh
PAPER_PRESETS = {
    "2wikimultihop": {
        "spacy_model": "en_core_web_trf",
        "max_iterations": 3,
        "passage_ratio": 0.05,
        "iteration_threshold": 0.4,
        "top_k_sentence": 1,
        "paper_contain_acc": 70.20,
        "paper_gpt_acc": 63.70,
        "paper_dpr_top5_contain": 48.60,
    },
    "hotpotqa": {
        "spacy_model": "en_core_web_trf",
        "max_iterations": 3,
        "passage_ratio": 0.05,
        "iteration_threshold": 0.4,
        "top_k_sentence": 1,
        "paper_contain_acc": 64.30,
        "paper_gpt_acc": 66.50,
        "paper_dpr_top5_contain": 55.70,
    },
    "musique": {
        "spacy_model": "en_core_web_trf",
        "max_iterations": 5,
        "passage_ratio": 2.0,
        "iteration_threshold": 0.1,
        "top_k_sentence": 4,
        "paper_contain_acc": 33.90,
        "paper_gpt_acc": 37.00,
        "paper_dpr_top5_contain": 26.10,
    },
    "medical": {
        "spacy_model": "en_core_sci_scibert",
        "max_iterations": 3,
        "passage_ratio": 1.5,
        "iteration_threshold": 0.5,
        "top_k_sentence": 1,
        "paper_contain_acc": None,
        "paper_gpt_acc": 63.72,
        "paper_dpr_top5_contain": None,
    },
}


def load_dataset(dataset_name, limit=None):
    questions_path = f"dataset/{dataset_name}/questions.json"
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
    if limit is not None and limit > 0:
        questions = questions[:limit]

    chunks_path = f"dataset/{dataset_name}/chunks.json"
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    passages = [f"{idx}:{chunk}" for idx, chunk in enumerate(chunks)]
    return questions, passages


def check_answer_in_passages(gold_answer, passages_k):
    if not gold_answer or not str(gold_answer).strip():
        return 0
    norm_gold = normalize_answer(str(gold_answer))
    if not norm_gold:
        return 0
    joined_norm = normalize_answer(" ".join(passages_k))
    return 1 if norm_gold in joined_norm else 0


def check_evidence_hit(question_info, passages_k, dataset_name):
    evidence = question_info.get("evidence")
    if not evidence:
        return None
    joined_norm = normalize_answer(" ".join(passages_k))

    if dataset_name == "2wikimultihop" and isinstance(evidence, list):
        # Each item is [subject, relation, object]; check if all subjects & objects appear in top-k passages
        entities = []
        for triple in evidence:
            if isinstance(triple, list) and len(triple) >= 3:
                entities.extend([str(triple[0]), str(triple[2])])
        if not entities:
            return None
        return 1 if all(normalize_answer(ent) in joined_norm for ent in entities if normalize_answer(ent)) else 0

    if dataset_name == "medical" and isinstance(evidence, list):
        ev_strs = [str(e) for e in evidence if str(e).strip()]
        if not ev_strs:
            return None
        return 1 if all(normalize_answer(ev) in joined_norm for ev in ev_strs if normalize_answer(ev)) else 0

    return None


def inspect_single_pilot(rag_model, question_info):
    question = question_info["question"]
    gold_answer = question_info["answer"]
    question_embedding = rag_model.config.embedding_model.encode(
        question, normalize_embeddings=True, show_progress_bar=False, batch_size=rag_model.config.batch_size
    )
    seed_indices, seed_texts, seed_hash_ids, seed_scores = rag_model.get_seed_entities(question)

    actived_details = []
    if len(seed_texts) > 0:
        if rag_model.config.use_vectorized_retrieval:
            entity_weights, actived_entities = rag_model.calculate_entity_scores_vectorized(
                question_embedding, seed_indices, seed_texts, seed_hash_ids, seed_scores
            )
        else:
            entity_weights, actived_entities = rag_model.calculate_entity_scores(
                question_embedding, seed_indices, seed_texts, seed_hash_ids, seed_scores
            )
        for ehid, (_, score, tier) in actived_entities.items():
            actived_details.append({
                "entity": rag_model.entity_embedding_store.hash_id_to_text[ehid],
                "score": round(float(score), 4),
                "tier": int(tier),
            })
        actived_details.sort(key=lambda x: (x["tier"], -x["score"]))

    dpr_indices, dpr_scores = rag_model.dense_passage_retrieval(question_embedding)
    dpr_top5 = [rag_model.passage_embedding_store.texts[idx] for idx in dpr_indices[:5]]

    return {
        "question": question,
        "gold_answer": gold_answer,
        "evidence": question_info.get("evidence"),
        "seed_entities": [
            {"entity": t, "score": round(float(s), 4)} for t, s in zip(seed_texts, seed_scores)
        ],
        "activated_entities": actived_details,
        "dpr_top5_preview": [p[:220] + ("..." if len(p) > 220 else "") for p in dpr_top5],
        "dpr_hit_at_5": check_answer_in_passages(gold_answer, dpr_top5),
    }


def evaluate_dataset(dataset_name, embedding_model_path, limit=None, batch_size=64, use_vectorized=False, pilot_verbose=False):
    preset = PAPER_PRESETS[dataset_name]
    time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    tag = f"pilot_{limit}" if limit else "full"
    out_dir = f"results/{dataset_name}/{tag}_{time_str}"
    os.makedirs(out_dir, exist_ok=True)
    setup_logging(os.path.join(out_dir, "log.txt"))

    try:
        spacy.prefer_gpu()
    except Exception:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n============================================================")
    print(f"Dataset: {dataset_name} | Mode: {tag} | Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
    print(f"Preset : {preset}")
    print(f"============================================================")

    embedding_model = SentenceTransformer(embedding_model_path, device=device)
    questions, passages = load_dataset(dataset_name, limit=limit)

    # Ensure safe SpaCy pipe batch_size (~16 passages/batch) for 6GB VRAM without touching src/ner.py
    safe_max_workers = max(1, len(passages) // 16)
    config = LinearRAGConfig(
        dataset_name=dataset_name,
        embedding_model=embedding_model,
        spacy_model=preset["spacy_model"],
        batch_size=batch_size,
        max_workers=safe_max_workers,
        llm_model=None,  # Retrieval-only evaluation (0 LLM tokens)
        retrieval_top_k=5,
        max_iterations=preset["max_iterations"],
        iteration_threshold=preset["iteration_threshold"],
        passage_ratio=preset["passage_ratio"],
        top_k_sentence=preset["top_k_sentence"],
        use_vectorized_retrieval=use_vectorized,
    )

    rag_model = LinearRAG(global_config=config)

    # 1. Offline Indexing
    t_idx_start = time.perf_counter()
    rag_model.index(passages)
    indexing_time_s = time.perf_counter() - t_idx_start

    graph_stats = {
        "num_passages": len(rag_model.passage_embedding_store.hash_ids),
        "num_sentences": len(rag_model.sentence_embedding_store.hash_ids),
        "num_entities": len(rag_model.entity_embedding_store.hash_ids),
        "graph_vertices": rag_model.graph.vcount(),
        "graph_edges": rag_model.graph.ecount(),
    }
    print(f"[Indexing] Done in {indexing_time_s:.2f}s | Stats: {graph_stats}")

    # 2. Online Retrieval (LinearRAG)
    t_ret_start = time.perf_counter()
    retrieval_results = rag_model.retrieve(questions)
    total_retrieval_time_s = time.perf_counter() - t_ret_start
    avg_retrieval_ms = (total_retrieval_time_s / max(1, len(questions))) * 1000.0

    # 3. Also compute Vanilla DPR Retrieval on the exact same embeddings for direct comparison
    t_dpr_start = time.perf_counter()
    q_texts = [q["question"] for q in questions]
    q_embs = embedding_model.encode(q_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=batch_size)
    dpr_sims = np.dot(q_embs, rag_model.passage_embeddings.T)
    dpr_top5_indices = np.argsort(dpr_sims, axis=1)[:, ::-1][:, :5]
    dpr_time_s = time.perf_counter() - t_dpr_start

    # 4. Compute Retrieval Metrics (Answer Hit@1/3/5 & Evidence Recall@5)
    lin_hits = {1: 0, 3: 0, 5: 0}
    dpr_hits = {1: 0, 3: 0, 5: 0}
    lin_ev_hits = []
    dpr_ev_hits = []

    for idx, (q_info, ret_res) in enumerate(zip(questions, retrieval_results)):
        gold_ans = q_info["answer"]
        lin_passages = ret_res["sorted_passage"]
        dpr_passages = [rag_model.passage_embedding_store.texts[i] for i in dpr_top5_indices[idx]]

        for k in (1, 3, 5):
            lin_hits[k] += check_answer_in_passages(gold_ans, lin_passages[:k])
            dpr_hits[k] += check_answer_in_passages(gold_ans, dpr_passages[:k])

        ev_lin = check_evidence_hit(q_info, lin_passages[:5], dataset_name)
        ev_dpr = check_evidence_hit(q_info, dpr_passages[:5], dataset_name)
        if ev_lin is not None:
            lin_ev_hits.append(ev_lin)
            dpr_ev_hits.append(ev_dpr)

    n_q = len(questions)
    summary = {
        "dataset": dataset_name,
        "num_questions": n_q,
        "indexing_time_sec": round(indexing_time_s, 2),
        "total_retrieval_time_sec": round(total_retrieval_time_s, 2),
        "avg_retrieval_ms_per_query": round(avg_retrieval_ms, 2),
        "dpr_total_time_sec": round(dpr_time_s, 2),
        "graph_stats": graph_stats,
        "linearrag_answer_hit": {
            "hit@1": round(lin_hits[1] / n_q * 100, 2),
            "hit@3": round(lin_hits[3] / n_q * 100, 2),
            "hit@5": round(lin_hits[5] / n_q * 100, 2),
        },
        "vanilla_dpr_answer_hit": {
            "hit@1": round(dpr_hits[1] / n_q * 100, 2),
            "hit@3": round(dpr_hits[3] / n_q * 100, 2),
            "hit@5": round(dpr_hits[5] / n_q * 100, 2),
        },
        "all_evidence_recall@5": {
            "linearrag": round(sum(lin_ev_hits) / len(lin_ev_hits) * 100, 2) if lin_ev_hits else None,
            "vanilla_dpr": round(sum(dpr_ev_hits) / len(dpr_ev_hits) * 100, 2) if dpr_ev_hits else None,
        },
        "paper_reference": {
            "linearrag_contain_acc": preset["paper_contain_acc"],
            "linearrag_gpt_acc": preset["paper_gpt_acc"],
            "dpr_top5_contain_acc": preset["paper_dpr_top5_contain"],
        },
    }

    if pilot_verbose and n_q >= 1:
        pilot_trace = inspect_single_pilot(rag_model, questions[0])
        pilot_trace["linearrag_top5_passages"] = retrieval_results[0]["sorted_passage"]
        pilot_trace["linearrag_top5_scores"] = [round(float(s), 6) for s in retrieval_results[0]["sorted_passage_scores"]]
        pilot_trace["linearrag_hit_at_5"] = check_answer_in_passages(
            questions[0]["answer"], retrieval_results[0]["sorted_passage"]
        )
        summary["pilot_trace"] = pilot_trace

    with open(os.path.join(out_dir, "retrieval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["2wikimultihop"], choices=list(PAPER_PRESETS.keys()))
    parser.add_argument("--embedding_model", type=str, default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--limit", type=int, default=None, help="Number of questions to evaluate (e.g. 1 for pilot)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--use_vectorized_retrieval", action="store_true")
    parser.add_argument("--pilot_verbose", action="store_true")
    args = parser.parse_args()

    all_summaries = {}
    for ds in args.datasets:
        all_summaries[ds] = evaluate_dataset(
            dataset_name=ds,
            embedding_model_path=args.embedding_model,
            limit=args.limit,
            batch_size=args.batch_size,
            use_vectorized=args.use_vectorized_retrieval,
            pilot_verbose=args.pilot_verbose,
        )

    if len(all_summaries) > 1:
        os.makedirs("results", exist_ok=True)
        with open("results/all_benchmarks_retrieval_summary.json", "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
