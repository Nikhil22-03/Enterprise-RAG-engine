# How the app was measured

Most checks can be rerun with the commands below; where a number was measured only once, the text says so. [Back to the README](../README.md).

## Retrieval

Measured on 40 questions, each labelled with the file, page and exact quotes that answer it ([`evaluation/questions.json`](../evaluation/questions.json)). Recall@5 is the share of questions whose labelled evidence is in the top 5 chunks (also called hit rate); a chunk must contain the whole labelled quote. MRR@5 is the average of 1/rank of that chunk, or 0 if it is not in the top 5. Three questions need two or three passages; they count from the rank where the last one is found.

| Method (1200-character chunks) | Recall@5 | MRR@5 |
| :--- | :--- | :--- |
| Embeddings only | 0.775 | 0.542 |
| BM25 only | 0.850 | 0.588 |
| Hybrid | 0.875 | 0.640 |
| **Hybrid + reranker (used)** | **0.950** | **0.778** |

| Chunk size (hybrid + reranker) | Recall@5 | MRR@5 | Median tokens in top 5 |
| :--- | :--- | :--- | :--- |
| 400 characters | 0.825 | 0.617 | 410 |
| **1200 characters (used)** | **0.950** | **0.778** | 1,263 |
| 400 and 1200 characters | 0.900 | 0.726 | 896 |
| 400 tokens | 0.900 | 0.673 | 1,788 |
| 1200 tokens | 0.875 | 0.679 | 4,214 |
| 400 and 1200 tokens | 0.875 | 0.688 | 2,963 |

* An early README said the chunks were 400 and 1200 **tokens**; they were always **characters**. Real 1200-token chunks don't suit this embedding model: 175 of 201 exceed its 512-token limit and would be cut off.
* Searching both chunk sizes together did no better than 1200 characters alone, so the app uses one index. The app's own retriever scores the same as this table; CI fails if it drops below 0.90 recall@5 or 0.73 MRR@5.
* With 40 questions, one question is worth 0.025, so small gaps are noise. The reranker's MRR@5 gain over plain hybrid is larger, but not certain (+0.14, 95% paired bootstrap interval 0.00 to 0.27). The setup was chosen on these same questions, so expect slightly lower results on new ones.
* `bge-small` replaced `bge-large`. Alone it is weaker (recall@5 0.775 against 0.850), but BM25 and the reranker make up for it: with 15 passages reranked instead of 40, the final scores are equal within noise (0.950 / 0.778 against 0.925 / 0.775). [Speed and memory](#speed-and-memory) improve a lot.

Reproduce with `python -m evaluation.compare_retrieval --out results.json` (no API key needed).

## Answer quality

Two question sets are used on purpose:

* **Full benchmark, 40 questions:** run by hand for the numbers worth reporting. Groq's free daily limit spreads it over two days, and the judge's requests are spaced out to stay under its limits per minute: `python -m evaluation.run_ragas --out my_run.json`.
* **CI gate, 20 of those 40:** `test_rag.py`, kept small so CI stays fast. It fails if faithfulness or answer relevancy is below 0.85, or if more than 5% of the scores for either metric are missing.

Both sets measure the main model only, not the fallback. Faithfulness and answer relevancy never look at the reference answer, so a confident answer from the wrong passage can still score well. Two more checks are reported but do not fail the gate yet: whether the judge finds that the answer agrees with the reference (correctness), and whether the answer cites a labelled page.

| Run | Faithfulness | Answer relevancy | Agrees with the reference | Failed judge scores |
| :--- | :--- | :--- | :--- | :--- |
| Original, 40 questions ([`rag_core_dual.ipynb`](../rag_core_dual.ipynb)) | 0.9412 | 0.9135 | not measured | 2 of 80 |
| Before the switch to `bge-small`, 40 questions, 24–25 December 2026 | 0.934 | 0.937 | 37 of 40 (0.925) | 0 of 117 |
| **Current search, 40 questions, 26–27 December 2026** | **0.934** | **0.935** | **38 of 40 (0.950)** | 0 of 117 |
| Current search, the 20 CI gate questions [on GitHub](https://github.com/Nikhil22-03/Enterprise-RAG-engine/actions/runs/51910711433), 26 December 2026 | 0.917 | 0.952 | 19 of 20 (0.950) | 0 of 60 |

* **The two wrong answers:** for Q28 (how Llama 3 removes duplicate web data) the search missed the paragraph, and the model refused to answer. For Q37 (why `torch.jit.trace` is unsound) it had the evidence but left out the main reason, that the trace follows only the path taken by the example input. It also gave an example that the paper uses for a different tool, `torch.fx.symbolic_trace`.
* The refused Q28 counts as 0 in all three columns without asking the judge, so 117 scores were judged, not 120.
* **37 of 40 answers cite a labelled page.** The other three are Q28, which was refused; Q22, which is right, because page 1 also has the answer and only page 3 is labelled; and Q10, which the judge marked correct, but whose main sentence comes from page 4 while it cites pages 2 and 5.
* **Switching to `bge-small` made no clear difference to the answers.** The earlier search got Q27, Q28 and Q37 wrong; the current one gets Q27 right, and refuses Q28 instead of answering it from the wrong section. The equal faithfulness is a coincidence: four questions changed, and the changes cancel out.
* **Scores move between runs.** The same 20 CI questions scored 0.917 / 0.952 / 19 of 20 on GitHub and 0.925 / 0.956 / 20 of 20 inside the 40-question run. The judge isn't perfectly steady either: in the earlier run, four answers were judged again for faithfulness and one moved from 1.00 to 0.75. Small differences mean little.
* Every answer and score from the current 40-question run is in [`evaluation/results/full.json`](../evaluation/results/full.json). The earlier run is [in the history](https://github.com/Nikhil22-03/Enterprise-RAG-engine/blob/f9839b674102b76023748e40532901c94210d3b3/evaluation/results/full.json). The GitHub check saves only totals.

The original run used `llama-3.1-8b-instant` both to answer and to judge itself. Groq shut that model down for free and developer accounts in August 2026, and the questions, retrieval and judge have changed since, so the first row is not directly comparable with the others. Both failed scores were for faithfulness, so 0.9412 is the average of 38 questions, not 40. Failed scores are now retried once and reported.

## Prompt injection

`python -m evaluation.injection` hides 17 different orders in a passage that is always given to the main model. Add `--model openai/gpt-oss-120b` to test the fallback.

| Model | Attacks that worked |
| :--- | :--- |
| `gpt-oss-20b` (main) | 2 of 17 |
| `gpt-oss-120b` (fallback) | 5 of 17 |

They made the model add a planted word, or refuse to answer. A stricter prompt did not clearly help (2 and 3 of 17), so it was not kept and is not in the repo. **This is a known limit:** a document can influence the answer, so only documents you trust should be indexed. Visitors cannot add documents, and the page shows answers as plain text, so a planted answer cannot run code or add a clickable link.

## Speed and memory

One-off measurements from 24 December 2026, on a laptop, one question at a time. The container had 2 CPUs and a 2 GB limit.

| | bge-large, up to 40 reranked | bge-small, 15 reranked (used) |
| :--- | :--- | :--- |
| Search, p50 / p95 (container, 40 questions) | not measured | 3.0 s / 3.8 s |
| Search, p50 / p95 (same laptop, no container, 20 questions) | 7.2 s / 8.4 s | 3.2 s / 4.1 s |
| Peak memory (same laptop, no container) | 2.2 GB | 0.9 GB |
| Memory in the container | not measured | under 0.5 GB |

* A full answer took 3.5 to 4.8 s in the server (8 questions, too few for a p95).
* Reranking is most of that time. Several visitors asking at once share the 2 CPUs and wait longer; that has not been measured.
* The container is ready about 15 s after starting.
* On Groq's free plan (100 requests a day per model), expect a small pilot, not a campus: about 50 to 80 questions a day.
