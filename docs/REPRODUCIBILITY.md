# Experimental execution guide

## Environment

Use a separate Kaggle notebook session for each stage, with Internet access for dependencies and model downloads. Python dependencies are installed or imported in the notebooks; stages 5 and 7 use compatibility-pinned RAGAS/LangChain packages and may reinstall FAISS. A GPU is recommended for dense embedding and training (stages 3–5 and 7). Stage 2, 5 and 7 require API access: add `AVALAI_API_KEY` through Kaggle Secrets. The configured endpoint is `https://api.avalai.org/v1`. Model availability, pricing and API compatibility may vary. Stage 6 is offline analysis and requires no paid API or GPU. Exact historical dependency lockfiles are not available.

## Input and output handoffs

| Stage | Required inputs | Outputs used downstream |
|---|---|---|
| 1 | [Persian Wikipedia text dataset](https://www.kaggle.com/datasets/miladfa7/persian-wikipedia-dataset) | `corpus_passages.jsonl`, `document_splits.json`, `documents_core_500.jsonl` |
| 2a | Stage 1 corpus and split definitions | `train_pairs.jsonl`, `valid_pairs.jsonl`, `test_pairs_internal.jsonl` |
| 2b | Stage 1 corpus; Stage 2a internal test pairs for exclusion | `rag_test_200.jsonl` |
| 2c | Stage 2a pairs and Stage 2b evaluation questions | Audited pair sets and audited RAG questions |
| 3 | Corpus and audited pairs; optional RAG questions | Baseline retrieval results |
| 4 | Corpus and audited pairs; optional RAG questions | `e5_base_persian_wiki_rag_best_epoch` checkpoint and retrieval metrics |
| 5 | Corpus, trained E5 checkpoint, `rag_test_200_audited_corrected.jsonl` | `stage5_gpt_complete_sentence_results_v8_audited_retrieval.zip` |
| 6 | Complete Stage 5 results ZIP or extracted results directory | Paired analysis, diagnostic tables and figures |
| 7 | Corpus, checkpoint, external test `rag_eval_100-2.json` | External retrieval and RAGAS results |

## Run with original experiment artifacts

If the original project archive is available to you, extract its named inputs:

```bash
python scripts/prepare_local_inputs.py /path/to/experiment-archive.zip
```

The script expects `stage1/` and `stage2/` entries containing the files named above. It creates `local_inputs/corpus`, `local_inputs/pairs`, and `local_inputs/rag_test`. Attach the corresponding folders as private Kaggle datasets. Do not attach duplicate file variants: notebooks search mounted directories recursively.

1. Import Stage 3, attach corpus, pairs and corrected RAG questions, then run all cells.
2. Import Stage 4 with the same inputs. Retain the selected model directory (including configuration and model weights) for stages 5 and 7. Validation MRR@10, not test performance, determines the checkpoint.
3. Import Stage 5 with the corpus, model and corrected 200-question file. Use the dataset slug `stage2-rag-test-200-audited-corrected` or set `AUDITED_RAG_TEST_CANDIDATES` in the configuration and input-location cells. A 20-question smoke run (`MAX_RAG_QUESTIONS = 20`) can verify the API; use 200 for the reported protocol. Save the full output ZIP.
4. Stage 6 reads the complete Stage 5 ZIP or results folder. Set `STAGE5_ZIP_PATH` or `STAGE5_RESULTS_DIR_OVERRIDE` to its mounted path. A summary JSON alone cannot reproduce paired analysis. Existing full Stage 5 outputs can be used without running Stage 5 again.
5. Stage 7 requires the instructor-provided external question file and permission to use it. This benchmark is not distributed in the repository.

## Run a new experiment

Run Stage 1 with the source text dataset. Generate the supervised query-passage pairs in Stage 2a (set `RUN_MODE = "pilot"` for a small preliminary run; `full_strict` for the full protocol). Generate separate RAG evaluation questions in Stage 2b and audit both datasets with Stage 2c. Manually review the final 200-question set. Stages 3 and 4 can then train and evaluate using the new corpus and pair sets.

Stage 5 contains two explicit identity checks for the historical corrected question `rag_q_000004`. These are intentional guards for the recorded experiment. A new benchmark must use its own validated identity checks and input path in those two cells, not masquerade as the original 200-question file. Record the new corpus and question-set checksums, model IDs, hyperparameters and dependency versions. New results are not exact reproductions of the recorded results.

## Data sources and rights

The text corpus is derived from Persian Wikipedia via [miladfa7/Persian-Wikipedia-Dataset](https://github.com/miladfa7/Persian-Wikipedia-Dataset). Follow the upstream dataset terms and applicable Wikipedia attribution and share-alike obligations for any redistribution. Model and API access are governed by their own terms. The repository does not distribute raw corpus text, generated datasets, external questions or weights.

## Offline verification

```bash
python scripts/check_release.py
python scripts/summarize_results.py
```

These checks inspect the distributed notebooks and aggregate results; they do not verify model quality or rerun historical API calls.
