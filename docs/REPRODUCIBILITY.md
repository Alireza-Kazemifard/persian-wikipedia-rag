# Experimental execution guide

## Environment

Use a separate Kaggle notebook session for each stage, with Internet access for dependencies and model downloads. Python dependencies are installed or imported in the notebooks; stages 5 and 7 use compatibility-pinned RAGAS/LangChain packages and may reinstall FAISS. A GPU is recommended for dense embedding and training (stages 3–5 and 7). Stage 2, 5 and 7 require API access: add `AVALAI_API_KEY` through Kaggle Secrets. The configured endpoint is `https://api.avalai.org/v1`. Model availability, pricing and API compatibility may vary. Stage 6 is offline analysis and requires no paid API or GPU. Exact historical dependency lockfiles are not available.

## Kaggle artifact index

The following datasets are the inputs used in the recorded experiments. Public resources can be attached from their Kaggle pages. Restricted resources require authorized access to the original datasets; a public GitHub clone alone does not grant that access. Public availability does not guarantee an exact version match; verify the archived reference checksums before reproducing the reported results.

| ID | Kaggle resource | Access | Used by | Expected files |
|---|---|---|---|---|
| S0 | [Persian Wikipedia source](https://www.kaggle.com/datasets/miladfa7/persian-wikipedia-dataset) | Public | Stage 1 | `Persian-WikiText-*.txt` |
| S1 | [Processed corpus](https://www.kaggle.com/datasets/alirezakazemifard/stage1-prepared-corpus-v5-fixed) | Public | Stages 2–5, 7 | `corpus_passages.jsonl`; `document_splits.json`; `documents_core_500.jsonl` |
| S2R | [Pre-audit query and QA data](https://www.kaggle.com/datasets/alirezakazemifard/stage2-final-query-rag-raw) | Restricted | Stage 2c | `train_pairs.jsonl`; `valid_pairs.jsonl`; `test_pairs_internal.jsonl`; `rag_test_200.jsonl` |
| S2 | [Audited query–passage pairs](https://www.kaggle.com/datasets/alirezakazemifard/stage2-hybrid-final-audited-for-stage3) | Public | Stages 3–4 | `train_pairs.jsonl`; `valid_pairs.jsonl`; `test_pairs_internal.jsonl`; `optional rag_test_200.jsonl` |
| Q200 | [Corrected internal QA benchmark](https://www.kaggle.com/datasets/alirezakazemifard/stage2-rag-test-200-audited-corrected) | Public | Stage 5 | `rag_test_200_audited_corrected.jsonl` |
| M4 | [Fine-tuned multilingual E5 checkpoint](https://www.kaggle.com/datasets/alirezakazemifard/e5-base-persian-wiki-rag-best-epoch-model) | Public | Stages 5, 7 | `e5_base_persian_wiki_rag_best_epoch/` |
| R5 | [Full Stage 5 evaluation records](https://www.kaggle.com/datasets/alirezakazemifard/stage5-gpt-complete-sentence-results-v8) | Public | Stage 6 | `results/ or full Stage 5 ZIP` |
| Q100 | [External 100-question benchmark](https://www.kaggle.com/datasets/alirezakazemifard/rag-eval-100) | Public | Stage 7 | `rag_eval_100-2.json` |

Use **Add Input** in the Kaggle notebook editor to attach the corresponding datasets. Keep only one intended version of each input mounted. Kaggle mount paths can vary; inspect `/kaggle/input` and set the notebook's input candidates or path overrides if needed. Use the corrected Q200 artifact for the reported Stage 5 protocol. For historical Stage 3/4 optional RAG-split metrics, use the original Stage 2 QA file (S2 `data/rag_test_200.jsonl`). Do not attach Q200 to those runs unless defining a new comparison. The older optional QA file in S2 is not a substitute for Q200.

The selected checkpoint is also an independent model artifact: attach M4 and use its `e5_base_persian_wiki_rag_best_epoch` directory when running Stages 5 or 7 without retraining. The base model is [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base).

## Recommended inputs by task

| Task | Attach to the notebook |
|---|---|
| Rebuild corpus (Stage 1) | S0 |
| Generate new supervised pairs and questions (Stage 2a/2b) | S1; Stage 2a output for Stage 2b |
| Audit newly generated data (Stage 2c) | Stage 2a/2b outputs; historical S2R is restricted |
| Reproduce baseline / train and evaluate E5 (Stages 3/4) | S1, S2 |
| Run the recorded internal RAG protocol (Stage 5) | S1, Q200, M4 |
| Analyze recorded complete results without API/GPU (Stage 6) | R5 |
| Run external evaluation (Stage 7) | S1, M4, Q100 |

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

## Reproduce the recorded experiments

Attach the original Kaggle inputs listed above if you have access. The following archive extraction route is an alternative for a local copy of the original experiment artifacts.

If the original project archive is available to you, extract its named inputs:

```bash
python scripts/prepare_local_inputs.py /path/to/experiment-archive.zip
```

The script expects `stage1/` and `stage2/` entries containing the files named above. It creates `local_inputs/corpus`, `local_inputs/pairs`, and `local_inputs/rag_test`. Mount the corresponding folders as Kaggle inputs with authorized access. For historical Stage 3/4 optional QA metrics, obtain the original QA file from S2 rather than the corrected Stage 5 file. Do not attach duplicate file variants: notebooks search mounted directories recursively.

1. Import Stage 3, attach S1 and S2 (including the historical optional QA file when reproducing its RAG-split metrics), then run all cells.
2. Import Stage 4 with the same inputs. Retain the selected model directory (including configuration and model weights) for stages 5 and 7. Validation MRR@10, not test performance, determines the checkpoint.
3. Import Stage 5 with the corpus, model and corrected 200-question file. Use the dataset slug `stage2-rag-test-200-audited-corrected` or set `AUDITED_RAG_TEST_CANDIDATES` in the configuration and input-location cells. A 20-question smoke run (`MAX_RAG_QUESTIONS = 20`) can verify the API; use 200 for the reported protocol. Save the full output ZIP.
4. Stage 6 reads the complete Stage 5 ZIP or results folder. Set `STAGE5_ZIP_PATH` or `STAGE5_RESULTS_DIR_OVERRIDE` to its mounted path. A summary JSON alone cannot reproduce paired analysis. Existing full Stage 5 outputs can be used without running Stage 5 again.
5. Stage 7 uses S1, M4 and Q100 from the artifact index. The external question file is hosted separately on Kaggle; respect its applicable terms and provider rights.

## Run a new experiment

Run Stage 1 with the source text dataset. Generate the supervised query-passage pairs in Stage 2a (set `RUN_MODE = "pilot"` for a small preliminary run; `full_strict` for the full protocol). Generate separate RAG evaluation questions in Stage 2b and audit both datasets with Stage 2c. Manually review the final 200-question set. Stages 3 and 4 can then train and evaluate using the new corpus and pair sets.

Stage 5 contains two explicit identity checks for the historical corrected question `rag_q_000004`. These are intentional guards for the recorded experiment. A new benchmark must use its own validated identity checks and input path in those two cells, not masquerade as the original 200-question file. Record the new corpus and question-set checksums, model IDs, hyperparameters and dependency versions. New results are not exact reproductions of the recorded results.

## Data sources and rights

The text corpus is derived from Persian Wikipedia via [miladfa7/Persian-Wikipedia-Dataset](https://github.com/miladfa7/Persian-Wikipedia-Dataset). Follow the upstream dataset terms and applicable Wikipedia attribution and share-alike obligations for any redistribution. Model and API access are governed by their own terms. The repository does not redistribute raw corpus text, generated datasets, external questions or weights. The processed corpus, audited pairs, corrected internal benchmark, checkpoint, complete Stage 5 records and external benchmark are linked in the artifact index. The [base E5 model](https://huggingface.co/intfloat/multilingual-e5-base) is MIT-licensed; consult the checkpoint dataset page for its terms and retain upstream notices. Wikipedia-derived text is subject to the applicable attribution and share-alike requirements; see the [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content). Access to a dataset does not independently grant redistribution rights.

## Offline verification

```bash
python scripts/check_release.py
python scripts/summarize_results.py
```

These checks inspect the distributed notebooks and independently recalculate paired retrieval and RAGAS means from the released numeric records; they do not verify model quality or rerun historical API calls.

## Verify the experimental artifacts

After extracting the corresponding Kaggle dataset, run:

```bash
python scripts/verify_artifacts.py S1 /path/to/extracted/corpus
python scripts/verify_artifacts.py S2 /path/to/extracted/pairs
python scripts/verify_artifacts.py Q200 /path/to/extracted/corrected-benchmark
python scripts/verify_artifacts.py R5 /path/to/extracted/stage5-results
```

The [manifest](artifact_manifest.json) records the archived reference file hashes. It does not assert that a mutable Kaggle dataset's current version matches those bytes. For S1 and S2, the canonical files were cross-checked against both archived copies where available. Q200 is byte-identical in both archives; relative to the historical S2 QA file it contains 17 modified records (16 question-text edits). Retain both versions for their respective experiments. The checkpoint, external benchmark and pre-audit data are referenced by location only because reference hashes are not available. Use the exact matching Kaggle version and record its version number in subsequent runs.
