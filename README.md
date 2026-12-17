# Persian Wikipedia RAG: retrieval, fine-tuning and evaluation

Graduate coursework by Alireza Kazemifard. This repository documents a Persian question-answering research pipeline comparing a pretrained multilingual E5 retriever against a domain-fine-tuned version, with FAISS retrieval and an identical answer generator. It is an experimental notebook project, not a deployed chatbot.

## Pipeline

```mermaid
flowchart TD
    A[1. Persian Wikipedia corpus] --> B[2. Query and QA generation + audit]
    B --> C[3. Baseline E5 retrieval]
    B --> D[4. E5 fine-tuning and validation selection]
    C --> E[5. RAG generation and RAGAS]
    D --> E
    E --> F[6. Paired analysis]
    D --> G[7. External test]
    A --> G
```

| Stage | Notebook(s) | Main input | Output / purpose |
|---|---|---|---|
| 1 | `notebooks/stage1/01-prepare-corpus-v5-clean-chunking.ipynb` | Persian Wikipedia text files | Normalized text; sentence-based chunks, document-level splits, duplicate audit |
| 2a | `notebooks/stage2/02a_generate_query_passage_pairs_deepseek_strict.ipynb` | Corpus, document splits | DeepSeek-generated training/validation/test query-passage pairs and initial RAG questions |
| 2b | `notebooks/stage2/02b_generate_rag_test_set_deepseek_strict.ipynb` | Corpus test split, internal test pairs if available | Independent 200-question RAG evaluation set; rules and LLM judging |
| 2c | `notebooks/stage2/02c_stage2_quality_audit_filter.ipynb` | Generated pairs and RAG questions | Rule-based and semantic audit, confirmed rejection and top-up; final 200-question file subsequently manually corrected |
| 3 | `notebooks/stage3/03_baseline_retrieval_faiss.ipynb` | Audited pairs, corpus, optional QA set | Normalized embeddings and FAISS IndexFlatIP; Recall, MRR, nDCG, MAP |
| 4 | `notebooks/stage4/04_finetune_e5_best_epoch_validation.ipynb` | Audited pairs and corpus | E5 fine-tuning, validation MRR@10 checkpoint selection (epoch 2 in saved run), internal test comparison, model ZIP |
| 5 | `notebooks/stage5/05_rag_generation_ragas_v8.ipynb` | Corpus, corrected 200-question test, trained checkpoint | Top-3 retrieval, Persian answers with GPT-4o-mini, RAGAS metrics using Grok-4.1 Fast Reasoning |
| 6 | `notebooks/stage6/06_final_analysis_v8_report_assets.ipynb` | Complete Stage 5 results directory or ZIP | Paired retrieval transitions, McNemar test, per-question diagnostics, plots and examples |
| 7 | `notebooks/stage7/07_external_test_evaluation.ipynb` | Corpus, checkpoint, instructor's 100-question external test | Approximate retrieval evaluation and RAGAS; external generalization analysis |

Stages 2a/2b/2c have been renamed to reflect their actual notebook contents; the original filenames were misleading. The original notebooks' computational methods are retained, except for hiding credential prefixes and preferring the corrected RAG question file at Stages 3/4 if it is available. The saved Stage 3/4 RAG-split results may reflect the older question file, so do not compare them directly with Stage 5 as if the questions were identical.

## Data and protocol

- Source: [Persian Wikipedia Dataset](https://www.kaggle.com/datasets/miladfa7/persian-wikipedia-dataset), with source project [miladfa7/Persian-Wikipedia-Dataset](https://github.com/miladfa7/Persian-Wikipedia-Dataset).
- 2,777 source documents represented in 50,035 passages. Core documents: 400 training, 50 validation, 50 test; 2,277 additional corpus-only documents. Non-overlapping sentence chunks target 60 words (30–120 words accepted).
- Final audited pairs: 4,984 training, 347 validation, 449 internal test; corrected RAG test: 200 questions.
- The full corpus is the retrieval search space; document splitting separates supervised query-passage sets, not the retrieval index. Stage 4 selects a checkpoint using validation MRR@10 (not test metrics). This does not prove that all semantic overlap or LLM pretraining leakage is absent.
- `results/dataset_integrity_audit.json` contains an independent ID-level check of the supplied archive: no shared document IDs across splits, no missing passage references or split/document mismatches. It does not validate every question/answer semantically.

## Reproduce on Kaggle

The notebooks are Kaggle-oriented; they are not a one-command local pipeline. Use a separate notebook session for each stage (especially stages 5 and 7, whose install cells pin legacy RAGAS/LangChain versions and may alter FAISS). Enable Internet for downloading models and dependencies; GPU is strongly recommended for stages 3–5 and 7. Some stages consume paid LLM API calls. Review limits before running. Use the Kaggle Secret `AVALAI_API_KEY` for stages 2, 5 and 7; no key is included. The historical endpoint is `https://api.avalai.org/v1`; model availability and credentials must be checked separately. Never paste credentials into notebooks. Stage 6 does not require paid API calls.

### Route A — reuse the archived data

If you have access to the original coursework ZIP (`403532007-RAG-Project.zip`), extract the required input files locally using Python 3.10+:

```bash
python scripts/prepare_local_inputs.py /path/to/403532007-RAG-Project.zip
```

This creates `local_inputs/corpus`, `local_inputs/pairs`, and `local_inputs/rag_test`. Keep these private until redistribution rights have been verified. Upload each folder as a separate **private Kaggle dataset** and attach only the corresponding datasets to each notebook. For Stage 5 use the dataset slug `stage2-rag-test-200-audited-corrected` or update `AUDITED_RAG_TEST_CANDIDATES` in both configuration and input-location cells to match your actual mount. The final audited file must retain its original name `rag_test_200_audited_corrected.jsonl`; it has a guard for the corrected disambiguated question `rag_q_000004`.

1. Import the Stage 3 notebook; attach corpus, pairs and corrected RAG test. Run all cells. Save output ZIP and metrics.
2. Import Stage 4; attach the same inputs. Run all cells, preserve the best-model ZIP and retrieval results. Extract the model ZIP and attach the folder containing `config.json` and model weights to subsequent notebooks. Expected model directory: `e5_base_persian_wiki_rag_best_epoch`.
3. Stage 5: attach corpus, corrected RAG test and trained model; set the API secret and review pinned dependency install cells. First run a 20-question check with `MAX_RAG_QUESTIONS = 20` (separate output); use 200 for the final evaluation. Save the full result ZIP `stage5_gpt_complete_sentence_results_v8_audited_retrieval.zip`.
4. Stage 6: attach the **complete** Stage 5 results ZIP (or extracted `results/`); set `STAGE5_ZIP_PATH` or `STAGE5_RESULTS_DIR_OVERRIDE` to the mounted path. The summary JSON alone cannot reproduce the paired analysis.
   The supplementary private archive `final_delivery_RAG_v8_enhanced (2).zip` contains the complete Stage 5 results ZIP in `02_stage_outputs/`. If you possess it, you may skip the new Stage 5 run and attach that inner ZIP directly to Stage 6. This route reanalyzes saved outputs and requires neither retriever training nor paid LLM API calls. Do not publish the raw archive without verifying redistribution rights.
5. Stage 7: attach corpus, model and `rag_eval_100-2.json` if you have permission to use the instructor-provided test. This test file is not part of the supplied archive, so the original external test cannot be rerun from this repository alone.

### Route B — regenerate the corpus and QA data

Attach the original Persian Wikipedia text dataset to Stage 1 and run it. Attach its processed outputs (including `corpus_passages.jsonl` and `document_splits.json`) to Stage 2a, generate query-passage pairs, run Stage 2b with the internal test pairs available, and use the generated pairs plus the independent RAG question set as inputs to Stage 2c. Keep only the intended input files attached: notebooks discover paths recursively and duplicate filename variants may select unintended files. Manually review and correct the audited questions before using Stage 5; a newly generated set is not identical to the historic corrected set. Follow Route A from Stage 3. Stage 2 can incur significant API usage; use pilot configuration before a full run. For published comparisons, record all package versions, corpus checksum, question-set checksum and model identifiers. Exact historical environment lockfiles were not supplied.

## Recorded results (historical, not rerun here)

### Internal retrieval test (449 queries, Stage 4)

| Metric | Base E5 | Fine-tuned E5 |
|---|---:|---:|
| Recall@1 | 0.7661 | 0.7795 |
| Recall@5 | 0.9488 | 0.9354 |
| Recall@10 | 0.9577 | 0.9510 |
| MRR@10 | 0.8444 | 0.8460 |
| nDCG@10 | 0.8729 | 0.8721 |

### Audited RAG test (200 questions, Stage 5)

| Metric | Base E5 | Fine-tuned E5 |
|---|---:|---:|
| Gold Hit@3 | 0.9200 | 0.9400 |
| MRR@10 | 0.8606 | 0.8793 |
| Faithfulness | 0.9306 | 0.9683 |
| Context precision | 0.9104 | 0.9292 |
| Context recall | 0.9600 | 0.9750 |
| Answer relevancy | 0.8184 | 0.8340 |

### External instructor test (100 questions, Stage 7)

| Metric | Base E5 | Fine-tuned E5 |
|---|---:|---:|
| Approximate Recall@1 | 0.3700 | 0.3300 |
| Approximate Gold Hit@3 | 0.4300 | 0.4200 |
| Approximate MRR@10 | 0.4092 | 0.3795 |
| Faithfulness | 0.7433 | 0.7512 |
| Context precision | 0.7792 | 0.7275 |
| Context recall | 0.7000 | 0.7250 |
| Answer relevancy | 0.6728 | 0.7143 |

Fine-tuning improved several internal metrics, but the external retrieval results declined; the RAGAS results were mixed. External relevance labels were approximated using answer matching, so external retrieval metrics are not equivalent to curated passage-ID recall. RAGAS is an LLM-based evaluation, not a clinical or human ground-truth assessment. These results do not establish universal improvement.

## Saved figures and paired analysis (Stage 6)

The supplementary archive contains nine original aggregate plots and the complete historical Stage 6 outputs. Only aggregate plots and tables have been added here; raw passages, generated responses, question-level records, course report documents and model weights remain outside this repository.

![Validation metrics by epoch](results/figures/fig03_validation_metrics_by_epoch.png)

![Audited RAG test retrieval](results/figures/fig05_audited_rag_retrieval.png)

![Audited RAGAS results](results/figures/fig06_ragas_v8.png)

![Paired Gold Hit@3 transitions](results/figures/fig08_hit3_transitions.png)

On the 200-question audited RAG test, 181 questions were hits for both retrievers, 7 only for fine-tuned E5, 3 only for base E5, and 9 for neither. The exact two-sided McNemar test yielded p = 0.34375; the observed Hit@3 increase is not statistically significant at 0.05. Saved paired RAGAS tests are exploratory (unadjusted for multiple comparisons). The full aggregate tables are in [results/stage6](results/stage6/) and all nine figures in [results/figures](results/figures/).

The supplemental archive was checked against the original coursework: all eight overlapping notebooks have identical source code, and the core corpus, split definitions, pair sets, corrected RAG-test set, Stage 3/4 metrics and Stage 5 summary match byte-for-byte. It includes the complete Stage 5 result bundle, but does not include the trained E5 checkpoint or the instructor's external test file. The historical Stage 6 outputs have not been rerun in this packaging update.

## Repository contents and verification

- `notebooks/`: nine cleaned notebooks across seven stages.
- `results/`: saved aggregate metrics from original runs, external metrics extracted from saved notebook displays, and a fresh dataset integrity audit.
- `scripts/prepare_local_inputs.py`: extracts named input files from the private archive.
- `scripts/check_release.py`: offline syntax and basic credential-pattern checks.
- `results/release_validation.txt`: static-check log. All notebook outputs have been removed to reduce inadvertent data/key exposure; original metrics remain available separately.

```bash
python scripts/check_release.py
```

No GPU training or paid API execution was performed during this packaging review. Model weights, source corpus, generated question datasets, answer HTML reports, and instructor-provided test are deliberately not distributed here. Obtain permissions and verify upstream dataset/model licenses (including Wikipedia attribution/share-alike obligations) before redistribution. No code license is assigned automatically; the author should choose one after verifying source ownership. The original coursework and private archive remain the authoritative experimental record.
