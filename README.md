# Persian Wikipedia RAG

A Persian-language retrieval-augmented generation (RAG) research project investigating how domain-specific fine-tuning of a multilingual dense retriever affects retrieval quality and grounded question answering. The experiments compare pretrained and fine-tuned E5 under a shared corpus, retrieval pipeline, and answer generator.

**Author:** Alireza Kazemifard · Graduate research coursework in computer engineering

## Overview

- Persian corpus normalization, sentence-aware chunking and document-level splits.
- Evidence-grounded question generation and hybrid quality auditing.
- Dense retrieval using multilingual E5 and FAISS.
- Retriever fine-tuning with validation-based checkpoint selection.
- End-to-end Persian question answering, RAGAS evaluation and paired statistical analysis.
- External evaluation to examine generalization beyond the internal benchmark.

## Pipeline

```mermaid
flowchart TD
    A[1. Persian Wikipedia corpus] --> B[2. Query and QA generation + audit]
    B --> C[3. Baseline retrieval]
    B --> D[4. E5 fine-tuning]
    C --> E[5. RAG and RAGAS evaluation]
    D --> E
    E --> F[6. Paired analysis]
    D --> G[7. External evaluation]
    A --> G
```

| Stage | Notebook(s) | Main input | Output / purpose |
|---|---|---|---|
| 1 | [01-prepare-corpus-v5-clean-chunking.ipynb](notebooks/stage1/01-prepare-corpus-v5-clean-chunking.ipynb) | Persian Wikipedia text files | Normalized text; sentence-based chunks, document-level splits, duplicate audit |
| 2a | [02a_generate_query_passage_pairs_deepseek_strict.ipynb](notebooks/stage2/02a_generate_query_passage_pairs_deepseek_strict.ipynb) | Corpus, document splits | DeepSeek-generated training/validation/test query-passage pairs and initial RAG questions |
| 2b | [02b_generate_rag_test_set_deepseek_strict.ipynb](notebooks/stage2/02b_generate_rag_test_set_deepseek_strict.ipynb) | Corpus test split, internal test pairs if available | Independent 200-question RAG evaluation set; rules and LLM judging |
| 2c | [02c_stage2_quality_audit_filter.ipynb](notebooks/stage2/02c_stage2_quality_audit_filter.ipynb) | Generated pairs and RAG questions | Rule-based and semantic audit, confirmed rejection and top-up; final 200-question file subsequently manually corrected |
| 3 | [03_baseline_retrieval_faiss.ipynb](notebooks/stage3/03_baseline_retrieval_faiss.ipynb) | Audited pairs, corpus, optional QA set | Normalized embeddings and FAISS IndexFlatIP; Recall, MRR, nDCG, MAP |
| 4 | [04_finetune_e5_best_epoch_validation.ipynb](notebooks/stage4/04_finetune_e5_best_epoch_validation.ipynb) | Audited pairs and corpus | E5 fine-tuning, validation MRR@10 checkpoint selection (epoch 2 in saved run), internal test comparison, model ZIP |
| 5 | [05_rag_generation_ragas_v8.ipynb](notebooks/stage5/05_rag_generation_ragas_v8.ipynb) | Corpus, corrected 200-question test, trained checkpoint | Top-3 retrieval, Persian answers with GPT-4o-mini, RAGAS metrics using Grok-4.1 Fast Reasoning |
| 6 | [06_final_analysis_v8_report_assets.ipynb](notebooks/stage6/06_final_analysis_v8_report_assets.ipynb) | Complete Stage 5 results directory or ZIP | Paired retrieval transitions, McNemar test, per-question diagnostics, plots and examples |
| 7 | [07_external_test_evaluation.ipynb](notebooks/stage7/07_external_test_evaluation.ipynb) | Corpus, checkpoint, instructor's 100-question external test | Approximate retrieval evaluation and RAGAS; external generalization analysis |

## Experimental setup

| Component | Configuration |
|---|---|
| Corpus | 2,777 Persian Wikipedia documents; 50,035 passages |
| Core document splits | 400 train / 50 validation / 50 test |
| Supervised query-passage pairs | 4,984 train / 347 validation / 449 test |
| Evaluation | 200 internal RAG questions; 100 external questions |
| Retriever | `intfloat/multilingual-e5-base` |
| Index | FAISS `IndexFlatIP` with normalized embeddings |
| Fine-tuning | 5 epochs maximum; batch size 16; learning rate 2e-5; validation MRR@10 selection |
| Selected checkpoint | Epoch 2 |
| Generation | `gpt-4o-mini`, top 3 retrieved contexts |
| Evaluation judge | `grok-4-1-fast-reasoning` via RAGAS |

The document splits govern supervised training and evaluation; the complete corpus is indexed for retrieval. ID-level integrity checks found no shared core document IDs between splits or invalid passage references. See [dataset integrity audit](results/dataset_integrity_audit.json).

## Results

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

### Paired analysis

![Validation metrics by epoch](results/figures/fig03_validation_metrics_by_epoch.png)

![Internal RAGAS evaluation](results/figures/fig06_ragas_v8.png)

![Paired Gold Hit@3 transitions](results/figures/fig08_hit3_transitions.png)

On the 200-question audited RAG benchmark, both retrievers retrieved the reference passage in their top three for 181 questions. Fine-tuned E5 succeeded exclusively on 7, base E5 on 3, and neither on 9. The two-sided exact McNemar test gives p = 0.34375; the observed Hit@3 difference is not statistically significant at the 0.05 level. Paired RAGAS tests are exploratory and unadjusted for multiple comparisons.

See [aggregate results](results/), [statistical analysis](results/stage6/) and [all nine figures](results/figures/).

## Getting started

```bash
git clone https://github.com/Alireza-Kazemifard/persian-wikipedia-rag.git
cd persian-wikipedia-rag
python scripts/check_release.py
python scripts/summarize_results.py
```

These commands require Python 3.10+ and no API key or GPU. They validate notebook syntax and recalculate the recorded paired evaluation from the distributed numeric records. They do not train the retriever or generate new answers.

For full experiments, follow the [execution guide](docs/REPRODUCIBILITY.md). The notebooks target Kaggle; use separate sessions for each stage. The guide specifies the input datasets, dependency setup, API configuration and output handoffs.

## Repository structure

```text
notebooks/             Seven experimental stages (nine notebooks)
results/               Aggregate metrics, integrity audit and figures
scripts/               Input preparation and offline validation tools
docs/                  Experimental execution guide
LICENSE                MIT software license
```

## Datasets and model checkpoint

| Artifact | Location | Access |
|---|---|---|
| Raw Persian Wikipedia | [Kaggle source](https://www.kaggle.com/datasets/miladfa7/persian-wikipedia-dataset) | Public source |
| Processed corpus (50,035 passages) | [Stage 1](https://www.kaggle.com/datasets/alirezakazemifard/stage1-prepared-corpus-v5-fixed) | Public |
| Audited query–passage pairs (5,780) | [Stage 2](https://www.kaggle.com/datasets/alirezakazemifard/stage2-hybrid-final-audited-for-stage3) | Public |
| Corrected 200-question benchmark | [Q200](https://www.kaggle.com/datasets/alirezakazemifard/stage2-rag-test-200-audited-corrected) | Public |
| Fine-tuned E5 (epoch 2) | [Model checkpoint](https://www.kaggle.com/datasets/alirezakazemifard/e5-base-persian-wiki-rag-best-epoch-model) | Public |
| Complete Stage 5 records | [Evaluation artifacts](https://www.kaggle.com/datasets/alirezakazemifard/stage5-gpt-complete-sentence-results-v8) | Public |
| External 100-question benchmark | [External test](https://www.kaggle.com/datasets/alirezakazemifard/rag-eval-100) | Public (third-party benchmark; subject to its terms) |
| Pre-audit query/QA inputs | [Stage 2 raw](https://www.kaggle.com/datasets/alirezakazemifard/stage2-final-query-rag-raw) | Restricted |

The repository distributes aggregate and per-question numeric results, including [paired retrieval outcomes](results/stage6/paired_retrieval_transitions.csv) and [paired RAGAS scores](results/stage6/paired_ragas_scores_and_deltas.csv). The processed corpus, audited pairs, corrected internal benchmark, fine-tuned checkpoint and full Stage 5 records are available separately on Kaggle, as is the external benchmark. Dataset access and reuse are subject to the respective terms. Pre-audit inputs are not part of the public release; Stage 2a/2b can be run to generate new inputs for the audit stage. [Artifact manifest](docs/artifact_manifest.json) provides SHA-256 checksums for archived experimental inputs and Stage 5 records. The Stage 5 benchmark uses `rag_test_200_audited_corrected.jsonl` (200 records); the optional Stage 3/4 QA file is a distinct historical version and must not be substituted. See the [execution guide](docs/REPRODUCIBILITY.md) for exact stage inputs and verification.

## Limitations

Internal fine-tuning gains do not consistently transfer to the external benchmark. External retrieval relevance is approximated by answer matching, rather than manually curated passage labels. RAGAS scores are model-based estimates, and the document-ID audit does not rule out all semantic overlap or pretraining exposure. Stage 3/4 optional RAG-split scores and Stage 5 scores may use different question-set versions; they should not be compared as a matched benchmark. Exact historical reruns require the original artifacts and compatible model/API versions; newly generated evaluation sets define new experiments.

## References

- [Persian Wikipedia Dataset](https://www.kaggle.com/datasets/miladfa7/persian-wikipedia-dataset)
- [Multilingual E5](https://huggingface.co/intfloat/multilingual-e5-base)
- [FAISS](https://github.com/facebookresearch/faiss)
- [RAGAS](https://github.com/explodinggradients/ragas)

## License

The project source code and associated documentation are licensed under the [MIT License](LICENSE). External datasets, model weights, APIs and dependencies are governed by their respective licenses or terms; this license does not grant rights to those materials.
