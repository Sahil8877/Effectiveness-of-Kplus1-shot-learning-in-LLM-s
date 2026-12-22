# How many documents does an AI model need to answer well?

MSc Data Science dissertation project, University of Glasgow (submitted January 2025).
Dissertation title: *Analysis of Document-Level Utility in RAG*.

Retrieval Augmented Generation (RAG) gives a language model documents to read before it answers a question. This project measures how much each of those documents helps.

## What I found

1. **Documents help.** Giving Llama 3 retrieved documents improved its average answer score by about 5 to 15% compared with giving it none.
2. **The first document does most of the work.** One document alone gave about 60 to 90% of the best improvement seen.
3. **More is not always better.** Gains level off after about 5 to 7 documents.
4. **Many documents are redundant.** Once several documents are present, removing any one of them usually changes the answer score very little.

In practice, putting the best document first matters more than adding a long list of documents.

## The results

<p align="center">
  <img src="images/figure_5_1_document_utility.png" width="850" alt="Four line charts of average utility for 1 to 10 documents, by retriever and test set">
  <br><em>Figure 5.1. <code>k</code> is the number of documents given to the model. A utility of 0.10 means a 10% higher answer score.</em>
</p>

How much of the best gain comes from the first document (values read from the chart, so approximate):

| Test set | Retriever | Gain with 1 document | Best gain | Share from the first document |
|---|---|:---:|:---:|:---:|
| TREC DL 2019 | BM25 | 5.4% | 8.9% (8 documents) | 61% |
| TREC DL 2020 | BM25 | 10.7% | 12.4% (8 documents) | 86% |
| TREC DL 2019 | MonoT5 | 8.0% | 9.5% (7 documents) | 84% |
| TREC DL 2020 | MonoT5 | 14.2% | 15.2% (10 documents) | 93% |

MonoT5 gave a bigger gain than BM25 from the first document on both test sets, which shows why ranking quality matters.

### What the three lines mean

| Line | Question it answers |
|---|---|
| HOL (holistic) | How much better is the answer with all `k` documents than with none? |
| ADD (additive) | How much does each added document help, on average? |
| CF (counterfactual) | How much does the score depend on any single document? |

### Do the three measures agree?

HOL and ADD move together closely (correlation of 0.98 or higher). CF is only weakly to moderately related to either, so an overall gain can hide documents that add nothing.

<p align="center">
  <img src="images/figures_5_2_5_3_scatter.png" width="850" alt="Two scatter plots: overall gain against added documents in a tight line, and against removing one document in a loose cloud">
  <br><em>From Figures 5.2 and 5.3: TREC DL 2019 with BM25 and 5 documents.</em>
</p>

<p align="center">
  <img src="images/table_5_1_correlations.png" width="850" alt="Table of correlations between the three measures for 1 to 10 documents">
  <br><em>Table 5.1. Correlation between each pair of measures.</em>
</p>

## How it was tested

<p align="center">
  <img src="images/figure_3_1_workflow.png" width="850" alt="Workflow from question to retrieval, model answer, scoring and utility">
  <br><em>Figure 3.1. From a question to a utility score.</em>
</p>

| Part | Choice |
|---|---|
| Model | Llama 3 8B Instruct, 8 bit, run locally |
| Questions | 97 in total: 43 from TREC Deep Learning 2019 and 54 from 2020 |
| Documents | MS MARCO passages |
| Retrieval | BM25, and BM25 results re-ranked with MonoT5 |
| Documents per question | 0 to 10 |
| Answer score | BERTScore F1 against passages judged relevant |

<p align="center">
  <img src="images/figure_4_1_4_2_prompts.png" width="700" alt="Example prompts with two documents and with no documents">
  <br><em>Figures 4.1 and 4.2. The same question asked with two documents (top) and with none (bottom).</em>
</p>

## Limits

- BERTScore measures how close an answer is in meaning to a reference. It does not prove that the answer is correct.
- The results cover one model and two test sets.
- The notebooks in `eval_results` are early experiments. They are not the source of the final figures above.

## What I built

I started from a codebase that could call the language model and run question answering tests. I added the document level utility study on top of it:

| File | What it does | Starting point |
|---|---|---|
| `rag-random_kplus1shot_prompt1.py` | Generates answers with no documents, with all documents, and with each document removed in turn | `rag-random_kshot_prompt1.py` |
| `kplus1_evaluation_result_full_new_prompt.py` | Scores every version of the answer with BERTScore | `evaluation_result_full_new_prompt.py` |
| `compose_prompts_kplus1.py` | Builds the prompts for each version | `compose_prompts.py` |
| `kplus1_prompt1_tools.py` | Early helper from the first version, not used by the current scripts | `prompt1_tools.py` |
| `utility_tools.py` | Turns scores into utility values | New |
| `eval_results/` | Early analysis notebooks and charts | New |

I also made smaller edits to `llama_tools/llama_tools.py`, `compose_prompts.py`, `prompt1_tools.py`, `rag-random_kshot_prompt1.py`, `evaluation_result.py`, `evaluation_result_full_new_prompt.py` and `res/analyse_bm25_res_dl_19.py`. The other Python scripts are unchanged from the starting codebase.

Compare each file with its starting point to see what changed. This repository holds the code up to December 2024. The final analysis behind the dissertation figures came later and is not included here.

## Running it

You need Python with `llama-cpp-python`, `torch`, `pandas`, `evaluate` and `bert-score`, plus:

- **The model:** [Meta-Llama-3-8B-Instruct.Q8_0.gguf](https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF), saved in the `llama_tools/` folder.
- **The prepared data:** the scripts read queries, relevance labels and passages from `middle_products/`. That folder is not in the repository. The `prepare_msmarco*.py` scripts were used to build it from MS MARCO.

Generate answers:

```bash
python rag-random_kplus1shot_prompt1.py 3 1 5 10 0 0.3 19 mt5
```

The arguments are: documents per prompt minus one (`3` means 4 documents), step, model calls per question, documents from the top, documents from the end, temperature, dataset (`19` or `20`) and retriever (`bm25` or `mt5`, default `bm25`).

Score them, after creating an `eval_results` folder if it is missing:

```bash
python kplus1_evaluation_result_full_new_prompt.py 3 5 19 10 0 _prompt1 mt5
```

The arguments are: documents per prompt minus one, model calls per question, dataset, documents from the top, documents from the end, file suffix and retriever.

## Credit

The starting codebase came from the research of Fangzheng Tian, a PhD researcher at the time, whose support is acknowledged in the dissertation. The dissertation was supervised by Dr Debasis Ganguly at the University of Glasgow.
