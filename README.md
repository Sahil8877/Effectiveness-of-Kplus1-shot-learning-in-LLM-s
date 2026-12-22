# How many documents does an AI model need to answer well?

MSc Data Science dissertation project, University of Glasgow (submitted January 2025).
Dissertation title: *Analysis of Document-Level Utility in RAG*.

Retrieval Augmented Generation (RAG) gives a language model documents to read before it answers a question. This project measures how much each of those documents helps.

## What I found

1. **Documents help.** Giving Llama 3 retrieved documents improved its average answer score by about 5 to 15% compared with giving it none.
2. **The first few documents do most of the work.** The smallest context tested already gave about 60 to 90% of the best improvement seen.
3. **More is not always better.** Gains level off after about 5 to 7 documents.
4. **Many documents are redundant.** Once several documents are present, removing any one of them usually changes the answer score very little.

In practice, putting the best documents first matters more than adding a long list of documents.

## The results

<p align="center">
  <img src="images/figure_5_1_document_utility.png" width="850" alt="Four line charts of average utility for 1 to 10 documents, by retriever and test set">
  <br><em>Figure 5.1. <code>k</code> is the context size. A utility of 0.10 means a 10% higher answer score.</em>
</p>

How much of the best gain comes from the smallest context (values read from the chart, so approximate):

| Test set | Retriever | Gain at k = 1 | Best gain | Share reached at k = 1 |
|---|---|:---:|:---:|:---:|
| TREC DL 2019 | BM25 | 5.4% | 8.9% (k = 8) | 61% |
| TREC DL 2020 | BM25 | 10.7% | 12.3% (k = 8) | 87% |
| TREC DL 2019 | MonoT5 | 8.0% | 9.4% (k = 7) | 85% |
| TREC DL 2020 | MonoT5 | 14.1% | 15.2% (k = 10) | 93% |

MonoT5 gave a bigger gain than BM25 at k = 1 on both test sets, which suggests that ranking quality matters.

### What the three lines mean

In the formulas below:

- **S** is the answer score (BERTScore F1) when the model is given those documents.
- **n** is the number of documents in the context.
- **D<sub>i</sub>** is document number i.
- **C<sub>i</sub>** is the first i documents, so C<sub>0</sub> means no documents.

**Holistic (HOL):** how much better is the answer with all the documents than with none?

<p align="center">
  <img src="images/formula_holistic.png" width="560" alt="HOL = (S(all documents) - S(no documents)) / S(no documents)">
</p>

**Additive (ADD):** how much does each added document help, on average?

<p align="center">
  <img src="images/formula_additive.png" width="560" alt="ADD = average over i of (S(C_i) - S(C_i-1)) / S(C_i-1)">
</p>

**Counterfactual (CF):** how much does the score depend on any single document? A positive value means the answer gets worse when a document is removed.

<p align="center">
  <img src="images/formula_counterfactual.png" width="560" alt="CF = average over i of (S(all documents) - S(all except D_i)) / S(all except D_i)">
</p>

### Do the three measures agree?

HOL and ADD move together closely (correlation of 0.98 or higher), as expected, because the added gains build up to the overall gain. CF is only weakly to moderately related to either, so an overall gain can hide documents that add nothing.

<p align="center">
  <img src="images/figures_5_2_5_3_scatter.png" width="850" alt="Two scatter plots: overall gain against added documents in a tight line, and against removing one document in a loose cloud">
  <br><em>From Figures 5.2 and 5.3: TREC DL 2019 with BM25 at k = 5.</em>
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
| Context size (k) | 1 to 10, each compared with no documents |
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

I started from a codebase that could call the language model and run question answering tests. I added the document-level utility study on top of it:

| File | What it does |
|---|---|
| `rag-random_kplus1shot_prompt1.py` | Generates answers with no documents, with all documents, and with each document removed in turn |
| `kplus1_evaluation_result_full_new_prompt.py` | Scores every version of the answer with BERTScore |
| `compose_prompts_kplus1.py` | Builds the prompts for each version |
| `utility_tools.py` | Turns scores into utility values |
| `eval_results/` | Early analysis notebooks and charts |

## Running it

You need Python with `llama-cpp-python`, `torch`, `pandas`, `evaluate` and `bert-score`, plus:

- **The model:** [Meta-Llama-3-8B-Instruct.Q8_0.gguf](https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF), saved in the `llama_tools/` folder.
- **The prepared data:** the scripts read queries, relevance labels and passages from `middle_products/`. That folder is not in the repository. The `prepare_msmarco*.py` scripts were used to build it from MS MARCO.

Generate answers:

```bash
python rag-random_kplus1shot_prompt1.py 3 1 5 10 0 0.3 19 bm25
```

The arguments are: documents per prompt minus one (`3` means 4 documents), step, model calls per question, documents from the top, documents from the end, temperature, dataset (`19` or `20`) and retriever.

This version of the script always reads the BM25 rankings, so use `bm25`. It also stops adding documents at 300 words, which is about 5 passages. To test larger contexts, raise `max_tokens` in the script.

Score them, after creating an `eval_results` folder if it is missing:

```bash
python kplus1_evaluation_result_full_new_prompt.py 3 5 19 10 0 _prompt1 bm25
```

The arguments are: documents per prompt minus one, model calls per question, dataset, documents from the top, documents from the end, file suffix and retriever.

## Credit

The starting codebase came from the research of Fangzheng Tian, a PhD researcher at the time, whose support is acknowledged in the dissertation. The dissertation was supervised by Dr Debasis Ganguly at the University of Glasgow.
