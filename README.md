# What Enron Talked About: Topics, Sentiment and Transfer Learning on 500,000 Emails

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Elias254/enron-email-analysis/blob/main/Enron_Email_Analysis.ipynb)

The Enron corpus is one of the few large collections of real corporate email: about 500,000 messages from roughly 150 employees, released during the investigation into the company's collapse in 2001. This project cleans the corpus and studies it from four angles:

* **Topics:** what did people write about, and how did that change as the company fell apart? *(NMF topic model)*
* **Sentiment:** how differently do a rule-based model (VADER) and pretrained transformers (FinBERT, Twitter-RoBERTa) read business email?
* **Transfer learning:** how far can a pretrained transformer adapt to a new domain if its "brain" (the 12 transformer
  blocks) stays frozen and only its **input layer** (word embeddings) and **output layer** (classifier) are trained?
* **Supervised topic classification:** can a small **Keras** network learn the topics from the words alone?

Every experiment runs on three nested random samples (200k, 400k and 500k emails) and with three seeds (42, 123, 2024),
so each result shows whether it depends on the amount of data or on chance.

**Interactive reports** (Plotly; zoom and hover):
[main results](https://github.com/Elias254/Enrol-Email-Analysis/blob/main/reports/report_500k_seed42.html) ·
[all metrics across sizes and seeds](https://github.com/Elias254/Enrol-Email-Analysis/blob/main/reports/summary_report.html) ·
[seed stability](https://github.com/Elias254/Enrol-Email-Analysis/blob/main/reports/seed_stability_report.html) ·
[ablation](https://Elias254.github.io/enron-email-analysis/reports/ablation_report.html) ·
[tokenizers](https://github.com/Elias254/Enrol-Email-Analysis/blob/main/reports/tokenizer_report.html)

---

## Key findings

1. **Eight stable topics.** Enron email splits into personal conversation, energy markets, requests and approvals,
   contract drafting, gas trading files, meetings, gas deal operations and legal work. The topics are coherent
   (NPMI 0.24), almost never share top words (diversity 0.96) and are essentially settled from 400k emails onwards.
2. **The collapse is visible in the topic mix.** Contract drafting falls from 23% of monthly email (1999 – mid-2000)
   to 9% in the last quarter of 2001. Personal conversation rises from 23% to 33%, and energy-market discussion peaks
   at 22% in July – September 2001.
3. **Tone darkens as the company fails.** Every transformer model sees the share of negative emails rise towards
   the bankruptcy. For the fine-tuned model it climbs from 13.5% (mid-1999 to mid-2000) to 17.6% (October to December 2001).
4. **The sentiment models barely agree.** VADER calls 75% of emails positive, FinBERT calls 95% neutral and RoBERTa
   77% neutral. Their labels agree only slightly beyond chance (Cohen's κ 0.03–0.15), although their scores rank
   emails more alike (Spearman ρ 0.35–0.56).
5. **Adapting only the input and output layers works.** Training 32% of RoBERTa's weights, with the brain frozen,
   raises macro-F1 on held-out silver labels from **0.73 to 0.93** and cuts calibration error by two thirds.
6. **The topics are learnable but lexical.** A Keras network predicts the topic of clearly assigned emails with
   **96.8% accuracy** (majority baseline 32%). Sentence-embedding clusters, however, agree only weakly with the topics
   (NMI 0.17): the topics capture *how people write* more than *what they mean*.
7. **Cleaning matters more than modelling tricks.** Removing exact and near duplicates cut the 500,000 sampled emails
   to 216,328 (57% fewer). In the ablation, the apparent coherence gain from two-word phrases disappears entirely once overlapping
   word pairs are excluded.

---

## Data preparation

| Step | Emails | What happens and why |
|---|---|---|
| Random sample | 500,000 | Drawn from one fixed random order. The raw CSV is sorted by mailbox, so the first *n* rows would cover only a few people. |
| Exact de-duplication | 246,857 | The same email is stored in several folders (`sent`, `_sent_mail`, `all_documents`). |
| Near-duplicate removal | 216,328 | MinHash + LSH (Jaccard ≥ 0.8) removes 30,529 near-copies: newsletters, automated notices and forwards with small edits. Near-copies in both training and test data would also inflate test scores. |
| Boilerplate stripping | 105,677 emails changed | Quoted replies, disclaimers, signature blocks (phone numbers, addresses), BlackBerry footers and calendar templates are removed, because they repeat the same words thousands of times. |
| Fixed split | 151,317 / 32,524 / 32,487 | One train / validation / test split (70 / 15 / 15), made once, so every model and seed is evaluated on the same emails. |

Stop-words include standard English, email words, Enron routing codes (`ect`, `hou`) and 1,593 name words taken from
the addresses of frequent senders, so that topics describe *what* emails are about rather than *who* wrote them. Topic models use lower-case,
letters-only text. Sentiment models get the natural text, because VADER and the transformers use punctuation and
capitals as signals.

---

## Results

All figures are for the 500k sample, averaged over three seeds unless stated otherwise.

### 1. Topics (NMF, K = 8)

![Top words per topic](figures/02_top_words.png)

| Topic | Share | Top words | Interpretation |
|---|---|---|---|
| T4 | 28.3% | work, did, great, friday, talk, got, weekend, night | Personal and social conversation |
| T1 | 18.4% | energy, market, power, company, california, price, trading | Energy markets and the California crisis (many circulated news digests) |
| T7 | 16.6% | list, report, request, questions, contact, approval, click, access | Requests, lists and system-access approvals |
| T3 | 12.6% | agreement, draft, letter, comments, review, isda, revised | Contract drafting (ISDA and other agreements) |
| T8 | 8.9% | gas, xls, fyi, natural gas, hpl, file, contract, ena | Gas trading files and FYI forwards |
| T2 | 8.0% | meeting, attend, conference, discuss, room, staff meeting | Meetings and scheduling |
| T5 | 4.5% | deal, changed, meter, price, sitara, volume, confirm | Gas deal operations: deal changes, meters, volumes |
| T6 | 2.7% | legal, legal department, gisb, credit, north america | Legal department (ENA Legal, gas contracts, credit) |

| Metric | Value | Reading |
|---|---|---|
| NPMI coherence (mean / weakest topic) | 0.241 / 0.180 | Every topic's top words co-occur well above chance (0). |
| NPMI without overlapping word pairs | 0.226 | Bigrams add only 0.015, so the coherence is genuine. |
| Diversity / redundancy | 0.96 / 0.006 | Topics hardly share top words. |
| Largest topic / size entropy | 28.4% / 0.90 | No topic swallows the corpus. |
| Emails clearly assigned to one topic | 64% | The rest genuinely mix several themes. |
| Number of topics favoured by quality alone | 4 | Quality favours few, broad topics. We keep 8 because broad topics merge distinct business themes. |

**Over time.** Contract drafting fades as deal-making stops, from 23% of monthly emails to 9% by the end of 2001 and 5%
in 2002. Energy-market discussion peaks in July – September 2001, and personal conversation and administrative requests grow during
the collapse. Mailboxes in the archive cover different periods, so part of these shifts reflects *whose* email
survives, not only what people wrote about.

![Topics over time](figures/03_topics_over_time.png)

### 2. Sentiment: rule-based vs. pretrained transformers

![Sentiment by model](figures/04_sentiment_by_model.png)

| Pair | Cohen's κ | Raw agreement | Spearman ρ of scores |
|---|---|---|---|
| VADER – FinBERT | 0.03 | 19% | 0.35 |
| VADER – RoBERTa | 0.10 | 33% | 0.41 |
| FinBERT – RoBERTa | 0.15 | 78% | 0.56 |
| RoBERTa – fine-tuned RoBERTa | 0.48 | 72% | 0.88 |

The models rank emails more similarly than their labels suggest. They mainly differ in *where they draw the line*:
VADER reads politeness ("thanks", "great", "please") as positive, while FinBERT, trained on financial news, calls almost all
business email neutral. VADER even rates contract drafting and legal email as the most positive topics (polarity 0.54
and 0.53), which reflects formal, courteous vocabulary rather than mood. RoBERTa and the fine-tuned model agree that personal
conversation is the warmest topic and gas deal operations the most neutral.

![Polarity by topic](figures/06_polarity_by_topic.png)

![Negative emails over time](figures/05_negative_over_time.png)

### 3. Transfer learning with a frozen brain

The 12 transformer blocks of Twitter-RoBERTa stay frozen. Only the word embeddings (input layer) and the classifier
head (output layer) are trained: 39.6M of 124.6M weights (32%). Labels are *silver labels*, meaning emails where VADER
and FinBERT agree (6,255 training emails, balanced across classes). RoBERTa takes no part in labelling, so its
before / after comparison is fair.

| Held-out silver test set (1,410 emails) | Before | After |
|---|---|---|
| Macro-F1 | 0.733 | **0.930** |
| Matthews correlation | 0.628 | 0.896 |
| ROC-AUC | 0.942 | 0.988 |
| Expected calibration error | 0.084 | 0.026 |

![Fine-tuning before and after](figures/07_finetuning_before_after.png)
![Learning curve](figures/08_finetuning_learning_curve.png)

Across all nine runs the fine-tuned macro-F1 stays between 0.923 and 0.933, and two seeds label the same email the same
way 95–98% of the time. Validation loss was still falling at the last epoch, so a longer schedule would likely add a
little more.

### 4. Keras topic classifier

`TextVectorization → Embedding(64) → GlobalAveragePooling1D → Dense(64, ReLU) → Dense(8, softmax)`, 1.28M weights,
trained on the NMF topics of the training emails.

| Metric | Value |
|---|---|
| Accuracy on clearly assigned test emails | **96.8%** (majority baseline 31.9%) |
| Macro-F1 / Cohen's κ | 0.967 / 0.961 |
| Accuracy on *all* test emails, including mixed-topic ones | 87.2% |
| Calibration error (ECE) | 0.005 |

The network fits the training set almost perfectly within a few epochs, while validation loss bottoms out around
epoch 4. Early stopping keeps the best weights. Since the labels come from the topic model itself, this shows that the
topics are consistent and learnable, not that they are "true" categories.

![Keras F1 per topic](figures/09_keras_f1_per_topic.png)

### 5. Do the topics reflect meaning?

MiniLM sentence embeddings clustered with K-Means (K = 8) agree only weakly with the NMF topics (NMI 0.17, ARI 0.12),
and the embeddings themselves form little cluster structure (silhouette 0.03). Business emails blend several themes in
meaning even when their vocabulary is distinct, so the NMF topics are best read as patterns of word use.

### 6. Ablation: bigrams vs. single words vs. lemmatization (same 20,000 emails)

| Variant | Best K | NPMI | NPMI without overlapping pairs | Quality |
|---|---|---|---|---|
| Words + bigrams | 5 | 0.190 | **0.173** | 0.186 |
| Single words | 4 | 0.173 | 0.173 | 0.169 |
| Single words, lemmatized (spaCy) | 4 | 0.159 | 0.159 | 0.155 |

Bigrams appear to raise coherence. Once pairs where a phrase overlaps its own words (e.g. "legal" / "legal department")
are excluded, the bigram model scores exactly what single words score: the gain is an artefact. Lemmatization lowers
coherence, so it is not worth its cost here. Bigrams stay in the main model because phrases such as "natural gas" and
"staff meeting" make topics easier to read.

![Ablation](figures/10_ablation.png)

### 7. Robustness

* **Sample size:** results are nearly identical at 200k, 400k and 500k. At 400k, six of the eight topics have exactly
  the same top-10 words as at 500k, and the other two share 9 of their 10.
* **Seeds:** at 400k and 500k all seeds find the same topics (adjusted Rand index 0.99). At 200k one seed settled on
  a slightly worse solution that merged gas into the energy topic (quality 0.205 vs. 0.232). This is a reminder that NMF
  has several local optima when data is scarcer.

![Quality by sample size](figures/11_quality_by_size.png)

---

## Limitations

* **No true sentiment labels.** Fine-tuning scores measure agreement with a VADER + FinBERT consensus, and that
  consensus favours clear-cut emails. Because the model trains on balanced classes, it labels more emails negative
  (16%) than any of the base models. Use it for comparisons over time and between topics, not as an absolute share.
* **Truncation.** About a third of emails are longer than the 128 tokens the transformers read, so their tone is
  judged mostly from the opening.
* **The archive is not a random sample of Enron.** It holds the mailboxes of about 150 employees, mostly senior
  staff and traders, and some mailboxes cover only part of the period.
* **The Keras classifier learns the topic model's labels**, which were derived from all emails' words. It shows the
  topics are learnable, not that it understands email.

---

## How to run

1. Open the notebook in Colab (badge above) and select a **T4 GPU** runtime.
2. Run all cells. The Kaggle dataset downloads automatically via `kagglehub`. Results are saved to Google Drive in
   `enron_analysis/`.
3. The full plan (3 seeds × 3 sizes) takes about 2–3 hours on a T4. The notebook resumes where it stopped:
   prepared emails, sentiment scores and finished runs are cached, and `SESSION_BUDGET_MIN` ends a session cleanly
   between runs. For a quick test, set `SEEDS = [42]` and `SIZES = [200_000]`.

Exact package versions are in [`requirements.txt`](requirements.txt). Every run folder also stores its full
configuration (`config.json`).

## Repository structure

```
├── Enron_Email_Analysis.ipynb   # the complete pipeline
├── requirements.txt             # exact package versions used
├── figures/                     # charts shown in this README
├── reports/                     # interactive Plotly reports (served by GitHub Pages)
└── results/                     # summary tables (no email text)
```

## Data and models

* **Data:** [Enron Email Dataset](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset) (Kaggle), from the
  CMU release of the FERC corpus. The data itself is not included in this repository.
* **Models:** [FinBERT](https://huggingface.co/ProsusAI/finbert),
  [Twitter-RoBERTa sentiment](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest),
  [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and
  [VADER](https://github.com/cjhutto/vaderSentiment).
* The corpus contains real people's email. This repository publishes only aggregate results and topic words.

## License

MIT. See [LICENSE](LICENSE).
