# Consensus Replication

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

When many outlets cover the same story, how much do they agree? This pipeline collects political
and world news from 34 outlets, groups articles about the same event by embedding similarity,
and scores each story on how widely it was covered and how consistent the coverage's tone is,
weighting each outlet by a factuality rating. Each story also gets a short machine-written summary
of its shared claim.

Companion project: [ground-news-replication](https://github.com/grffn9/ground-news-replication)
uses the same collector and outlet ratings to predict an outlet's political bias from a single
article.

## Results

The committed run ([`Datasets/consensus_summary.csv`](Datasets/consensus_summary.csv)) covers
1,612 processed articles from 22 outlets, mostly published between 23 January and 3 February
2025. DBSCAN grouped 894 of them (55%) into 151 stories; the rest were left as unclustered noise.
Most stories are small (median 3 articles), and 11 have 10 or more.

Top stories by consensus metric:

| # | Top keywords | Articles | Weighted mean sentiment | Sentiment std | `consensus_metric` |
| --- | --- | --- | --- | --- | --- |
| 1 | trump, tariffs, canada, mexico | 185 | 0.01 | 0.79 | 32.8 |
| 2 | trump, gaza, israel, hamas | 68 | -0.30 | 0.76 | 14.0 |
| 3 | goma, congo, m23, rebels | 30 | -0.67 | 0.42 | 9.6 |
| 4 | usaid, agency, trump, musk | 42 | 0.07 | 0.74 | 8.8 |
| 5 | ukraine, russian, ukrainian, russia | 25 | -0.95 | 0.08 | 8.7 |
| 6 | somalia, isis, strikes, trump | 12 | -0.99 | 0.02 | 5.3 |
| 7 | best, album, grammy | 8 | 0.99 | 0.02 | 4.1 |
| 8 | helicopter, crash, black, hawk | 11 | -0.80 | 0.30 | 3.5 |

Sentiment is the VADER compound score (-1 to 1), weighted by outlet factuality. What the run
shows:

- **Size drives the score.** The tariff story ranks first by a wide margin because 185 articles
  covered it, even though its coverage had the widest spread of tone in the top ten.
- **Contested political stories split on tone; event stories do not.** The tariff, Gaza and
  USAID stories all have a sentiment spread of about 0.75 with means between -0.3 and 0.1, so
  outlets framed them in opposite directions. The Somalia strikes, the Grammys and the Ukraine story have
  spreads under 0.1: everyone wrote about them in the same register.
- **Summaries capture the shared claim.** The generated summary for the tariff cluster covers
  Trump's threat of tariffs on the EU, the 25% tariffs announced on Canada and Mexico, and the
  UK's response.

## Approach

1. **Collection** ([`Scripts/Data Collection.py`](Scripts/Data%20Collection.py)). Fetches
   politics and world RSS feeds for 34 outlets (US outlets from CNN and NPR to Newsmax and
   Breitbart, plus international ones such as BBC, Al Jazeera, SCMP, France 24 and Times of
   India) and [NewsAPI](https://newsapi.org/) results for `politics OR world`, all
   asynchronously with `aiohttp`. Full text is scraped with `newspaper3k` in a thread pool. Each
   article gets its outlet's bias and factuality rating from dictionaries in the same file.
2. **Text processing** ([`Scripts/Text Processing.py`](Scripts/Text%20Processing.py)). Strips
   HTML and boilerplate, then uses spaCy `en_core_web_sm` for lemmatized tokens, sentences and
   named entities, and NLTK VADER for a sentiment score and label.
3. **Topic modeling** ([`Scripts/Topic Modeling.py`](Scripts/Topic%20Modeling.py)). Fits
   BERTopic on full articles, splits each article into five-sentence chunks and re-fits a
   sub-model when an article spans several topics, then runs a second-level BERTopic within each
   top-level topic. This step is exploratory; its output is not used by the consensus step.
4. **Consensus** ([`Scripts/Consensus Algorithm.py`](Scripts/Consensus%20Algorithm.py)).
   - Embeds each article with `all-MiniLM-L6-v2` (sentence-transformers) and clusters with DBSCAN
     (cosine distance, `eps=0.3`, `min_samples=2`).
   - Weights each article by `1 / (1 + factuality_rating)`; lower ratings mean more factual, so
     Reuters and C-SPAN (0.0) count fully and Newsmax (7.6) counts about 0.12.
   - Per cluster: weighted size, weighted mean and standard deviation of sentiment, top TF-IDF
     keywords, and `consensus_metric = weighted_cluster_size / (1 + weighted_std_sentiment)`.
   - Summarizes the first 1,000 characters of the cluster's five highest-weighted articles with
     `facebook/bart-large-cnn`.

## Repo layout

```
Datasets/
  articles.csv                  1,493 collected articles with outlet ratings (raw collector output)
  text_processed_results.csv    1,612 cleaned articles with tokens, entities and sentiment
  consensus_summary.csv         151 story clusters with scores and summaries
Scripts/
  Data Collection.py            writes Datasets/articles.csv
  Text Processing.py            Datasets/articles.csv -> Datasets/text_processed_results.csv
  Topic Modeling.py             -> Datasets/topic_modeling_results.csv (not committed)
  Consensus Algorithm.py        Datasets/text_processed_results.csv -> Datasets/consensus_summary.csv
```

The committed `articles.csv` and `text_processed_results.csv` come from different collection
runs (1,493 vs. 1,612 rows), so re-running text processing on the committed raw file will not
reproduce the processed file exactly.

## Running it

Python 3.10 or newer. Run every command from the repo root, since paths are relative to it.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env               # then add your NewsAPI key (optional)

python "Scripts/Data Collection.py"      # appends new articles to Datasets/articles.csv
python "Scripts/Text Processing.py"
python "Scripts/Topic Modeling.py"       # optional
python "Scripts/Consensus Algorithm.py"
```

To reproduce only the consensus step from the committed processed data, run the last command
alone. It downloads `all-MiniLM-L6-v2` and `facebook/bart-large-cnn` from Hugging Face on first
use. Text processing and topic modeling download the NLTK data they need.

## Known issues

- `common_entities` is empty for every cluster in the committed output. Entities are saved as
  Python tuple lists, and the consensus step tries to parse them as JSON, which fails silently.
- `extract_base_claim` resets the cluster's index before selecting embeddings, so it indexes the
  first *n* rows of the full embedding matrix instead of the cluster's own articles. The
  `base_claim` column is therefore unreliable; `cluster_summary` is not affected.

## License

[MIT](LICENSE)
