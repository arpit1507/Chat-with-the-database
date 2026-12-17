# Chat with your database

Ask an aggregate question, inspect the retrieved tables and proposed SQL, then approve or reject it. Try **Average cholesterol by sex** or **Total stock by category**.

## Run locally

Use Python 3.11+ and an [OpenRouter API key](https://openrouter.ai/keys).

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp -n .env.example .env
# Edit .env locally to set OPENROUTER_API_KEY before starting
streamlit run app.py
```

Demo mode generates 250 synthetic rows per table in memory with seed 1507. Heart and diabetes screening, hospital visits and pharmacy inventory are independent examples. Values are random and have no clinical meaning. No database credentials or data downloads required. BM25 mode skips the embedding model. All interactive modes use OPENROUTER_MODEL (default openai/gpt-4.1-mini). Choose a model supporting JSON output. Dense and hybrid modes use OPENROUTER_EMBED_MODEL (default openai/text-embedding-3-small). Restart after configuration changes.

## Retrieval and approval

Each JSON file in document/ describes one table including its columns. Before approval, OpenRouter and its downstream providers receive schema metadata and screened questions. Results and database credentials stay local. API calls including evaluation can incur charges. The retriever combines cosine similarity from the embedding model with Okapi BM25 using weighted reciprocal rank fusion (60% dense, 40% lexical, c=60). A missing lexical match contributes zero. The top two tables go to the chat model. Scores are ranks converted to weights, not confidence estimates.

The chat model returns a JSON plan. Python validates the table, fields and operation and constructs a bounded SELECT. This version deliberately limits the old free-form SQL workflow to one aggregate and an optional group. No joins, arbitrary SQL, filters or writes. Check the preview for misunderstood questions, especially dropped filters. Reject and rephrase if necessary. Approval is single use and changing the mode or source clears pending work.

## Privacy and MySQL

The pattern-based middleware blocks likely email addresses, long phone or ID numbers, IBAN-like strings and selected identifier labels before retrieval and chat history. Matching result strings are masked. Names, short identifiers, numeric fields and small groups can still disclose information. Use synthetic or de-identified data only. Review is by the current user, not an independent authorization service.

For MySQL set DB_HOST, DB_NAME, DB_USER and DB_PASSWORD in the environment or an untracked .env file. Use a SELECT-only account restricted to reviewed views matching the catalog. Only expose safe grouping columns. The app starts a read-only transaction on approval. Switching to MySQL does not seed or alter the database. Review catalog identifiers as trusted source code. Update the demo generators and TEXT type list when changing schemas.

## Evaluation

```sh
python -m unittest -v
python evaluate.py
python evaluate.py --mode all --live
```

The first command includes a Streamlit test with a simulated model. The second runs offline BM25. The third compares BM25, dense and hybrid search with live OpenRouter calls. Evaluation bypasses interactive review only on a disposable, query-only SQLite fixture. It never uses MySQL.

Eight hand-written questions each have a relevant table and reference SQL. Recall@2 measures the fraction retrieving the table in the first two positions. MRR averages reciprocal rank with misses scored zero. Executable rate counts validated plans that run. Execution accuracy requires the expected table and matching sorted result rows, including duplicates. A refusal scores zero. Elapsed time includes repeated retrieval in live mode and excludes indexing. These are smoke tests. Use a separate held-out set and multiple data seeds before making performance claims.
