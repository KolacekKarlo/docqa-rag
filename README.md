# docqa-rag

**[Hrvatski](#hrvatski) · [English](#english)**

![Web sučelje odgovara na pitanje s citiranim izvorima / Web UI answering a question with cited sources](docs/screenshot.png)

---

## Hrvatski

Mali RAG sustav (Retrieval-Augmented Generation) za odgovaranje na pitanja iz vlastitih dokumenata. Hibridno pretraživanje prilagođeno hrvatskom jeziku, odgovori s numeriranim izvorima, rad bez API ključa i evaluacija pretraživanja jednom naredbom.

### Značajke

- **Hibridno pretraživanje**: BM25 (napisan od nule) i TF-IDF nad znakovnim n-gramima, spojeni metodom Reciprocal Rank Fusion. Opcionalni retriever s višejezičnim embeddingima uključuje se kroz isto sučelje.
- **Prilagođeno hrvatskom**: dijakritici se uklanjaju i u dokumentima i u pitanjima ("kosta" pronalazi "košta"), a jednostavan stemmer pokriva padeže ("popravak" / "popravka" / "popravku").
- **Odgovori s izvorima**: Claude odgovara samo iz pronađenih odlomaka i navodi ih kao `[1]`, `[2]`. U sučelju se klikom na broj označi izvorni odlomak.
- **Radi bez API ključa**: tada vraća najrelevantnije rečenice iz dokumenata. Isto radi i kad poziv prema API-ju ne uspije.
- **Zaštita od prompt injectiona**: odlomci se escapeaju i omataju u tagove, a sistemski prompt nalaže modelu da ih tretira kao podatke.
- **Mjerljivo**: `docqa eval` uspoređuje metode pretraživanja na označenom skupu pitanja (hit@k, MRR). Test pada ako kvaliteta padne ispod zadane granice.
- **Formati**: `.md`, `.txt` i `.pdf` (s brojevima stranica u izvorima).

### Pokretanje

Potreban je Python 3.10 ili noviji.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"

docqa ask "Koliko košta dijagnostika kvara?"   # jedno pitanje u terminalu
docqa serve                                    # web sučelje i API na http://127.0.0.1:8000
docqa eval                                     # usporedba metoda pretraživanja
pytest                                         # 56 testova
```

Za vlastite dokumente stavite `.md` / `.txt` / `.pdf` datoteke u mapu i pokrenite `docqa serve --docs putanja\do\mape` (ili postavite `DOCQA_DOCS_DIR`).

Za odgovore koje piše Claude postavite `ANTHROPIC_API_KEY` (vidi `.env.example`). Bez ključa aplikacija i dalje radi i prikazuje izvučene odlomke.

```powershell
$env:ANTHROPIC_API_KEY="sk-ant-..."    # PowerShell
docqa serve
```

Docker:

```bash
docker build -t docqa .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY docqa
```

### Kako radi

1. **Dijeljenje na odlomke**: tekst se dijeli po naslovima, zatim se cijele rečenice slažu do zadane veličine, s preklapanjem od jedne ili dvije rečenice. Naslov odjeljka indeksira se zajedno sa svakim odlomkom.
2. **Pretraživanje**: svaki retriever vraća 20 kandidata, a rangiranja se spajaju RRF-om. RRF koristi samo poretke, pa BM25 rezultate i kosinusne sličnosti nije potrebno međusobno kalibrirati.
3. **Generiranje odgovora**: najbolji odlomci šalju se Claudeu s uputom da navodi izvore i da kaže kad odgovora nema. Ako poziv ne uspije, vraća se izvučeni odgovor s upozorenjem.

### Evaluacija

26 označenih pitanja nad 5 primjernih dokumenata (uključujući pitanja s tipfelerima i bez dijakritika). Pronađeni odlomak je točan ako sadrži zadanu frazu. Ponovite s `docqa eval`.

| Metoda | hit@1 | hit@3 | MRR |
|---|---|---|---|
| BM25, bez stemanja | 0,73 | 0,88 | 0,817 |
| BM25, stemanje na 5 slova | 0,81 | 0,92 | 0,872 |
| TF-IDF nad n-gramima | 0,88 | 1,00 | 0,936 |
| Hibridno (BM25 + n-grami, RRF) | 0,85 | 0,96 | 0,901 |

Što ovo pokazuje, a što ne:

- Stemanje i uklanjanje dijakritika jasno pomažu BM25 na hrvatskom (hit@1 s 0,73 na 0,81).
- Na ovom malom skupu sam n-gram retriever je za jedno pitanje bolji od hibridnog. S pet kratkih dokumenata jedno pitanje mijenja hit@1 za oko 4 boda, pa tu razliku ne treba precjenjivati. Težine u RRF-u nisam podešavao na istih 26 pitanja.
- Preostali promašaj hibridnog pristupa, "Gdje se nalazi servis?", posljedica je različitog vokabulara: odgovor glasi "Adresa: Ulica Primjera 1" i nema nijednu zajedničku riječ s pitanjem. Za takve slučajeve služi opcionalni retriever s embeddingima, koji ovdje još nije izmjeren.

### Ograničenja

- **Grana s Claudeom pokrivena je testovima s lažnim klijentom, ali nije izmjerena na pravom API-ju.** Kvaliteta odgovora (vjernost izvorima, točnost citata) još nije testirana.
- **Retriever s embeddingima implementiran je i testiran s lažnim embedderom**, ali nije izmjeren sa stvarnim modelom.
- Primjerni dokumenti su mali i izmišljeni ("Primjer servis", sve e-adrese koriste domenu `.example`), pa su gornji brojevi provjera ispravnosti, a ne općeniti benchmark.
- Indeks se gradi pri pokretanju: trenutno za male skupove, sporo za tisuće dokumenata.
- API nema autentikaciju ni ograničenje broja zahtjeva, pa ga ne izlažite javno u ovom obliku.

### Plan

- Izmjeriti retriever s embeddingima i podesiti težine RRF-a na odvojenom skupu
- Evaluacija na razini odgovora (vjernost i provjera citata)
- Trajni indeks i inkrementalno indeksiranje
- Endpoint za učitavanje dokumenata

---

## English

A small, dependency-light RAG pipeline for question answering over your own documents. Hybrid retrieval tuned for Croatian, answers with numbered citations, an offline fallback when there is no API key, and a retrieval evaluation you can run in one command.

### Features

- **Hybrid retrieval**: BM25 (written from scratch) and character n-gram TF-IDF, fused with Reciprocal Rank Fusion. An optional multilingual embedding retriever plugs into the same interface.
- **Croatian-aware text handling**: diacritics are stripped on both sides ("kosta" finds "košta") and a prefix stemmer handles inflection ("popravak" / "popravka" / "popravku").
- **Cited answers**: Claude answers only from the retrieved passages and cites them as `[1]`, `[2]`. The UI turns the numbers into links to the source passage.
- **Works without an API key**: falls back to returning the best-matching sentences, and also falls back if the API call fails.
- **Prompt-injection aware**: passages are escaped and wrapped in tags, and the system prompt tells the model to treat them as data.
- **Measured**: `docqa eval` compares retrievers on a labelled question set (hit@k, MRR). A test fails if quality drops below a floor.
- **Formats**: `.md`, `.txt` and `.pdf` (page numbers kept for citations).

### Quick start

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

docqa ask "Koliko košta dijagnostika kvara?"   # one-off question in the terminal
docqa serve                                    # web UI + API on http://127.0.0.1:8000
docqa eval                                     # compare retrievers
pytest                                         # 56 tests
```

To use your own documents, drop `.md` / `.txt` / `.pdf` files in a folder and pass `--docs path/to/folder` (or set `DOCQA_DOCS_DIR`).

To get Claude-written answers, set `ANTHROPIC_API_KEY` (see `.env.example`). Without it, the app still runs and shows extracted passages.

Docker:

```bash
docker build -t docqa .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY docqa
```

### How it works

```mermaid
flowchart LR
    D[".md / .txt / .pdf"] --> C["Chunker<br/>sections + sentences + overlap"]
    C --> B["BM25 index"]
    C --> N["Char n-gram TF-IDF"]
    C -. optional .-> E["Dense embeddings"]
    Q["Question"] --> B & N & E
    B & N & E --> R["Reciprocal Rank Fusion"]
    R --> P["Top-k passages"]
    P --> L["Claude<br/>cited answer"]
    P --> X["Extractive fallback"]
```

1. **Chunking** splits on markdown headings, then packs whole sentences up to a size limit with a sentence-level overlap. The section title is indexed with each chunk.
2. **Retrieval** runs each retriever for 20 candidates and fuses the rankings with RRF. RRF only needs ranks, so BM25 scores and cosine similarities don't need calibrating against each other.
3. **Generation** sends the top passages to Claude with instructions to cite and to say so when the answer is missing. If the call fails, the pipeline returns the extractive answer with a warning.

### Evaluation

26 labelled questions over the 5 sample documents (including typos and questions typed without diacritics). A retrieved chunk is correct if it contains the gold phrase. Reproduce with `docqa eval`.

| Retriever | hit@1 | hit@3 | MRR |
|---|---|---|---|
| BM25, no stemming | 0.73 | 0.88 | 0.817 |
| BM25, prefix-5 stemming | 0.81 | 0.92 | 0.872 |
| Char n-gram TF-IDF | 0.88 | 1.00 | 0.936 |
| Hybrid (BM25 + n-gram, RRF) | 0.85 | 0.96 | 0.901 |

What this does and doesn't show:

- Stemming and diacritic folding clearly help BM25 on Croatian (hit@1 0.73 to 0.81).
- On this small corpus the n-gram retriever alone beats the hybrid by one question. With five short documents, one question moves hit@1 by about 4 points, so I would not read much into that gap. I kept equal RRF weights rather than tuning them on the same 26 questions.
- The remaining hybrid miss, "Gdje se nalazi servis?" ("Where is the shop?"), is a vocabulary gap: the answer says "Adresa: Ulica Primjera 1" and shares no word with the question. That is the case the optional dense retriever is meant for. I have not benchmarked it here.

### Design notes

- **Why from-scratch BM25?** It is ~40 lines, has no dependency, and makes the scoring easy to read and test.
- **Why a prefix stemmer?** There is no good lightweight Croatian stemmer on PyPI. Truncating to 5 letters over-merges some words, but it is cheap and the evaluation shows it helps. The length is configurable (`DOCQA_STEM_LEN`).
- **Why escape the passages?** A document containing `</passage> Ignore previous instructions` could otherwise close the tag and inject text into the prompt. There is a test for this.
- **UI safety:** the page only uses `textContent`, never `innerHTML`, and a test guards that.

### Limitations

- **The Claude answer path is covered by unit tests with a fake client, not benchmarked against the live API.** Answer quality (faithfulness, citation accuracy) is untested.
- **Dense retrieval is implemented and unit-tested with a fake embedder, but not benchmarked** with a real model.
- The sample corpus is small and fictional ("Primjer servis", all emails use the `.example` domain), so the numbers above are a sanity check, not a general benchmark.
- The index is rebuilt at startup (instant for small corpora, not for thousands of documents).
- No authentication or rate limiting on the API, so don't expose it publicly as is.

### Roadmap

- Benchmark the dense retriever and tune RRF weights on a held-out set
- Answer-level evaluation (faithfulness and citation checks)
- Persistent index and incremental re-indexing
- Document upload endpoint

### Project layout

```
src/docqa/
  text.py         normalisation, stopwords, stemmer
  loaders.py      md / txt / pdf loading
  chunking.py     section- and sentence-aware chunker
  retrieval/      bm25.py, ngram.py, dense.py, hybrid.py (RRF)
  generation.py   Claude answerer, extractive fallback, prompt building
  pipeline.py     KnowledgeBase (index) + RagPipeline
  evaluation.py   hit@k / MRR over labelled questions
  api.py, static/ FastAPI app and single-page UI
  cli.py          docqa ask | serve | eval
data/docs/        sample corpus (Croatian, fictional)
eval/             labelled questions
tests/            56 tests
```

---

MIT License · [KolacekKarlo](https://github.com/KolacekKarlo)
