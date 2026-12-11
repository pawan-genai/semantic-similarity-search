"""
Indian Sports Semantic Search (FastAPI + Word2Vec + TF-IDF)

Keep index.html and indian_sports_synthetic_50k.csv in this folder, then run:  python app.py
Open http://127.0.0.1:8000
"""
import re
import time
import importlib
from contextlib import asynccontextmanager
from difflib import get_close_matches
from pathlib import Path

np = importlib.import_module("numpy")
pd = importlib.import_module("pandas")
uvicorn = importlib.import_module("uvicorn")
fastapi = importlib.import_module("fastapi")
fastapi_responses = importlib.import_module("fastapi.responses")
sklearn_text = importlib.import_module("sklearn.feature_extraction.text")

FastAPI = fastapi.FastAPI
Query = fastapi.Query
FileResponse = fastapi_responses.FileResponse
TfidfVectorizer = sklearn_text.TfidfVectorizer

try:
    Word2Vec = importlib.import_module("gensim.models").Word2Vec
except ImportError:
    Word2Vec = None

try:
    # Load NLTK dynamically so the app can still start when it is not installed.
    nltk = importlib.import_module("nltk")
    stopwords = importlib.import_module("nltk.corpus").stopwords
    WordNetLemmatizer = importlib.import_module("nltk.stem").WordNetLemmatizer
    word_tokenize = importlib.import_module("nltk.tokenize").word_tokenize
except ImportError:
    nltk = None
    stopwords = None
    WordNetLemmatizer = None
    word_tokenize = None

BASE = Path(__file__).parent
DATA_FILE = BASE / "indian_sports_synthetic_50k.csv"
CACHE_FILE = BASE / "sports_preprocessed.csv"
MODEL_FILE = BASE / "word2vec_model.bin"

state = {}


# ---------- Text processing (same steps as the notebook) ----------
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]|_", " ", text)
    tokens = word_tokenize(text) if word_tokenize else re.findall(r"\w+", text)
    lemmatizer = state.get("lemmatizer")
    return " ".join(
        lemmatizer.lemmatize(w) if lemmatizer is not None else w
        for w in tokens if w not in state["stop_words"]
    )


def unit(matrix):
    """Scale rows to length 1, so a dot product equals cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def load_engine():
    if Word2Vec is None:
        raise RuntimeError("Word2Vec requires gensim. Install it with: python -m pip install gensim")

    if nltk is not None and stopwords is not None and WordNetLemmatizer is not None:
        for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
            nltk.download(pkg, quiet=True)
        try:
            state["stop_words"] = set(stopwords.words("english"))
            state["lemmatizer"] = WordNetLemmatizer()
        except LookupError:
            state["stop_words"] = set()
            state["lemmatizer"] = None
    else:
        state["stop_words"] = set()
        state["lemmatizer"] = None

    if CACHE_FILE.exists():
        print("Loading preprocessed data...")
        df = pd.read_csv(CACHE_FILE).fillna("")
    elif DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE).fillna("")
    else:
        raise FileNotFoundError(f"Put {DATA_FILE.name} in {BASE}")

    if "clean_text" not in df.columns:
        print("Preprocessing documents (first run only)...")
        full = df["title"].astype(str) + " " + df["content"].astype(str) + " " + df["keywords"].astype(str)
        df["clean_text"] = full.apply(preprocess_text)
        df.to_csv(CACHE_FILE, index=False)

    corpus = [str(t).split() for t in df["clean_text"]]
    if MODEL_FILE.exists():
        print("Loading Word2Vec model...")
        model = Word2Vec.load(str(MODEL_FILE))
    else:
        print("Training Word2Vec (first run only, can take a few minutes)...")
        model = Word2Vec(corpus, vector_size=100, window=5, min_count=2,
                         workers=4, sg=1, epochs=20, seed=42)
        model.save(str(MODEL_FILE))

    print("Building document vectors...")
    zero = np.zeros(model.vector_size)
    vectors = np.array([
        np.mean([model.wv[w] for w in words if w in model.wv], axis=0)
        if any(w in model.wv for w in words) else zero
        for words in corpus
    ])

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    state.update(
        df=df, model=model, doc_vectors=unit(vectors), tfidf=tfidf,
        tfidf_matrix=tfidf.fit_transform(df["clean_text"].astype(str)),
    )
    print(f"Ready: {len(df):,} documents. Open http://127.0.0.1:8000")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_engine()
    yield


app = FastAPI(title="Indian Sports Semantic Search", lifespan=lifespan)


# ---------- Search ----------
def correct_spelling(words):
    vocab = state["model"].wv.index_to_key
    fixed = []
    for w in words:
        if w in state["model"].wv:
            fixed.append(w)
        else:
            match = get_close_matches(w, vocab, n=1, cutoff=0.8)
            fixed.append(match[0] if match else w)
    return fixed


@app.get("/api/search")
def search(q: str = Query(..., min_length=1, max_length=200),
           mode: str = Query("semantic", pattern="^(semantic|keyword)$"),
           top_n: int = Query(5, ge=1, le=50)):
    start = time.perf_counter()
    words = preprocess_text(q).split()
    fixed = correct_spelling(words)
    wv = state["model"].wv
    known = [w for w in fixed if w in wv]
    scores = None

    if mode == "semantic" and known:
        query_vec = unit(np.mean([wv[w] for w in known], axis=0).reshape(1, -1))[0]
        scores = state["doc_vectors"] @ query_vec
    elif mode == "keyword":
        query_vec = state["tfidf"].transform([" ".join(fixed)])
        if query_vec.nnz:
            scores = (state["tfidf_matrix"] @ query_vec.T).toarray().ravel()

    results = []
    if scores is not None:
        df = state["df"]
        for i in np.argsort(-scores, kind="stable")[:top_n]:
            if scores[i] <= 0:
                break
            row = df.iloc[i]
            results.append({
                "id": str(row["document_id"]), "title": str(row["title"]),
                "content": str(row["content"]), "keywords": str(row["keywords"]),
                "score": float(scores[i]),
            })

    related = []
    if known:
        related = [w for w, _ in wv.most_similar(positive=known, topn=8)]

    return {
        "results": results,
        "related": related,
        "corrected": " ".join(fixed) if fixed != words else None,
        "ms": round((time.perf_counter() - start) * 1000),
    }


@app.get("/api/info")
def info():
    return {"documents": len(state["df"]), "vocabulary": len(state["model"].wv)}


# ---------- Front end ----------
@app.get("/")
def home():
    return FileResponse(BASE / "index.html")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
