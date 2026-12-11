# KB Semantic Search

Search 50,000 Indian sports documents by meaning (Word2Vec) or by words (TF-IDF), using FastAPI and a single web page.

## Folder layout

    kb_semantic_search/
    ├── app.py                            back end and search logic
    ├── index.html                        web page
    ├── requirements.txt                  Python packages
    ├── README.md                         this guide
    └── indian_sports_synthetic_50k.csv   your dataset (add it yourself)

## Run in VS Code

1. Install Python 3.12 or 3.13 (on Windows, tick "Add Python to PATH"), VS Code and the VS Code "Python" extension.
2. Unzip the project, then in VS Code choose File > Open Folder > `kb_semantic_search`.
3. Copy `indian_sports_synthetic_50k.csv` into the folder. Optionally add `word2vec_model.bin` from Colab.
4. Open Terminal > New Terminal and create a virtual environment:

   Windows:

       python -m venv venv
       venv\Scripts\python -m pip install -r requirements.txt
       venv\Scripts\python app.py

   Mac or Linux:

       python3 -m venv venv
       venv/bin/python -m pip install -r requirements.txt
       venv/bin/python app.py

5. When the terminal shows `Ready`, open http://127.0.0.1:8000. Press Ctrl+C to stop.

The first start needs internet and takes a few minutes. It creates `sports_preprocessed.csv` and `word2vec_model.bin`. Delete both if you change the dataset.

## Share on your Wi-Fi

In the last line of `app.py`, change `127.0.0.1` to `0.0.0.0`. Others on the same network can open `http://YOUR-IP:8000` (find the IP with `ipconfig` or `ifconfig`). There is no login, so use only a trusted network.

## Deploy online (Render, from VS Code)

1. Create a `.gitignore` file containing `venv/`.
2. Open Source Control in VS Code and choose Publish to GitHub. Include the CSV and `word2vec_model.bin`.
3. On render.com, create a Web Service from that repository.
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`

With 50,000 documents, a small or free instance may run out of memory. Choose a larger one if the service restarts.

## Common problems

| Problem | Fix |
|---|---|
| `Put indian_sports_synthetic_50k.csv in ...` | Copy the CSV next to `app.py`. |
| `ModuleNotFoundError` | Run the install and start commands with the `venv` Python shown above. |
| `gensim` fails to install | Use Python 3.12. |
| Port 8000 in use | Change `port=8000` in `app.py`. |
