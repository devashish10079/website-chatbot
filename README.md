# Website Chatbot

Search saved website pages and see which page sections support each answer. The bundled HTML pages describe a fictional online shop called Cedar Desk.

## Web interface

![Website Chatbot answering a return-window question with its HTML source expanded](docs/chat-preview.png)

## Run locally

Requires Python 3.10 or newer. The default mode runs offline with Python's standard library.

```sh
python3 app.py
```

Open <http://127.0.0.1:8000> and try **How long is the return window?**. You can also ask from the terminal.

```sh
python3 app.py --ask "How long is the return window?"
```

Use `--port 8001` if port 8000 is occupied. The browser keeps the visible conversation for the current page. Each question is retrieved independently.

## Generate answers with Ollama

Install and start [Ollama](https://ollama.com/download), then pull a model and pass its name to the app.

```sh
ollama pull llama3.2:1b
python3 app.py --model llama3.2:1b
```

The app sends the question and up to three passages to Ollama on `127.0.0.1:11434`. It asks the model to ground answers in the passages and use numbered citations. The UI shows the original passages for checking. The default mode and the model-error fallback quote the top passage directly.

## Use your own sources

Save UTF-8 HTML pages in `sources/` and restart the app. To save a page you have permission to use, try `curl -L --fail 'https://your-site.example/help' -o sources/help.html` or save it from your browser. The parser indexes static HTML text and skips scripts, navigation, and footers. For JavaScript-rendered pages, save the visible text as a UTF-8 `.txt` file.

To use a different folder, run `python3 app.py --docs path/to/your/sources`.

## How retrieval works

`rag.py` splits sources by heading into overlapping chunks and ranks them by TF-IDF keyword similarity. Each citation shows the file and section. A question with no matching keywords gets a no-match response. Rephrase with terms from the source if keyword retrieval misses a synonym.
