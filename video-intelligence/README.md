# Local video analysis

This Python app provides a Flask API for YOLOv8 detection/tracking and a Streamlit interface for reviewing timestamped results and asking questions using a local Gemma model through Ollama. It is self-hosted and separate from the online Lovable preview.

## Requirements

- Python 3.10 or newer
- FFmpeg (recommended for broad video-format support)
- Ollama installed locally, with a Gemma model pulled for local Q&A
- A machine capable of running Ultralytics YOLOv8; CPU works but is slower

## Install

From the project root:

```sh
cd video-intelligence
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cp .env.example .env             # Windows: Copy-Item .env.example .env
ollama pull gemma3:4b
```

The default detector weights (`yolov8n.pt`) download on first run. Set `YOLO_MODEL` to another YOLOv8 weight file if needed. Set `OLLAMA_MODEL` to a Gemma model already installed in Ollama.

## Run

Open two terminals in `video-intelligence/`, activate the environment in both, then run:

```sh
python app.py
```

```sh
streamlit run streamlit_app.py
```

Open the Streamlit URL printed by the command, normally `http://localhost:8501`. The Flask API listens only on `127.0.0.1:5000`. You can check it at `http://127.0.0.1:5000/health`.

## Analysis flow

1. Choose a video in Streamlit and press **Analyze this video**.
2. Flask validates the file type and size, decodes sampled frames, and runs YOLOv8 tracking.
3. Timestamped detections are displayed and indexed by label/description.
4. Ask a question. A small lexical retrieval step selects relevant event records and Ollama/Gemma answers only from that evidence, with timestamps.

The Flask endpoint `POST /api/analyze` accepts a multipart field named `video` and returns `{ "events": [{ "at", "label", "description", "confidence" }] }`. The endpoint does not save video after a request finishes.

## Configuration and safety

Copy `.env.example` to `.env` to adjust limits, weights, allowed browser origins, or the Ollama model. Never expose the Flask development server to a public network. The default upload limit is 100 MB and the maximum clip duration is 10 minutes; sampled frames and returned events are capped. Temporary uploads are placed outside the web root under the system temporary directory, receive random names, and are deleted on both success and failure.

The API allows only the local preview and Streamlit origins by default. If you change the app origin, set `FRAME_APP_ORIGINS` to explicit trusted origins; do not use `*`. A published website cannot reach a user's loopback service automatically; use the local Streamlit app for the self-hosted workflow. The Lovable preview's image question feature is separate from this local detector.

## Tests

From this folder:

```sh
python -m unittest discover -s tests -v
```

The helper tests run without downloading YOLO weights. Full detector inference requires the Python dependencies and model weights above.
