"""Run the local YOLOv8 Flask API on loopback only."""

from dotenv import load_dotenv

load_dotenv()

from video_intelligence.api import create_app

app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
