import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from video_intelligence.api import create_app
from video_intelligence.detector import InvalidVideoError


class VideoApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.upload_directory_patch = patch("video_intelligence.api.UPLOAD_DIRECTORY", Path(self.temp_directory.name))
        self.upload_directory_patch.start()
        self.analyze_video = patch("video_intelligence.api.analyze_video", return_value=[]).start()
        self.client = create_app().test_client()

    def tearDown(self):
        patch.stopall()
        self.upload_directory_patch.stop()
        self.temp_directory.cleanup()

    def test_health_endpoint_is_available(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")

    def test_missing_video_is_rejected(self):
        response = self.client.post("/api/analyze", data={})
        self.assertEqual(response.status_code, 400)

    def test_non_video_extension_is_rejected_before_detector(self):
        response = self.client.post(
            "/api/analyze",
            data={"video": (io.BytesIO(b"not a video"), "payload.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 415)
        self.analyze_video.assert_not_called()

    def test_untrusted_browser_origin_is_rejected(self):
        response = self.client.post("/api/analyze", headers={"Origin": "https://untrusted.example"})
        self.assertEqual(response.status_code, 403)

    def test_uploaded_file_is_deleted_after_analysis(self):
        response = self.client.post(
            "/api/analyze",
            data={"video": (io.BytesIO(b"example clip"), "clip.mp4")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"events": []})
        self.assertEqual(list(Path(self.temp_directory.name).iterdir()), [])

    def test_upload_is_deleted_when_detector_rejects_video(self):
        self.analyze_video.stop()
        self.analyze_video = patch(
            "video_intelligence.api.analyze_video", side_effect=InvalidVideoError("bad video")
        ).start()
        response = self.client.post(
            "/api/analyze",
            data={"video": (io.BytesIO(b"example clip"), "clip.mp4")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(list(Path(self.temp_directory.name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
