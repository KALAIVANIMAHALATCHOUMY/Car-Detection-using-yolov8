import unittest

from video_intelligence.events import format_timestamp, retrieve_relevant_events


class EventHelperTests(unittest.TestCase):
    def test_timestamp_uses_total_minutes(self):
        self.assertEqual(format_timestamp(3661), "61:01")

    def test_negative_timestamp_clamps_to_zero(self):
        self.assertEqual(format_timestamp(-3), "00:00")

    def test_retrieval_ranks_matching_detection_and_keeps_evidence(self):
        car = {"at": "00:12", "label": "car", "description": "Tracked car through frame."}
        person = {"at": "00:03", "label": "person", "description": "Detected person."}
        self.assertEqual(retrieve_relevant_events("When is the car?", [person, car]), [car])

    def test_retrieval_returns_no_unmatched_evidence(self):
        events = [{"at": "00:03", "label": "person", "description": "Detected person."}]
        self.assertEqual(retrieve_relevant_events("airplane", events), [])


if __name__ == "__main__":
    unittest.main()
