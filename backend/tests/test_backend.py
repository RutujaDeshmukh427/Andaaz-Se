"""Unit and integration tests for the Andaaz Se backend pipeline."""

import json
from pathlib import Path
from unittest.mock import patch
from botocore.exceptions import ClientError

from fastapi.testclient import TestClient

from backend import frames, main as backend_main, tools, transcribe_job, vision
from backend.jobs import JobStore, job_store
from eval import evaluate as eval_mod

SAMPLE_VIDEO = Path(__file__).resolve().parents[2] / "benchmark_data" / "val" / "ep_val_00.mp4"


def test_transcribe_denial_uses_local_segments():
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
                         "StartTranscriptionJob")
    segments = [{"id": 1, "start": 1.0, "end": 2.0, "text": "thoda sa ghee", "words": []}]
    with (
        patch("backend.transcribe_job.s3_io.get_json", return_value=None),
        patch("backend.transcribe_job.get_transcribe_client"),
        patch("backend.transcribe_job._start_and_wait_impl", side_effect=denied) as cloud,
        patch("backend.transcribe_job.frames.ensure_local_video", return_value=(SAMPLE_VIDEO, 30.0)),
        patch("backend.transcribe_job.transcribe_local", return_value=segments) as local,
        patch("backend.transcribe_job.s3_io.put_json") as save,
    ):
        assert transcribe_job.transcribe_session("demo") == segments
    cloud.assert_called_once()
    local.assert_called_once()
    save.assert_called_once_with("transcripts/demo/segments.json", segments, cfg=transcribe_job.settings)


def test_to_segments_groups_by_gap_and_keeps_devanagari():
    raw = {
        "results": {
            "items": [
                {
                    "type": "pronunciation",
                    "start_time": "1.00",
                    "end_time": "1.30",
                    "alternatives": [{"content": "थोड़ा"}],
                },
                {
                    "type": "pronunciation",
                    "start_time": "1.35",
                    "end_time": "1.60",
                    "alternatives": [{"content": "सा"}],
                },
                {"type": "punctuation", "alternatives": [{"content": ","}]},
                {
                    "type": "pronunciation",
                    "start_time": "1.70",
                    "end_time": "2.00",
                    "alternatives": [{"content": "घी"}],
                },
                {
                    "type": "pronunciation",
                    "start_time": "3.10",
                    "end_time": "3.45",
                    "alternatives": [{"content": "ab"}],
                },
                {
                    "type": "pronunciation",
                    "start_time": "3.55",
                    "end_time": "3.90",
                    "alternatives": [{"content": "doodh"}],
                },
            ]
        }
    }
    segs = transcribe_job.to_segments(raw, max_gap=0.8)
    assert len(segs) == 2
    assert segs[0]["id"] == 1
    assert segs[0]["text"] == "थोड़ा सा घी"
    assert segs[0]["start"] == 1.0
    assert segs[0]["end"] == 2.0
    assert len(segs[0]["words"]) == 3
    assert segs[1]["id"] == 2
    assert segs[1]["text"] == "ab doodh"


def test_compute_window_cue_types_and_clamping():
    seg1 = {"id": 1, "start": 0.4, "end": 2.0, "text": "thoda sa ghee"}
    seg2 = {"id": 2, "start": 12.0, "end": 14.0, "text": "ab doodh daal do"}
    seg3 = {"id": 3, "start": 29.0, "end": 31.0, "text": "jab rang badal jaye"}

    w_qty = tools.compute_window(seg1, seg2, "quantity", duration_s=32.0)
    assert w_qty == (0.0, 5.0)

    w_before = tools.compute_window(seg2, seg3, "state_before_action", duration_s=32.0)
    assert w_before == (4.0, 13.0)

    w_reach = tools.compute_window(seg2, seg3, "state_to_reach", duration_s=32.0)
    assert w_reach == (23.0, 30.0)

    w_last = tools.compute_window(seg3, None, "state_to_reach", duration_s=32.0)
    assert w_last == (31.0, 32.0)


def test_parse_vision_json_tolerant():
    fenced = 'Sure!\n```json\n{"observation": "ghee melted", "confidence": "high", "best_frame_ts": 2.5}\n```'
    parsed = vision.parse_vision_json(fenced)
    assert parsed["confidence"] == "high"
    assert parsed["best_frame_ts"] == 2.5

    noisy = 'Here is the analysis: {"observation": "glossy", "quantity_estimate": {"low": "1", "high": "2", "unit": "tbsp"}, "confidence": "medium"} hope that helps.'
    parsed_noisy = vision.parse_vision_json(noisy)
    assert parsed_noisy["quantity_estimate"]["unit"] == "tbsp"

    invalid = vision.parse_vision_json("not valid json at all")
    assert invalid == {"confidence": "low", "why_uncertain": "parse error"}


def test_frames_extract_and_pick_best(tmp_path):
    assert SAMPLE_VIDEO.exists(), f"Missing sample video: {SAMPLE_VIDEO}"
    dur = frames.video_duration(SAMPLE_VIDEO)
    assert dur > 20.0

    extracted = frames.extract_window(SAMPLE_VIDEO, 1.0, 6.0, fps=2, out_dir=tmp_path)
    assert len(extracted) >= 8
    best = frames.pick_best(extracted, k=4)
    assert len(best) == 4
    timestamps = [ts for ts, _ in best]
    assert timestamps == sorted(timestamps)
    assert all(Path(p).exists() and frames.sharpness(p) >= 0.0 for _, p in best)


def test_tools_inspect_moments_and_save_recipe(tmp_path):
    uploaded = {}

    def fake_upload(local_path, key, content_type=None, cfg=None):
        uploaded[key] = (str(local_path), content_type)

    saved_json = {}

    def fake_put_json(key, data, cfg=None):
        saved_json[key] = data

    fake_vision_resp = {
        "observation": "Dadi scoops ghee with a medium spoon",
        "gesture_or_tool": "medium serving spoon",
        "quantity_estimate": {"low": "1.5", "high": "2", "unit": "tbsp"},
        "visual_state": "pale yellow ghee melting in warm kadhai",
        "best_frame_ts": 2.5,
        "confidence": "medium",
        "why_uncertain": "spoon partially tilted",
    }

    segments = [
        {"id": 1, "start": 1.5, "end": 3.5, "text": "Zara sa ghee daal do", "words": []},
        {"id": 2, "start": 12.0, "end": 14.0, "text": "Ab doodh daalenge", "words": []},
    ]
    tools.set_session_context("test-sid", SAMPLE_VIDEO, 32.0, segments)
    job_store.init_job("test-sid", stage="analyzing")

    try:
        tx_text = tools.get_transcript()
        assert "[1] 1.50-3.50 Zara sa ghee daal do" in tx_text

        with (
            patch("backend.vision.ask", return_value=fake_vision_resp),
            patch("backend.s3_io.upload_file", side_effect=fake_upload),
            patch("backend.s3_io.put_json", side_effect=fake_put_json),
        ):
            req_payload = json.dumps(
                [
                    {
                        "segment_id": 1,
                        "cue_type": "quantity",
                        "question": "How much ghee does she add?",
                    }
                ]
            )
            inspected = json.loads(tools.inspect_moments(req_payload))
            assert len(inspected) == 1
            ref_frame = inspected[0]["reference_frame"]
            assert ref_frame.startswith("frames/test-sid/")
            assert ref_frame in uploaded

            invalid_res = tools.save_recipe(json.dumps({"dish": "Gajar Halwa"}))
            assert invalid_res.startswith("validation error:")

            valid_recipe = {
                "dish": "Gajar ka Halwa",
                "prep_equipment": ["Heavy kadhai", "Box grater"],
                "total_active_time": "35 mins",
                "steps": [
                    {
                        "n": 1,
                        "action": "Melt ghee in the kadhai",
                        "dadi_quote": "Zara sa ghee daal do",
                        "timestamp": 2.5,
                        "quantity": {
                            "low": "1.5",
                            "high": "2",
                            "unit": "tbsp",
                            "confidence": "medium",
                            "basis": "medium serving spoon",
                        },
                        "dont_move_on_until": "Ghee melts and shimmers lightly",
                        "reference_frame": ref_frame,
                        "what_can_go_wrong": "Smoking ghee turns bitter; lower heat.",
                    }
                ],
            }
            save_res = tools.save_recipe(json.dumps(valid_recipe))
            assert save_res == "saved"
            assert "recipes/test-sid/recipe.json" in saved_json
    finally:
        tools.clear_session_context()


def test_fastapi_endpoints_and_caching():
    client = TestClient(backend_main.app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["ok"] is True

    bad_resp = client.post("/process/bad$id")
    assert bad_resp.status_code == 400

    cached_recipe = {
        "dish": "Gajar ka Halwa",
        "prep_equipment": ["Kadhai"],
        "steps": [
            {
                "n": 1,
                "action": "Warm ghee",
                "dadi_quote": "Thoda sa ghee",
                "timestamp": 2.0,
                "dont_move_on_until": "Ghee melts",
                "reference_frame": "frames/demo1/00_02.jpg",
                "what_can_go_wrong": "Pan too hot",
            }
        ],
    }

    with patch("backend.s3_io.get_json", return_value=cached_recipe):
        resp = client.post("/process/demo1")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "done"
        assert body["cached"] is True

        status_resp = client.get("/status/demo1")
        assert status_resp.status_code == 200
        assert status_resp.json()["stage"] == "done"

        recipe_resp = client.get("/recipe/demo1")
        assert recipe_resp.status_code == 200
        assert recipe_resp.json()["dish"] == "Gajar ka Halwa"


def test_eval_unit_conversion_and_midpoint_error():
    recipe = {
        "dish": "Gajar ka Halwa",
        "prep_equipment": ["Kadhai"],
        "steps": [
            {
                "n": 1,
                "action": "Melt ghee",
                "dadi_quote": "thoda sa ghee",
                "timestamp": 2.0,
                "quantity": {
                    "low": "1.5",
                    "high": "2.5",
                    "unit": "tbsp",
                    "confidence": "medium",
                    "basis": "serving spoon",
                },
                "dont_move_on_until": "melted",
                "reference_frame": "frames/x/00_02.jpg",
                "what_can_go_wrong": "burns",
            }
        ],
    }
    gt = {
        "_meta": {"notes": "test"},
        "step_1": {"ingredient": "ghee", "actual_g": 27.3},
    }
    report = eval_mod.evaluate(recipe, gt)
    assert report["matched_count"] == 1
    assert report["inside_range_count"] == 1
    assert report["mean_midpoint_error_g"] == 0.0


def test_frame_keys_preserve_milliseconds():
    assert tools._format_mm_ss(2.1) == "00_02_100"
    assert tools._format_mm_ss(2.4) == "00_02_400"
    assert tools._format_mm_ss(2.1) != tools._format_mm_ss(2.4)


def test_job_store_persists_across_instances_and_guards_active(tmp_path):
    store_a = JobStore(state_dir=tmp_path)
    store_b = JobStore(state_dir=tmp_path)

    assert store_a.try_start_job("sess-1", stage="uploaded") is True
    store_a.set_stage("sess-1", "analyzing")
    store_a.add_trace("sess-1", "inspect_moments", "Checked 2 windows")

    # Separate instance (simulating another worker or restart) sees the state
    status = store_b.get_status("sess-1")
    assert status is not None
    assert status["stage"] == "analyzing"
    assert len(status["trace"]) == 1

    # Guard prevents duplicate active runs
    assert store_b.try_start_job("sess-1", stage="uploaded") is False

    # Once failed/done, a new run is allowed
    store_b.fail_job("sess-1", "transient error")
    assert store_a.try_start_job("sess-1", stage="uploaded") is True


def test_forced_rerun_respects_active_job_guard(tmp_path):
    client = TestClient(backend_main.app)
    sid = "guard-force-test"
    job_store.init_job(sid, stage="analyzing")

    with (
        patch("backend.s3_io.exists", return_value=True),
        patch("backend.main._run_pipeline_bg") as mock_bg,
    ):
        resp = client.post(f"/process/{sid}?force=1")
        assert resp.status_code == 200
        assert resp.json() == {"status": "started"}
        mock_bg.assert_not_called()

    job_store.fail_job(sid, "cleanup")


def test_eval_strict_number_and_range_validation():
    assert eval_mod.parse_number("1.5") == 1.5
    assert eval_mod.parse_number("3/4") == 0.75
    assert eval_mod.parse_number("1 1/2") == 1.5
    assert eval_mod.parse_number("1-2") is None
    assert eval_mod.parse_number("-5") is None
    assert eval_mod.parse_number("1.2.3") is None
    assert eval_mod.parse_number("a/b") is None
    assert eval_mod.parse_number("1/0") is None
    assert eval_mod.parse_number("about 2") is None

    # Reversed or negative ranges rejected
    assert eval_mod.to_grams_range("3", "1", "tbsp", "ghee") is None
    assert eval_mod.to_grams_range("-1", "2", "tbsp", "ghee") is None
    assert eval_mod.to_grams_range("1-2", "3", "tbsp", "ghee") is None
    assert eval_mod.to_grams_range("1", "2", "tbsp", "ghee") is not None

