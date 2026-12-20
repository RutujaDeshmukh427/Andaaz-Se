"""Unit and integration tests for the Andaaz Se backend pipeline."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch

from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
import pytest

from backend import agent, frames, main as backend_main, s3_io, tools, transcribe_job, vision
from backend.jobs import JobStore
from eval import evaluate as eval_mod

SAMPLE_VIDEO = Path(__file__).resolve().parents[2] / "benchmark_data" / "val" / "ep_val_00.mp4"


@pytest.fixture(autouse=True)
def isolated_job_store(tmp_path, monkeypatch):
    """Redirect job_store to a per-test temp dir so tests never pollute system state."""
    store = JobStore(state_dir=tmp_path / "jobs")
    monkeypatch.setattr(backend_main, "job_store", store)
    monkeypatch.setattr(agent, "job_store", store)
    monkeypatch.setattr(tools, "job_store", store)
    return store


def test_local_transcribe_is_default_provider(tmp_path):
    cfg = replace(
        transcribe_job.settings,
        s3_bucket="test-bucket",
        video_cache_dir=tmp_path,
        transcribe_provider="local",
    )
    segments = [{"id": 1, "start": 0.5, "end": 2.0, "text": "thoda sa ghee", "words": []}]
    with (
        patch("backend.transcribe_job.s3_io.get_json", return_value=None),
        patch("backend.transcribe_job.get_transcribe_client") as aws_client,
        patch("backend.transcribe_job.frames.ensure_local_video", return_value=(SAMPLE_VIDEO, 30.0)),
        patch("backend.transcribe_job.transcribe_local", return_value=segments) as local,
        patch("backend.transcribe_job.s3_io.put_json") as save,
    ):
        assert transcribe_job.transcribe_session("demo-local", cfg=cfg) == segments

    aws_client.assert_not_called()
    local.assert_called_once()
    save.assert_called_once_with("transcripts/demo-local/segments.json", segments, cfg=cfg)


def test_transcribe_denial_uses_local_segments(tmp_path):
    cfg = replace(
        transcribe_job.settings,
        s3_bucket="test-bucket",
        video_cache_dir=tmp_path,
        transcribe_provider="aws",
    )
    denied = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
        "StartTranscriptionJob",
    )
    segments = [{"id": 1, "start": 1.0, "end": 2.0, "text": "thoda sa ghee", "words": []}]
    with (
        patch("backend.transcribe_job.s3_io.get_json", return_value=None),
        patch("backend.transcribe_job.get_transcribe_client"),
        patch("backend.transcribe_job._start_and_wait_impl", side_effect=denied) as cloud,
        patch("backend.transcribe_job.frames.ensure_local_video", return_value=(SAMPLE_VIDEO, 30.0)),
        patch("backend.transcribe_job.transcribe_local", return_value=segments) as local,
        patch("backend.transcribe_job.s3_io.put_json") as save,
    ):
        assert transcribe_job.transcribe_session("demo", cfg=cfg) == segments
    cloud.assert_called_once()
    local.assert_called_once()
    save.assert_called_once_with("transcripts/demo/segments.json", segments, cfg=cfg)


def test_transcribe_timeout_raises():
    client = MagicMock()
    client.get_transcription_job.return_value = {
        "TranscriptionJob": {"TranscriptionJobStatus": "IN_PROGRESS"}
    }
    with patch("backend.transcribe_job.time.sleep"):
        with pytest.raises(TimeoutError, match="timed out"):
            transcribe_job._start_and_wait_impl(
                client,
                job_name="job-1",
                media_uri="s3://b/v.mp4",
                bucket="b",
                output_key="k",
                multi_language=False,
                poll_interval_s=0.01,
                timeout_s=0.0,
            )


def test_transcribe_module_does_not_import_cv2():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, backend.transcribe_job; assert 'cv2' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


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
    assert segs[0]["text"] == "थोड़ा सा, घी"
    assert segs[0]["start"] == 1.0
    assert segs[0]["end"] == 2.0
    assert len(segs[0]["words"]) == 3
    assert segs[1]["id"] == 2
    assert segs[1]["text"] == "ab doodh"


def test_split_words_handles_fast_speech_sentence_and_duration_caps():
    # Continuous 0.1s gaps with sentence punctuation (like fast cooking reels)
    words = []
    tokens = [
        "पहले", "थोड़ा", "घी", "डालो।",
        "अब", "गाजर", "को", "भूनो।",
    ]
    t = 0.0
    for tok in tokens:
        words.append({"t": tok, "s": round(t, 2), "e": round(t + 0.3, 2)})
        t += 0.4
    segs = transcribe_job._split_words_into_segments(words, max_gap=0.8)
    assert len(segs) == 2
    assert segs[0]["text"].endswith("डालो।")
    assert segs[1]["text"].startswith("अब")

    # Even without punctuation, long continuous speech is capped by duration/word count
    unpunctuated = [
        {"t": f"w{i}", "s": round(i * 0.4, 2), "e": round(i * 0.4 + 0.3, 2)}
        for i in range(60)
    ]
    capped = transcribe_job._split_words_into_segments(
        unpunctuated, max_gap=0.8, max_duration_s=10.0, max_words=24
    )
    assert len(capped) >= 3
    assert all(len(s["words"]) <= 24 for s in capped)


def test_compute_window_cue_types_and_clamping():
    seg1 = {"id": 1, "start": 0.4, "end": 2.0, "text": "thoda sa ghee"}
    seg2 = {"id": 2, "start": 12.0, "end": 14.0, "text": "ab doodh daal do"}
    seg3 = {"id": 3, "start": 29.0, "end": 31.0, "text": "jab rang badal jaye"}

    assert tools.compute_window(seg1, seg2, "quantity", duration_s=32.0) == (0.0, 5.0)
    assert tools.compute_window(seg2, seg3, "state_before_action", duration_s=32.0) == (4.0, 13.0)
    assert tools.compute_window(seg2, seg3, "state_to_reach", duration_s=32.0) == (23.0, 30.0)
    assert tools.compute_window(seg3, None, "state_to_reach", duration_s=32.0) == (31.0, 32.0)


def test_parse_vision_json_tolerant():
    fenced = 'Sure!\n```json\n{"observation": "ghee melted", "confidence": "high", "best_frame_ts": 2.5}\n```'
    parsed = vision.parse_vision_json(fenced)
    assert parsed["confidence"] == "high"
    assert parsed["best_frame_ts"] == 2.5

    noisy = (
        'Here is the analysis: {"observation": "glossy", '
        '"quantity_estimate": {"low": "1", "high": "2", "unit": "tbsp"}, '
        '"confidence": "medium"} hope that helps.'
    )
    assert vision.parse_vision_json(noisy)["quantity_estimate"]["unit"] == "tbsp"
    assert vision.parse_vision_json("not valid json at all") == {
        "confidence": "low",
        "why_uncertain": "parse error",
    }


def test_frames_extract_and_pick_best(tmp_path):
    assert SAMPLE_VIDEO.exists(), f"Missing sample video: {SAMPLE_VIDEO}"
    assert frames.video_duration(SAMPLE_VIDEO) > 20.0

    extracted = frames.extract_window(SAMPLE_VIDEO, 1.0, 6.0, fps=2, out_dir=tmp_path)
    assert len(extracted) >= 8
    best = frames.pick_best(extracted, k=4)
    assert len(best) == 4
    timestamps = [ts for ts, _ in best]
    assert timestamps == sorted(timestamps)
    assert all(Path(p).exists() and frames.sharpness(p) >= 0.0 for _, p in best)


def test_tools_inspect_moments_cleanup_cfg_and_frame_validation(tmp_path, isolated_job_store):
    uploaded = {}
    saved_json = {}
    seen_cfgs = []

    def fake_upload(local_path, key, content_type=None, cfg=None):
        uploaded[key] = (str(local_path), content_type)
        seen_cfgs.append(cfg)

    def fake_put_json(key, data, cfg=None):
        saved_json[key] = data
        seen_cfgs.append(cfg)

    fake_vision_resp = {
        "observation": "Dadi scoops ghee with a medium spoon",
        "gesture_or_tool": "medium serving spoon",
        "quantity_estimate": {"low": "1.5", "high": "2", "unit": "tbsp"},
        "visual_state": "pale yellow ghee melting in warm kadhai",
        "best_frame_ts": 2.5,
        "confidence": "medium",
        "why_uncertain": "spoon partially tilted",
    }

    custom_cfg = replace(tools.settings, video_cache_dir=tmp_path / "cache", s3_bucket="custom-b")
    segments = [
        {"id": 1, "start": 1.5, "end": 3.5, "text": "Zara sa ghee daal do", "words": []},
        {"id": 2, "start": 12.0, "end": 14.0, "text": "Ab doodh daalenge", "words": []},
    ]
    tools.set_session_context("test-sid", SAMPLE_VIDEO, 32.0, segments, cfg=custom_cfg)
    isolated_job_store.init_job("test-sid", stage="analyzing")

    try:
        tx_text = tools.get_transcript()
        assert "[1] 1.50-3.50 Zara sa ghee daal do" in tx_text

        with (
            patch("backend.vision.ask", return_value=fake_vision_resp),
            patch("backend.s3_io.upload_file", side_effect=fake_upload),
            patch("backend.s3_io.put_json", side_effect=fake_put_json),
        ):
            # Mixed list with a non-dict item should not crash the whole batch
            req_payload = json.dumps(
                [
                    "bad-entry",
                    {
                        "segment_id": 1,
                        "cue_type": "quantity",
                        "question": "How much ghee does she add?",
                    },
                ]
            )
            inspected = json.loads(tools.inspect_moments(req_payload))
            assert len(inspected) == 2
            assert inspected[0]["confidence"] == "low"
            ref_frame = inspected[1]["reference_frame"]
            assert ref_frame.startswith("frames/test-sid/")
            assert ref_frame in uploaded

            # Temp window directories must be cleaned up after upload
            windows_dir = custom_cfg.video_cache_dir / "windows"
            assert not windows_dir.exists() or list(windows_dir.iterdir()) == []

            assert tools.save_recipe(json.dumps({"dish": "Gajar Halwa"})).startswith(
                "validation error:"
            )

            def make_recipe(frame_ref: str) -> dict:
                return {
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
                            "reference_frame": frame_ref,
                            "what_can_go_wrong": "Smoking ghee turns bitter; lower heat.",
                        }
                    ],
                }

            # Reject arbitrary or uninspected reference frames
            assert tools.save_recipe(
                json.dumps(make_recipe("videos/other/raw.mp4"))
            ).startswith("validation error:")
            assert tools.save_recipe(
                json.dumps(make_recipe("frames/test-sid/99_99_000.jpg"))
            ).startswith("validation error:")

            assert tools.save_recipe(json.dumps(make_recipe(ref_frame))) == "saved"
            assert "recipes/test-sid/recipe.json" in saved_json
            assert all(cfg is custom_cfg for cfg in seen_cfgs)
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


def test_process_marks_job_failed_when_s3_exists_raises(isolated_job_store):
    client = TestClient(backend_main.app)
    s3_err = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "forbidden"}}, "HeadObject"
    )
    with (
        patch("backend.s3_io.get_json", return_value=None),
        patch("backend.s3_io.exists", side_effect=s3_err),
    ):
        resp = client.post("/process/s3-err-sid")
        assert resp.status_code == 503

    status = isolated_job_store.get_status("s3-err-sid")
    assert status is not None
    assert status["stage"] == "failed"
    assert "AccessDenied" in (status["error"] or "")


def test_eval_unit_conversion_and_word_boundaries():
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

    # Single-letter units must not match inside normal words
    assert eval_mod.to_grams_range("1", "2", "heaping tbsp", "ghee") == (13.65, 27.3)
    assert eval_mod.to_grams_range("1", "2", "level tbsp", "ghee") == (13.65, 27.3)
    assert eval_mod.to_grams_range("1", "1", "small katori", "milk") == (154.5, 154.5)
    assert eval_mod.to_grams_range("1", "2", "serving spoon", "ghee") is None
    assert eval_mod.to_grams_range("100", "150", "approx g", "ghee") == (100.0, 150.0)


def test_frame_keys_preserve_milliseconds():
    assert tools._format_mm_ss(2.1) == "00_02_100"
    assert tools._format_mm_ss(2.4) == "00_02_400"
    assert tools._format_mm_ss(2.1) != tools._format_mm_ss(2.4)


def test_s3_key_validators_reject_traversal():
    with pytest.raises(ValueError):
        s3_io.video_key("../evil")
    with pytest.raises(ValueError):
        s3_io.frame_key("valid-sid", "../secret")


def test_job_store_persists_across_instances_and_guards_active(tmp_path):
    store_a = JobStore(state_dir=tmp_path)
    store_b = JobStore(state_dir=tmp_path)

    assert store_a.try_start_job("sess-1", stage="uploaded") is True
    store_a.set_stage("sess-1", "analyzing")

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda i: store_b.add_trace("sess-1", "t", f"m{i}"), range(12)))

    status = store_b.get_status("sess-1")
    assert status is not None
    assert status["stage"] == "analyzing"
    assert len(status["trace"]) == 12

    assert store_b.try_start_job("sess-1", stage="uploaded") is False

    store_b.fail_job("sess-1", "transient error")
    assert store_a.try_start_job("sess-1", stage="uploaded") is True


def test_forced_rerun_respects_active_job_guard(isolated_job_store):
    client = TestClient(backend_main.app)
    sid = "guard-force-test"
    isolated_job_store.init_job(sid, stage="analyzing")

    with (
        patch("backend.s3_io.exists", return_value=True),
        patch("backend.main._run_pipeline_bg") as mock_bg,
    ):
        resp = client.post(f"/process/{sid}?force=1")
        assert resp.status_code == 200
        assert resp.json() == {"status": "started"}
        mock_bg.assert_not_called()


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

    assert eval_mod.to_grams_range("3", "1", "tbsp", "ghee") is None
    assert eval_mod.to_grams_range("-1", "2", "tbsp", "ghee") is None
    assert eval_mod.to_grams_range("1-2", "3", "tbsp", "ghee") is None
    assert eval_mod.to_grams_range("1", "2", "tbsp", "ghee") is not None


def test_mantle_vision_and_agent_builder(tmp_path):
    img_path = tmp_path / "frame.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xd9")

    mantle_cfg = replace(
        vision.settings,
        bedrock_provider="mantle",
        bedrock_api_key="test-mantle-key",
        bedrock_mantle_base_url="https://bedrock-mantle.ap-southeast-2.api.aws/v1",
        vision_model_id="qwen.qwen3-vl-235b-a22b-instruct",
        agent_model_id="qwen.qwen3-next-80b-a3b-instruct",
    )

    mock_client = MagicMock()
    mock_msg = MagicMock()
    mock_msg.content = json.dumps(
        {
            "observation": "ghee melting in kadhai",
            "gesture_or_tool": "tbsp",
            "quantity_estimate": {"low": "1", "high": "2", "unit": "tbsp"},
            "visual_state": "glossy yellow",
            "best_frame_ts": 2.0,
            "confidence": "high",
            "why_uncertain": None,
        }
    )
    mock_choice = MagicMock(message=mock_msg)
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

    with patch("backend.vision.get_mantle_client", return_value=mock_client):
        result = vision.ask(
            [(2.0, str(img_path))],
            "thoda sa ghee",
            "How much ghee?",
            cfg=mantle_cfg,
        )

    assert result["confidence"] == "high"
    assert result["quantity_estimate"]["unit"] == "tbsp"
    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "qwen.qwen3-vl-235b-a22b-instruct"
    assert kwargs["messages"][0]["content"][0]["type"] == "image_url"

    built_agent = agent.build_agent(cfg=mantle_cfg)
    assert built_agent.model.config["model_id"] == "qwen.qwen3-next-80b-a3b-instruct"


def test_schema_coerces_numeric_quantities_and_drops_empty_quantity():
    from backend.schemas import Step

    step_num = Step(
        n=1,
        action="Add sugar",
        dadi_quote="cheeni daalo",
        timestamp=12.0,
        quantity={"low": 150, "high": 250.5, "unit": "g", "confidence": "medium", "basis": "pour"},
        dont_move_on_until="dissolved",
        reference_frame="frames/s/00_12_000.jpg",
        what_can_go_wrong="grainy",
    )
    assert step_num.quantity is not None
    assert step_num.quantity.low == "150"
    assert step_num.quantity.high == "250.5"

    step_empty = Step(
        n=2,
        action="Stir",
        dadi_quote="milao",
        timestamp=20.0,
        quantity={"low": None, "high": None, "unit": None, "confidence": "high", "basis": "none"},
        dont_move_on_until="mixed",
        reference_frame="frames/s/00_20_000.jpg",
        what_can_go_wrong="sticks",
    )
    assert step_empty.quantity is None


def test_settings_auto_selects_mantle_when_api_key_set(monkeypatch):
    from backend.config import Settings

    monkeypatch.delenv("BEDROCK_PROVIDER", raising=False)
    monkeypatch.delenv("BEDROCK_API_KEY", raising=False)
    monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
    monkeypatch.setenv("API", "test-legacy-api-key")
    monkeypatch.delenv("VISION_MODEL_ID", raising=False)
    monkeypatch.delenv("AGENT_MODEL_ID", raising=False)

    cfg = Settings.from_env()
    assert cfg.bedrock_provider == "mantle"
    assert cfg.bedrock_api_key == "test-legacy-api-key"
    assert cfg.vision_model_id == "qwen.qwen3-vl-235b-a22b-instruct"
    assert cfg.agent_model_id == "qwen.qwen3-next-80b-a3b-instruct"
