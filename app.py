"""Interactive Streamlit demo for Andaaz Se."""

import json
from pathlib import Path

import streamlit as st

from andaaz_se.pipeline import AndaazRecipePipeline

st.set_page_config(page_title="Andaaz Se — Dadi's Recipe Aligner", layout="wide")
st.title("Andaaz Se — Turning Dadi's Intuition into a Recipe Anyone Can Follow")
st.caption("Multimodal Speech-to-Action Alignment + Vague Quantity Calibration + Visual State Checkpoints")

ckpt_path = st.sidebar.text_input("Model Checkpoint", "checkpoints/andaaz_model.pt")
sample_video = "benchmark_data/val/ep_val_00.mp4"
sample_transcript = "benchmark_data/val/ep_val_00_transcript.json"

mode = st.sidebar.radio("Input Source", ["Held-Out Validation Demo", "Custom Paths"])
if mode == "Held-Out Validation Demo":
    video_path = sample_video
    transcript_path = sample_transcript
else:
    video_path = st.sidebar.text_input("Video Path (.mp4)", sample_video)
    transcript_path = st.sidebar.text_input("Transcript Path (.json/.srt)", sample_transcript)

if st.sidebar.button("Run Andaaz Se Model", type="primary"):
    if not Path(ckpt_path).exists():
        st.error(f"Checkpoint not found at {ckpt_path}. Run `python3 -m andaaz_se.train` first.")
    else:
        with st.spinner("Aligning commentary to visual gestures & calibrating quantities..."):
            pipe = AndaazRecipePipeline(checkpoint_path=ckpt_path)
            recipe = pipe.process_video(video_path=video_path, transcript_path=transcript_path, out_dir="outputs/ui_demo")
        st.session_state["recipe"] = recipe

if "recipe" in st.session_state:
    recipe = st.session_state["recipe"]
    col1, col2 = st.columns([1.1, 1.0])

    with col1:
        st.subheader("Dadi-to-Grams Translator")
        st.dataframe(
            [
                {
                    "Ingredient": ing["ingredient"].title(),
                    "Dadi Said": ing["dadi_phrase"],
                    "Calibrated": ing["calibrated_measure"],
                    "Approx (ml)": ing["approx_ml"],
                    "Aligned Time (s)": ing["aligned_peak_s"],
                }
                for ing in recipe["ingredients"]
            ],
            use_container_width=True,
        )

        st.subheader("Critical Sensory Checkpoints")
        for cp in recipe["sensory_checkpoints"]:
            st.markdown(f"**{cp['state']}** at `{cp['timestamp_s']}s` (conf `{cp['confidence']}`): {cp['visual_guide']}")
            if cp["keyframe_path"] and Path(cp["keyframe_path"]).exists():
                st.image(cp["keyframe_path"], width=320)

    with col2:
        st.subheader("Aligned Recipe Timeline & Evidence Clips")
        for step in recipe["steps"]:
            with st.expander(
                f"Step {step['step_number']}: {step['action_type']} ({step['ingredient']}) @ {step['aligned_peak_s']}s",
                expanded=True,
            ):
                st.write(f"**Dadi said ({step['speech_time_s']}s):** {step['spoken_quote']}")
                st.write(
                    f"**Aligned physical action:** `{step['aligned_start_s']}s – {step['aligned_end_s']}s` "
                    f"(shift `{step['temporal_shift_s']:+.2f}s`)"
                )
                if step["calibrated_measure"]:
                    st.success(f"Calibrated: **{step['calibrated_measure']}** (~{step['approx_ml']} ml)")
                st.info(f"**Pan state (`{step['cooking_state']}`):** {step['sensory_cue']}")
                if step["keyframe_path"] and Path(step["keyframe_path"]).exists():
                    st.image(step["keyframe_path"], width=260)

    with st.expander("Raw JSON Output"):
        st.code(json.dumps(recipe, indent=2), language="json")
