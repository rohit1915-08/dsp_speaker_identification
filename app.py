import streamlit as st
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from dsp_engine import SentinelDSPEngine
from faster_whisper import WhisperModel
from audiorecorder import audiorecorder

# --- Page Config & State ---
st.set_page_config(page_title="Sentinel AI - DSP Engine", layout="wide")

if 'dsp' not in st.session_state:
    st.session_state.dsp = SentinelDSPEngine()
if 'whisper' not in st.session_state:
    # 'tiny' is fastest for debugging transcription issues
    st.session_state.whisper = WhisperModel("tiny", device="cpu", compute_type="int8")

dsp = st.session_state.dsp
model = st.session_state.whisper
DB_FILE = "speaker_db.json"

# --- Database Helpers ---
def load_db():
    if not os.path.exists(DB_FILE) or os.stat(DB_FILE).st_size == 0:
        return {}
    with open(DB_FILE, 'r') as f:
        return json.load(f)

def save_db(data):
    with open(DB_FILE, 'w') as f:
        json.dump(data, f)

# --- UI Layout ---
st.title("🎙️ Sentinel AI: DSP Speaker Identification")
tab1, tab2, tab3 = st.tabs(["👤 Enrollment", "📅 Live Meeting", "📊 Signal Analysis"])

with tab1:
    st.header("1. Voice Print Registration")
    name = st.text_input("Enter Speaker Name", placeholder="ROHIT")
    audio = audiorecorder("Start Enrollment Recording", "Stop Recording 🛑")
    
    if len(audio) > 0:
        samples = np.array(audio.get_array_of_samples())
        if audio.channels == 2: samples = samples.reshape((-1, 2)).mean(axis=1)
        audio_data = samples.astype(np.float32) / 32768.0
        
        v_print = dsp.extract_features(audio_data).tolist()
        db = load_db()
        db[name] = v_print
        save_db(db)
        st.success(f"Registered {name}. Vector stored.")

with tab2:
    st.header("2. Meeting Diarization")
    meeting_audio = audiorecorder("Start Meeting", "Stop Meeting 🛑")
    
    if len(meeting_audio) > 0:
        db = load_db()
        # Convert audio
        m_samples = np.array(meeting_audio.get_array_of_samples())
        if meeting_audio.channels == 2: m_samples = m_samples.reshape((-1, 2)).mean(axis=1)
        raw_audio = m_samples.astype(np.float32) / 32768.0
        
        # TRANSCRIPTION LOGIC
        with st.spinner("Processing Signal & Transcribing..."):
            try:
                # vad_filter=True is important for ECE projects to show noise handling
                segments, _ = model.transcribe(raw_audio, beam_size=5, vad_filter=True)
                
                found_segments = False
                for s in segments:
                    found_segments = True
                    # DSP Windowing for ID
                    start_s, end_s = int(s.start * 16000), int(s.end * 16000)
                    segment_audio = raw_audio[start_s:end_s]
                    
                    if len(segment_audio) > 400:
                        seg_v_print = dsp.extract_features(segment_audio)
                        best_match, max_sim = "Unknown", -1
                        for n, v in db.items():
                            sim = dsp.compute_similarity(seg_v_print, np.array(v))
                            if sim > max_sim: max_sim, best_match = sim, n
                        
                        speaker = best_match if max_sim > 0.8 else "Unknown"
                        st.markdown(f"**{speaker}** ({max_sim:.2f}): {s.text}")
                
                if not found_segments:
                    st.warning("Audio captured, but no speech detected. Try speaking louder or checking mic settings.")
            except Exception as e:
                st.error(f"DSP/AI Error: {e}")

with tab3:
    st.header("3. Mathematical Evidence")
    if 'raw_audio' in locals():
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        ax.plot(raw_audio[:16000], color='#00FFAA') # Plot first second
        ax.set_title("Time Domain: Speech Waveform")
        ax.set_xlabel("Samples")
        ax.set_ylabel("Amplitude")
        st.pyplot(fig)
    else:
        st.info("No audio data available for analysis yet.")