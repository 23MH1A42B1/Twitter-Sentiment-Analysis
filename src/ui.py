import os
import streamlit as st
import requests
import pandas as pd

# Load environment variables
API_HOST = os.getenv("API_HOST", "localhost")
API_PORT = os.getenv("API_PORT", "8000")
API_URL = f"http://{API_HOST}:{API_PORT}"

# App Config
st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@400;700&display=swap');
    
    /* Global Styles */
    .stApp {
        background: radial-gradient(circle at 50% 50%, #0f172a 0%, #020617 100%);
        color: #f8fafc;
        font-family: 'Outfit', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #38bdf8 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(15, 23, 42, 0.45);
        backdrop-filter: blur(16px) saturate(180%);
        -webkit-backdrop-filter: blur(16px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(56, 189, 248, 0.3);
        box-shadow: 0 8px 32px 0 rgba(56, 189, 248, 0.1);
        transform: translateY(-2px);
    }
    
    /* Custom Badges */
    .sentiment-badge {
        display: inline-block;
        padding: 8px 18px;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 50px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        text-align: center;
        margin-bottom: 15px;
    }
    .badge-positive {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        box-shadow: 0 0 15px rgba(52, 211, 153, 0.2);
    }
    .badge-negative {
        background: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
        box-shadow: 0 0 15px rgba(248, 113, 113, 0.2);
    }
    
    /* Health Status Indicator */
    .status-indicator {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.9rem;
        padding: 6px 12px;
        border-radius: 8px;
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .dot {
        height: 10px;
        width: 10px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-green {
        background-color: #10b981;
        box-shadow: 0 0 8px #10b981;
    }
    .dot-red {
        background-color: #ef4444;
        box-shadow: 0 0 8px #ef4444;
    }
    
    /* Streamlit overrides */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #0284c7 0%, #7c3aed 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3);
        width: 100%;
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(56, 189, 248, 0.4);
        background: linear-gradient(135deg, #38bdf8 0%, #8b5cf6 100%);
    }
    
    /* Text input styling */
    div.stTextArea textarea {
        background-color: rgba(15, 23, 42, 0.6) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 10px !important;
        font-family: 'Outfit', sans-serif !important;
    }
    div.stTextArea textarea:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 1px #38bdf8 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to check API Health
def get_api_health(url):
    try:
        response = requests.get(f"{url}/health", timeout=3)
        if response.status_code == 200:
            data = response.json()
            return True, data.get("model_status", "unknown")
    except Exception:
        pass
    return False, "offline"

# Check API status
api_healthy, model_status = get_api_health(API_URL)

# Initialize Session State
if "history" not in st.session_state:
    st.session_state.history = []

# --- Sidebar Layout ---
with st.sidebar:
    st.markdown("<h2 style='text-align: center; margin-bottom: 20px;'>🛠️ Operations Hub</h2>", unsafe_allow_html=True)
    
    # API Configurations
    st.markdown("### Backend connection")
    config_url = st.text_input("FastAPI Endpoint URL", value=API_URL)
    
    # Refresh health status
    if st.button("🔄 Refresh Connection"):
        api_healthy, model_status = get_api_health(config_url)
        
    # Health status display
    if api_healthy:
        st.markdown(f"""
            <div class="status-indicator">
                <span class="dot dot-green"></span>
                <span>API Status: <strong>Connected</strong></span>
            </div>
            <div class="status-indicator" style="margin-top: 10px;">
                <span>BERT Model: <strong>{model_status.upper()}</strong></span>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="status-indicator">
                <span class="dot dot-red"></span>
                <span>API Status: <strong>Disconnected</strong></span>
            </div>
        """, unsafe_allow_html=True)
        st.warning("⚠️ Could not reach the API backend. If running locally, check if uvicorn is running. If in Docker, wait for the container to start.")

    st.markdown("---")
    st.markdown("### Model Details")
    st.info("""
        **Architecture**: BERT Fine-Tuned
        \n**Task**: Binary Sentiment Classification (IMDb Dataset)
        \n**Deployment**: Containerized FastAPI + Streamlit
    """)
    
    st.markdown("<div style='text-align: center; color: #64748b; font-size: 0.8rem; margin-top: 30px;'>Twitter Sentiment Analyzer v1.0.0</div>", unsafe_allow_html=True)

# --- Main Layout ---
col1, col2 = st.columns([7, 5])

with col1:
    st.markdown("<h1>🐦 Twitter Sentiment Analyzer</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 1.15rem; color: #94a3b8; margin-top: -10px;'>A production-grade NLP service powered by a fine-tuned BERT Transformer. Analyze the emotional tone of reviews, tweets, and comments in real-time.</p>", unsafe_allow_html=True)
    
    # Main Glass Card for input
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("<h3>📝 Enter Text to Analyze</h3>", unsafe_allow_html=True)
    
    input_text = st.text_area(
        label="Input text",
        label_visibility="collapsed",
        placeholder="Paste a tweet, review, or comment here... (e.g. 'I absolutely loved this movie! The acting was incredible.')",
        height=150
    )
    
    submit_btn = st.button("🚀 Analyze Sentiment")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Examples
    st.markdown("### 💡 Quick Templates")
    ex_col1, ex_col2, ex_col3 = st.columns(3)
    
    example_texts = {
        "Positive": "Just tried the new interface. It's incredibly fluid and fast! Highly recommended.",
        "Negative": "This application keeps crashing on launch. Terrible experience, support is non-existent.",
        "Mixed": "The design looks gorgeous, but it feels sluggish and is missing some basic features."
    }
    
    with ex_col1:
        if st.button("🟢 Positive Sample"):
            st.session_state.temp_text = example_texts["Positive"]
            st.rerun()
            
    with ex_col2:
        if st.button("🔴 Negative Sample"):
            st.session_state.temp_text = example_texts["Negative"]
            st.rerun()
            
    with ex_col3:
        if st.button("🟡 Mixed Sample"):
            st.session_state.temp_text = example_texts["Mixed"]
            st.rerun()

    # Pre-fill with template if selected
    if "temp_text" in st.session_state:
        # Assign it and clear it
        input_text = st.session_state.temp_text
        del st.session_state.temp_text
        st.info("Template loaded! Click 'Analyze Sentiment' below to process.")

with col2:
    st.markdown("<h2>📊 Analysis Dashboard</h2>", unsafe_allow_html=True)
    
    # Process Button Action
    if submit_btn or (input_text and "submit_btn" in st.session_state):
        if not input_text.strip():
            st.error("❌ Input text cannot be empty.")
        elif not api_healthy:
            st.error("❌ Cannot connect to API backend. Please check connection.")
        else:
            with st.spinner("Analyzing text using BERT..."):
                try:
                    response = requests.post(
                        f"{config_url}/predict",
                        json={"text": input_text.strip()},
                        timeout=5
                    )
                    
                    if response.status_code == 200:
                        res = response.json()
                        sentiment = res["sentiment"]
                        confidence = res["confidence"]
                        
                        # Add to history
                        st.session_state.history.insert(0, {
                            "text": input_text,
                            "sentiment": sentiment,
                            "confidence": confidence
                        })
                        
                        # Output card
                        badge_class = "badge-positive" if sentiment == "positive" else "badge-negative"
                        emoji = "✨" if sentiment == "positive" else "💔"
                        
                        st.markdown(f"""
                            <div class="glass-card">
                                <h3>Result</h3>
                                <div class="sentiment-badge {badge_class}">
                                    {emoji} {sentiment}
                                </div>
                                <div style="margin-top: 15px;">
                                    <p style="font-size: 1rem; color: #94a3b8; margin-bottom: 5px;">Confidence Score</p>
                                    <h2 style="margin: 0; color: #f8fafc; font-size: 2.2rem; font-family: 'Space Grotesk' !important;">
                                        {confidence * 100:.2f}%
                                    </h2>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                        
                        # Confidence indicator progress bar
                        progress_color = "#10b981" if sentiment == "positive" else "#ef4444"
                        st.markdown(f"""
                            <div style="background-color: rgba(255, 255, 255, 0.05); height: 8px; border-radius: 4px; overflow: hidden;">
                                <div style="background-color: {progress_color}; width: {confidence * 100}%; height: 100%; border-radius: 4px;"></div>
                            </div>
                        """, unsafe_allow_html=True)
                        
                    elif response.status_code == 400:
                        st.error(f"Bad Request: {response.json().get('detail', 'Invalid input.')}")
                    else:
                        st.error(f"Error {response.status_code}: {response.text}")
                except Exception as e:
                    st.error(f"Exception during request: {str(e)}")
    else:
        st.markdown("""
            <div class="glass-card" style="text-align: center; padding: 40px 20px; color: #64748b;">
                <p style="font-size: 4rem; margin: 0;">🔮</p>
                <p style="font-size: 1.1rem; margin-top: 10px;">Waiting for input... Enter text on the left and run analysis to see model predictions.</p>
            </div>
        """, unsafe_allow_html=True)

    # History Section
    if st.session_state.history:
        st.markdown("### 📜 Session History")
        for item in st.session_state.history[:5]:  # show last 5
            sentiment = item["sentiment"]
            conf = item["confidence"]
            text_preview = item["text"][:75] + "..." if len(item["text"]) > 75 else item["text"]
            badge_color = "#34d399" if sentiment == "positive" else "#f87171"
            
            st.markdown(f"""
                <div style="padding: 12px; margin-bottom: 8px; border-radius: 8px; background: rgba(255, 255, 255, 0.02); border-left: 4px solid {badge_color};">
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; color: #94a3b8;">
                        <span style="color: {badge_color}; font-weight: bold;">{sentiment.upper()} ({conf * 100:.1f}%)</span>
                    </div>
                    <p style="margin: 4px 0 0 0; font-size: 0.9rem; color: #cbd5e1; line-height: 1.4;">"{text_preview}"</p>
                </div>
            """, unsafe_allow_html=True)
