"""Tandem AI Labs - 6G Network Copilot (Streamlit front-end).

Talks to the FastAPI backend:
    GET  /health
    POST /chat                -> {"response": str, "artifacts": [{"id", "url"}]}
    GET  /artifacts/{id}      -> PNG heatmap

Run:  streamlit run streamlit_app.py
"""
import os
import time
import uuid

import requests
import streamlit as st

try:  # optional: pick up COPILOT_API_URL from .env
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

API_URL = os.getenv("COPILOT_API_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 600  # seconds - ray tracing on large scenes can take a while
BOOKING_URL = "https://cal.com/aryandhawan"  # e.g. https://cal.com/your-name/15min

st.set_page_config(
    page_title="6G Network Copilot | Tandem AI Labs",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
      #MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {visibility: hidden;}
      .block-container {max-width: 1000px; padding-top: 4.2rem; padding-bottom: 6rem;}

      /* hero */
      .hero {padding: 0.2rem 0 1.2rem 0;}
      .hero .eyebrow {
        font-size: 0.78rem; letter-spacing: 0.18em; text-transform: uppercase;
        color: #22d3ee; font-weight: 600; margin-bottom: 0.35rem;
      }
      .hero h1 {
        font-size: 2.5rem; line-height: 1.1; margin: 0; padding: 0; font-weight: 750;
        background: linear-gradient(90deg, #e6eaf5 0%, #22d3ee 60%, #818cf8 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      }
      .hero p {color: #9aa6c4; margin: 0.55rem 0 0 0; font-size: 1.02rem;}

      /* feature cards on the empty state */
      .cards {display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.9rem; margin: 1.2rem 0 0.6rem 0;}
      .card {
        background: linear-gradient(160deg, rgba(34,211,238,0.07), rgba(129,140,248,0.05));
        border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 1rem 1.1rem;
      }
      .card .icon {font-size: 1.3rem;}
      .card h4 {margin: 0.35rem 0 0.25rem 0; font-size: 0.98rem; color: #e6eaf5;}
      .card p {margin: 0; font-size: 0.86rem; color: #9aa6c4; line-height: 1.45;}

      /* chat bubbles */
      [data-testid="stChatMessage"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 16px; padding: 0.9rem 1.1rem; margin-bottom: 0.7rem;
      }
      [data-testid="stImage"] img {
        border-radius: 12px; border: 1px solid rgba(255,255,255,0.10);
        box-shadow: 0 6px 24px rgba(0,0,0,0.35);
      }

      /* sidebar */
      [data-testid="stSidebar"] {border-right: 1px solid rgba(255,255,255,0.07);}
      [data-testid="stSidebar"] .stButton button {width: 100%; text-align: left; justify-content: flex-start;}
      .brand {font-weight: 750; font-size: 1.15rem; color: #e6eaf5; letter-spacing: 0.01em;}
      .brand span {color: #22d3ee;}
      .tagline {color: #9aa6c4; font-size: 0.82rem; margin-top: 0.1rem;}
      .pill {
        display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.22rem 0.7rem;
        border-radius: 999px; font-size: 0.78rem; border: 1px solid rgba(255,255,255,0.12);
        background: rgba(255,255,255,0.04); color: #cdd6ee; margin-top: 0.7rem;
      }
      .dot {width: 8px; height: 8px; border-radius: 50%; display: inline-block;}
      .dot.on {background: #34d399; box-shadow: 0 0 8px #34d399;}
      .dot.off {background: #f87171; box-shadow: 0 0 8px #f87171;}
      a.cta {
        display: block; text-align: center; text-decoration: none !important; font-weight: 650;
        font-size: 0.9rem; padding: 0.7rem 0.9rem; border-radius: 12px; color: #06202a !important;
        background: linear-gradient(90deg, #22d3ee, #818cf8);
        box-shadow: 0 6px 20px rgba(34,211,238,0.25); transition: transform .15s ease, box-shadow .15s ease;
      }
      a.cta:hover {transform: translateY(-1px); box-shadow: 0 10px 26px rgba(34,211,238,0.38);}
      .cta-box {margin-top: 0.4rem;}
      .cta-box .lead {color: #cdd6ee; font-size: 0.86rem; font-weight: 600; margin-bottom: 0.2rem;}
      .cta-box .sub {color: #7f8bab; font-size: 0.76rem; margin-bottom: 0.6rem; line-height: 1.45;}
      .side-note {color: #7f8bab; font-size: 0.76rem; line-height: 1.5;}
      code {font-size: 0.82em;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Example prompts (shown in the sidebar and on the empty state)
# --------------------------------------------------------------------------- #
EXAMPLES = {
    "🗂️  List the scenes": "List the available scenes.",
    "🏙️  Street canyon, 2 transmitters": (
        "Run a radio map on simple_street_canyon with two transmitters: tx1 at "
        "[0, 30, 10] with power 44 dBm and tx2 at [40, -30, 10] with power 44 dBm. "
        "Use a -95 dBm threshold and a 5 meter cell size. Tell me the dead-zone "
        "percentage and the median signal level."
    ),
    "🌆  Munich, rooftop transmitter": (
        "Run a radio map on the munich scene with one transmitter, tx1 at "
        "[8.5, 21, 27] with power 44 dBm. Use a -95 dBm threshold and a 10 meter "
        "cell size. Tell me the dead-zone percentage and the median signal level."
    ),
}

# --------------------------------------------------------------------------- #
# State and API helpers
# --------------------------------------------------------------------------- #
def new_session_id() -> str:
    return f"demo-{uuid.uuid4().hex[:12]}"


st.session_state.setdefault("session_id", new_session_id())
st.session_state.setdefault("messages", [])


def reset_chat() -> None:
    st.session_state.session_id = new_session_id()
    st.session_state.messages = []


def clean_text(text: str) -> str:
    """Replace the exotic spaces/hyphens the model sometimes emits with plain ASCII."""
    for bad, good in (("\u202f", " "), ("\u00a0", " "), ("\u2009", " "), ("\u2011", "-")):
        text = text.replace(bad, good)
    return text


@st.cache_data(ttl=10, show_spinner=False)
def api_online() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).ok
    except requests.RequestException:
        return False


@st.cache_data(show_spinner=False)
def fetch_image(path: str) -> bytes:
    # raises on failure, so failures are never cached
    r = requests.get(f"{API_URL}{path}", timeout=30)
    r.raise_for_status()
    return r.content


def ask_copilot(text: str) -> dict:
    # Both field names are sent so this works whichever one the request model uses;
    # Pydantic ignores the extra one.
    payload = {
        "session_id": st.session_state.session_id,
        "message": text,
        "messages": text,
    }
    r = requests.post(f"{API_URL}/chat", json=payload, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def show_artifact(art: dict, key: str) -> None:
    try:
        img = fetch_image(art["url"])
    except requests.RequestException:
        st.warning("The heatmap was generated, but it could not be loaded from the server.")
        return
    st.image(img, caption="Best-server signal strength (dBm). Gray cells receive no signal.")
    st.download_button(
        "⬇  Download heatmap (PNG)",
        data=img,
        file_name=f"coverage_{art['id'][:8]}.png",
        mime="image/png",
        key=f"dl-{key}",
    )


def render_message(msg: dict, idx: int) -> None:
    avatar = "📡" if msg["role"] == "assistant" else "🧑‍💻"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        for art in msg.get("artifacts", []):
            show_artifact(art, key=f"{idx}-{art['id']}")
        if msg.get("elapsed"):
            st.caption(f"answered in {msg['elapsed']:.1f} s")


def render_welcome() -> None:
    st.markdown(
        """
        <div class="cards">
          <div class="card"><div class="icon">📶</div><h4>Coverage maps</h4>
            <p>Ray-traced best-server heatmaps with transmitters marked and dead zones in gray.</p></div>
          <div class="card"><div class="icon">📊</div><h4>Real metrics</h4>
            <p>Dead-zone share, signal percentiles and the strongest-server split per transmitter.</p></div>
          <div class="card"><div class="icon">🛰️</div><h4>Link analysis</h4>
            <p>Line-of-sight, path gain and delay spread for any transmitter and receiver pair.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("##### Try one of these")
    cols = st.columns(len(EXAMPLES))
    for col, (label, prompt) in zip(cols, EXAMPLES.items()):
        if col.button(label, key=f"welcome-{label}"):
            st.session_state.pending_prompt = prompt
            st.rerun()


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        '<div class="brand">Tandem <span>AI Labs</span></div>'
        '<div class="tagline">Applied AI agents, built for production</div>',
        unsafe_allow_html=True,
    )
    online = api_online()
    st.markdown(
        f'<div class="pill"><span class="dot {"on" if online else "off"}"></span>'
        f'{"Copilot API online" if online else "Copilot API offline"}</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    if st.button("＋  New chat"):
        reset_chat()
        st.rerun()

    st.markdown("##### Quick prompts")
    for label, prompt in EXAMPLES.items():
        if st.button(label, key=f"side-{label}"):
            st.session_state.pending_prompt = prompt
            st.rerun()

    st.divider()
    if BOOKING_URL.startswith("http"):
        st.markdown(
            '<div class="cta-box">'
            '<div class="lead">Want an AI agent like this for your business?</div>'
            '<div class="sub">Book a free 15-minute audit and we will map where AI can save you time.</div>'
            f'<a class="cta" href="{BOOKING_URL}" target="_blank" rel="noopener">📅&nbsp; Book a free audit</a>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.write("")
    st.markdown(
        '<div class="side-note">Powered by Sionna RT ray tracing, LangGraph and FastAPI.</div>',
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Tandem AI Labs · Demo</div>
      <h1>6G Network Copilot</h1>
      <p>Ask about coverage in plain English. The copilot runs ray-traced simulations and shows you the heatmap.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

typed = st.chat_input("Ask about coverage, dead zones, or a link between two points...")
prompt = typed or st.session_state.pop("pending_prompt", None)

for i, m in enumerate(st.session_state.messages):
    render_message(m, i)

if not st.session_state.messages and not prompt:
    render_welcome()

if prompt:
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    render_message(user_msg, len(st.session_state.messages) - 1)

    with st.chat_message("assistant", avatar="📡"):
        started = time.time()
        reply, artifacts, failed = "", [], False
        with st.spinner("Running the simulation... large scenes can take a minute."):
            try:
                data = ask_copilot(prompt)
                reply = clean_text(data.get("response", "") or "(empty response)")
                artifacts = data.get("artifacts", []) or []
            except requests.Timeout:
                reply, failed = "The simulation took too long and the request timed out. Try a larger cell size.", True
            except requests.ConnectionError:
                reply, failed = f"I can't reach the Copilot API at `{API_URL}`. Is the server running?", True
            except requests.HTTPError as err:
                detail = ""
                try:
                    detail = err.response.json().get("detail", "")
                except Exception:
                    pass
                reply, failed = f"The server returned an error ({err.response.status_code}). {detail}".strip(), True
            except requests.RequestException as err:
                reply, failed = f"Something went wrong talking to the server: {err}", True

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": reply,
                "artifacts": artifacts,
                "elapsed": None if failed else time.time() - started,
            }
        )
    st.rerun()