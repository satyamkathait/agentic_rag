import os
from typing import TypedDict, Annotated

import streamlit as st
import streamlit.components.v1 as components

from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# must be the first Streamlit command
st.set_page_config(page_title="Campus Assistant", page_icon="🎓", layout="centered")
load_dotenv()


# =====================================================================
# YOUR BACKEND (unchanged logic, wrapped in a function so it is cached
# and only runs once instead of on every Streamlit rerun)
# =====================================================================
@st.cache_resource(show_spinner="🧠 Loading models and indexing documents (first run takes a bit)...")
def load_backend():
    # Step 1 building rag retriever
    embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

    def build_retriver(pdf_path: str):
        loader = PyPDFLoader(pdf_path)
        document = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

        chunks = splitter.split_documents(document)

        vectorstore = FAISS.from_documents(chunks, embeddings)

        return vectorstore.as_retriever(search_kwargs={"k": 4})

    acedemic_retriever = build_retriver("academics_handbook.pdf")
    fee_retriever = build_retriver("fee_structure.pdf")

    # step 2 LLM
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)

    # step 3 state
    class State(TypedDict):
        programme: str
        messages: Annotated[list, add_messages]
        query_type: str
        retrieved_context: str

    # nodes
    def classifier_node(state: State) -> dict:
        """Look at the latest user message and decide which path  to take """

        last_message = state["messages"][-1].content

        prompt = (
            "Classify the following student query into exactly one category: "
            "'academic', 'fee', or 'general'.\n\n"
            "Use 'academic' for questions about attendance, exams, grading, credits, "
            "promotion, course structure, summer training, or degree requirements.\n"
            "Use 'fee' for questions about tuition, payment, refund, late charges, "
            "scholarships, or any money-related topic.\n"
            "Use 'general' for greetings, casual talk, or anything not related to "
            "the college rules or fee.\n\n"
            f"Query: {last_message}\n\n"
            "Return only one word: academic, fee, or general."
        )

        response = llm.invoke(prompt)
        category = response.content.strip().lower()

        if "academic" in category:
            category = "academic"
        elif "fee" in category:
            category = "fee"
        else:
            category = "general"

        return {"query_type": category}

    def academic_rag_node(state: State) -> dict:
        """Retrieves relevant chunks from the academics handbook."""
        query = state["messages"][-1].content
        docs = acedemic_retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in docs])
        return {"retrieved_context": context}

    def fee_rag_node(state: State) -> dict:
        """Retrieves relevant chunks from the fee structure PDF."""
        query = state["messages"][-1].content
        docs = fee_retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in docs])
        return {"retrieved_context": context}

    def general_node(state: State) -> dict:
        """Answers directly using the LLM's own knowledge, no retrieval needed."""
        return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}

    def response_node(state: State) -> dict:
        """Generates the final answer, personalized using the student's programme."""
        query = state["messages"][-1].content
        programme = state.get("programme", "Unknown")
        context = state["retrieved_context"]

        if context == "NO_RETRIEVAL_NEEDED":
            prompt = (
                f"You are a friendly college assistant talking to a {programme} student. "
                f"Answer this question using your own general knowledge:\n\n{query}"
            )
        else:
            prompt = (
                f"You are a college assistant helping a {programme} student. "
                f"Use the following context from the official college documents to answer "
                f"the question accurately. If the context mentions specific figures for "
                f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {query}\n\n"
                f"Give a clear, friendly, and precise answer."
            )

        response = llm.invoke(prompt)
        return {"messages": [("ai", response.content.strip())]}

    # router func
    def route_query(state: State):
        if state["query_type"] == "academic":
            return "academic_rag"          # typo fixed (was "academicc_rag")
        elif state["query_type"] == "fee":
            return "fee_rag"
        else:
            return "general"

    # building graph
    graph = StateGraph(State)

    graph.add_node("classifier", classifier_node)
    graph.add_node("academic_rag", academic_rag_node)
    graph.add_node("fee_rag", fee_rag_node)
    graph.add_node("general", general_node)
    graph.add_node("response", response_node)

    # edges
    graph.add_edge(START, "classifier")
    graph.add_conditional_edges("classifier", route_query)
    graph.add_edge("academic_rag", "response")
    graph.add_edge("fee_rag", "response")
    graph.add_edge("general", "response")
    graph.add_edge("response", END)

    return graph.compile()


# =====================================================================
# UI
# =====================================================================
ROUTES = {
    "academic": {"label": "Academics", "icon": "📘", "hue": 210},
    "fee":      {"label": "Fees",      "icon": "💳", "hue": 150},
    "general":  {"label": "General",   "icon": "💬", "hue": 280},
}
DEFAULT_HUE = 190

SUGGESTIONS = [
    "What is the minimum attendance required?",
    "What are the tuition fees for my programme?",
    "How does the grading system work?",
    "Is there a late fee penalty?",
]

ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("programme", "BCA")
ss.setdefault("hue", DEFAULT_HUE)

# ---------- dark theme (pure CSS, no config.toml needed) ----------
st.markdown("""
<style>
:root { color-scheme: dark; }
html { background: radial-gradient(1200px 800px at 20% 10%, #0f1b3d 0%, #070b18 55%, #04060d 100%) fixed !important; }
body, .stApp,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"],
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] { background: transparent !important; }

/* text colours for dark mode */
.stApp, .stApp p, .stApp li, .stApp label, .stApp span,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] { color: #e2e8f0; }
[data-testid="stCaptionContainer"] { color: #94a3b8 !important; }
[data-testid="stHeader"] * { color: #cbd5e1 !important; }

/* hide the zero-height iframe that injects the wallpaper */
[data-testid="stElementContainer"]:has(iframe[height="0"]) { position:absolute; height:0; overflow:hidden; }

.hero { text-align:center; padding: 1.2rem 0 0.4rem; }
.hero h1 {
  font-size: 2.6rem; font-weight: 800; letter-spacing: -0.02em; margin: 0;
  background: linear-gradient(90deg, #7dd3fc, #a78bfa, #34d399);
  -webkit-background-clip: text; background-clip: text; color: transparent !important;
}
.hero p { color: #94a3b8 !important; margin-top: .3rem; }

.glass {
  background: rgba(15, 23, 42, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 18px; padding: 0.9rem 1.1rem; color: #e2e8f0;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 8px 32px rgba(0,0,0,.35);
  margin-bottom: .8rem;
}
[data-testid="stChatMessage"] {
  background: rgba(15, 23, 42, 0.65) !important;
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 18px; padding: 0.9rem 1.1rem;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  box-shadow: 0 6px 24px rgba(0,0,0,.3);
  animation: pop .35s ease both;
}
@keyframes pop { from {opacity:0; transform: translateY(10px) scale(.98);} to {opacity:1; transform:none;} }

.badge {
  display:inline-block; font-size:.72rem; font-weight:600; letter-spacing:.04em;
  padding: .15rem .6rem; border-radius: 999px; margin-bottom:.4rem;
  border: 1px solid rgba(255,255,255,.18); color:#e2e8f0;
}
.badge.academic { background: rgba(56,130,246,.3); }
.badge.fee      { background: rgba(16,185,129,.3); }
.badge.general  { background: rgba(167,139,250,.3); }

div.stButton > button {
  width: 100%;
  background: rgba(30, 41, 59, 0.7); color:#cbd5e1;
  border: 1px solid rgba(148,163,184,.25); border-radius: 999px;
  transition: all .2s ease; font-size:.85rem;
}
div.stButton > button:hover {
  border-color:#7dd3fc; color:#fff; transform: translateY(-2px);
  box-shadow: 0 6px 18px rgba(125,211,252,.25);
}

/* chat input */
[data-testid="stChatInput"] { background: transparent !important; }
[data-testid="stChatInput"] > div {
  background: rgba(15, 23, 42, 0.85) !important;
  border: 1px solid rgba(148,163,184,.3) !important;
  border-radius: 16px !important;
}
[data-testid="stChatInput"] textarea { color:#e2e8f0 !important; background: transparent !important; }
[data-testid="stChatInput"] textarea::placeholder { color:#64748b !important; }

[data-testid="stSidebar"] { background: rgba(7, 11, 24, .85) !important; backdrop-filter: blur(14px); }
hr { border-color: rgba(148,163,184,.2) !important; }
</style>
""", unsafe_allow_html=True)


# ---------- neural network wallpaper ----------
def neural_background(hue: int, boost: float):
    """Injects a full-screen canvas into the parent page (once). On later calls
    it only updates hue/boost so the network reacts live."""
    components.html(f"""
<script>
(function() {{
  const P = window.parent;
  const target = {{ hue: {hue}, boost: {boost} }};
  if (P.__NN) {{ P.__NN.target = target; return; }}
  P.__NN = {{ target: target }};

  function nn() {{
    const W = window, D = document;
    const cv = D.createElement('canvas');
    cv.id = 'nn-bg';
    cv.style.cssText = 'position:fixed;top:0;left:0;width:100vw;height:100vh;z-index:-1;pointer-events:none;';
    D.body.prepend(cv);
    const ctx = cv.getContext('2d');
    let w, h;
    function resize() {{
      const dpr = Math.min(W.devicePixelRatio || 1, 2);
      w = W.innerWidth; h = W.innerHeight;
      cv.width = w * dpr; cv.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }}
    resize(); W.addEventListener('resize', resize);

    const mouse = {{ x: -9999, y: -9999 }};
    W.addEventListener('mousemove', e => {{ mouse.x = e.clientX; mouse.y = e.clientY; }});

    const N = Math.max(40, Math.min(110, Math.floor(w * h / 14000)));
    const nodes = Array.from({{length: N}}, () => ({{
      x: Math.random() * w, y: Math.random() * h,
      vx: (Math.random() - .5) * .5, vy: (Math.random() - .5) * .5,
      r: 1.4 + Math.random() * 2, ph: Math.random() * 6.28
    }}));
    const pulses = [];
    let hue = {hue}, boost = 0, t = 0;
    const LINK = 150, MLINK = 190;

    function frame() {{
      const tg = W.__NN.target;
      let dh = ((tg.hue - hue + 540) % 360) - 180;
      hue = (hue + dh * 0.04 + 360) % 360;
      boost += (tg.boost - boost) * 0.06;
      const speed = 1 + boost * 2.5;
      t += 0.02 * speed;

      ctx.clearRect(0, 0, w, h);

      for (const n of nodes) {{
        n.x += n.vx * speed; n.y += n.vy * speed;
        if (n.x < 0 || n.x > w) n.vx *= -1;
        if (n.y < 0 || n.y > h) n.vy *= -1;
        const dx = n.x - mouse.x, dy = n.y - mouse.y, d = Math.hypot(dx, dy);
        if (d < 120 && d > 0) {{ n.x += dx / d * 0.8; n.y += dy / d * 0.8; }}
      }}

      ctx.lineWidth = 1;
      for (let i = 0; i < N; i++) {{
        const a = nodes[i];
        for (let j = i + 1; j < N; j++) {{
          const b = nodes[j];
          const d = Math.hypot(a.x - b.x, a.y - b.y);
          if (d < LINK) {{
            const al = (1 - d / LINK) * 0.45;
            ctx.strokeStyle = `hsla(${{hue}},85%,65%,${{al}})`;
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
            if (pulses.length < 70 && Math.random() < 0.0007 * (1 + boost * 8))
              pulses.push({{ a, b, p: 0 }});
          }}
        }}
        const md = Math.hypot(a.x - mouse.x, a.y - mouse.y);
        if (md < MLINK) {{
          ctx.strokeStyle = `hsla(${{(hue + 40) % 360}},95%,70%,${{(1 - md / MLINK) * 0.6}})`;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(mouse.x, mouse.y); ctx.stroke();
        }}
      }}

      for (const n of nodes) {{
        const glow = 0.6 + 0.4 * Math.sin(t * 2 + n.ph);
        ctx.fillStyle = `hsla(${{hue}},90%,70%,${{0.5 + glow * 0.4}})`;
        ctx.shadowColor = `hsl(${{hue}},90%,60%)`; ctx.shadowBlur = 10;
        ctx.beginPath(); ctx.arc(n.x, n.y, n.r * (1 + boost * 0.4), 0, 6.283); ctx.fill();
      }}
      ctx.shadowBlur = 0;

      for (let k = pulses.length - 1; k >= 0; k--) {{
        const s = pulses[k];
        s.p += 0.02 * speed;
        if (s.p >= 1) {{ pulses.splice(k, 1); continue; }}
        const x = s.a.x + (s.b.x - s.a.x) * s.p, y = s.a.y + (s.b.y - s.a.y) * s.p;
        ctx.fillStyle = `hsla(${{(hue + 60) % 360}},100%,85%,.95)`;
        ctx.shadowColor = `hsl(${{(hue + 60) % 360}},100%,70%)`; ctx.shadowBlur = 16;
        ctx.beginPath(); ctx.arc(x, y, 2.4, 0, 6.283); ctx.fill();
      }}
      ctx.shadowBlur = 0;
      W.requestAnimationFrame(frame);
    }}
    frame();
  }}

  const s = P.document.createElement('script');
  s.textContent = '(' + nn.toString() + ')()';
  P.document.body.appendChild(s);
}})();
</script>
""", height=0)


bg = st.empty()
with bg:
    neural_background(ss.hue, 0)

# load your LangGraph app (cached after first run)
graph_app = load_backend()


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### 🎓 Your profile")
    options = ["BCA", "BBA", "B.Com (H)"]
    ss.programme = st.radio("Programme", options, index=options.index(ss.programme))
    st.caption("Answers are personalised to your programme.")
    st.divider()
    counts = {k: sum(1 for m in ss.messages if m.get("route") == k) for k in ROUTES}
    st.markdown("**Questions by topic**")
    for k, v in ROUTES.items():
        st.write(f"{v['icon']} {v['label']}: {counts[k]}")
    st.divider()
    if st.button("🧹 Clear chat"):
        ss.messages = []
        ss.hue = DEFAULT_HUE
        st.rerun()


# ---------- header ----------
st.markdown(f"""
<div class="hero">
  <h1>Campus Assistant</h1>
  <p>Ask about academics, fees or anything else · Studying <b>{ss.programme}</b></p>
</div>
""", unsafe_allow_html=True)


# ---------- history ----------
def render_message(m):
    with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🤖"):
        if m.get("route"):
            r = ROUTES[m["route"]]
            st.markdown(f'<span class="badge {m["route"]}">{r["icon"]} {r["label"]}</span>',
                        unsafe_allow_html=True)
        st.markdown(m["content"])

for m in ss.messages:
    render_message(m)

if not ss.messages:
    st.markdown('<div class="glass">👋 Hi! Pick a question below or type your own.</div>',
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTIONS):
        if cols[i % 2].button(q, key=f"sg{i}"):
            ss.pending = q
            st.rerun()


# ---------- input ----------
prompt = st.chat_input("Ask about attendance, exams, fees...") or ss.pop("pending", None)

if prompt:
    user_msg = {"role": "user", "content": prompt}
    ss.messages.append(user_msg)
    render_message(user_msg)

    with bg:
        neural_background(ss.hue, 1)   # network speeds up while thinking

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            try:
                result = graph_app.invoke({
                    "programme": ss.programme,
                    "messages": [("human", prompt)],
                })
                answer = result["messages"][-1].content
                route = result.get("query_type", "general")
            except Exception as e:
                answer, route = f"⚠️ Something went wrong: `{e}`", "general"

    ss.hue = ROUTES[route]["hue"]
    ss.messages.append({"role": "assistant", "content": answer, "route": route})

    with bg:
        neural_background(ss.hue, 0)   # settle and shift colour to match the topic
    st.rerun()