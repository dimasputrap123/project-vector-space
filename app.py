"""
Streamlit Frontend — Sistem Rekomendasi Himpunan Mahasiswa (VSM Engine)

Entry point for the application.  Run with:
    streamlit run app.py

Implements the full UI/UX flow described in PRD §5 and wireframe §8:
    1. Input screen  — textarea with validation
    2. Results screen — ranked Hima cards with progress bars
    3. Detail modal   — formula breakdown inside expanders
"""

import json
import sys
from pathlib import Path

import streamlit as st

# Ensure the project root is on sys.path so `engine` imports resolve
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from engine.config import (
    DEFAULT_STOPWORDS_PATH,
    DEFAULT_HIMA_PATH,
    MIN_QUERY_LENGTH,
    load_stopwords_safe,
    load_hima_data,
)
from engine.preprocessing import is_valid_input
from engine.vsm import compute_ranking


# ============================================================================
# Constants
# ============================================================================

TEXTAREA_MAX_CHARS = 500


# ============================================================================
# Helpers
# ============================================================================

@st.cache_resource
def _load_resources():
    """Load stopwords and Hima data once (cached across reruns)."""
    stopwords = load_stopwords_safe(DEFAULT_STOPWORDS_PATH)
    hima_docs = load_hima_data(DEFAULT_HIMA_PATH)
    return stopwords, hima_docs


def _reset_to_input():
    """Clear results and return to the input screen."""
    st.session_state["page"] = "input"
    st.session_state.pop("query", None)
    st.session_state.pop("results", None)


def _render_header():
    """Render the branded header matching PRD wireframe §8 screen 1."""
    col_logo, col_title = st.columns([1, 4])
    with col_logo:
        st.markdown("🎓")
    with col_title:
        st.markdown("### KAMPUS WIJAYA ABADI")
        st.caption("Mata Kuliah: Aljabar Linear & Matriks")

    st.markdown("---")
    st.markdown(
        "<h4 style='text-align: center;'>"
        "SISTEM REKOMENDASI HIMPUNAN MAHASISWA<br>"
        "<small>(VECTOR SPACE MODEL ENGINE)</small>"
        "</h4>",
        unsafe_allow_html=True,
    )
    st.markdown("---")


# ============================================================================
# Input Screen
# ============================================================================

def _render_input_screen(stopwords, hima_docs):
    """
    Render the query input form (PRD FR-1, wireframe screen 1).

    On valid submission stores query + results in session state and
    advances to the results screen.
    """
    st.markdown(
        "Ceritakan minat, hobi, keahlian, atau fokus studi yang ingin Anda "
        "alami selama masa perkuliahan di kampus ini."
    )

    # ---- Textarea ----
    query = st.text_area(
        label=" ",
        placeholder=(
            "Contoh: Saya suka dengan pemrograman web, mendesain UI/UX "
            "di Figma, dan tertarik mempelajari manajemen basis data..."
        ),
        height=130,
        max_chars=TEXTAREA_MAX_CHARS,
        key="query_input",
    )

    # ---- Character counter + validation hint ----
    col_counter, col_hint = st.columns([1, 3])
    with col_counter:
        current_len = len(query)
        color = "gray" if current_len < MIN_QUERY_LENGTH else "green"
        st.markdown(
            f"<small style='color:{color};'>"
            f"Batasan: Min. {MIN_QUERY_LENGTH} Karakter &nbsp;&nbsp; "
            f"({current_len}/{TEXTAREA_MAX_CHARS})"
            f"</small>",
            unsafe_allow_html=True,
        )
    with col_hint:
        if current_len > 0 and current_len < MIN_QUERY_LENGTH:
            st.caption(f"⚠️ Butuh {MIN_QUERY_LENGTH - current_len} karakter lagi.")

    # ---- Submit button ----
    submitted = st.button("CARI HIMA", type="primary", use_container_width=True)

    if submitted:
        valid, err_msg = is_valid_input(query)
        if not valid:
            st.error(err_msg)
        else:
            with st.spinner("Menghitung rekomendasi..."):
                results = compute_ranking(query, hima_docs, stopwords)
            st.session_state["page"] = "results"
            st.session_state["query"] = query
            st.session_state["results"] = results
            st.rerun()


# ============================================================================
# Results Screen
# ============================================================================

def _render_results_screen():
    """
    Render ranked Hima cards with formula-breakdown expanders
    (PRD FR-4, wireframe screens 2 & 3).
    """
    results: list[dict] = st.session_state.get("results", [])

    # ---- Back button ----
    col_back, col_heading = st.columns([1, 5])
    with col_back:
        st.button("← KEMBALI", on_click=_reset_to_input, use_container_width=True)
    with col_heading:
        st.markdown("#### HASIL REKOMENDASI UNTUK ANDA:")

    st.markdown("---")

    # ---- Edge case: all-zero scores ----
    all_zero = all(r["score"] == 0.0 for r in results)
    if all_zero or not results:
        st.info(
            "Tidak ada Hima yang cocok dengan minat Anda saat ini. "
            "Coba ceritakan minat Anda dengan kata-kata yang berbeda "
            "dan lebih spesifik."
        )
        return

    # ---- Ranked cards ----
    for rank, r in enumerate(results, start=1):
        score_pct = r["score"] * 100
        bd = r["breakdown"]

        # Color-code the score bar
        if score_pct >= 60:
            bar_color = "green"
        elif score_pct >= 30:
            bar_color = "orange"
        else:
            bar_color = "red"

        # --- Card container ---
        with st.container(border=True):
            # Top row: rank badge + name + score
            col_rank, col_name, col_score = st.columns([0.5, 5, 2])
            with col_rank:
                st.markdown(f"<h2 style='text-align:center;'>#{rank}</h2>", unsafe_allow_html=True)
            with col_name:
                st.markdown(f"**{r['name']}**")
            with col_score:
                st.markdown(
                    f"<h3 style='text-align:right;'>Skor: {score_pct:.2f}%</h3>",
                    unsafe_allow_html=True,
                )

            # Short description
            st.caption(r["description"])

            # Progress bar
            st.progress(r["score"])

            # --- Detail expander: formula breakdown ---
            with st.expander("📐 Lihat Analisis Rumus", expanded=False):
                _render_breakdown(bd, r["name"])

    # ---- Legend ----
    st.markdown("---")
    st.caption(
        "🟢 ≥60% — Kecocokan tinggi &nbsp;|&nbsp; "
        "🟠 ≥30% — Kecocokan sedang &nbsp;|&nbsp; "
        "🔴 <30% — Kecocokan rendah"
    )


def _render_breakdown(bd: dict, hima_name: str):
    """
    Render the mathematical breakdown inside an expander.

    Matches the wireframe from PRD §8 screen 3:
      1. Intersecting vocabulary tokens
      2. Query vector Q and document vector D
      3. Dot product term-by-term
      4. Norm values
      5. Full formula substitution
      6. Final score
    """
    st.markdown(f"**Dokumen Pembanding:** *{hima_name}*")

    # ---- 1. Irisan Kosakata ----
    st.markdown("##### 1. Irisan Kosakata (Token yang cocok setelah Preprocessing)")
    if bd["vocab"]:
        st.code(f"V = {bd['vocab']}", language=None)
    else:
        st.caption("_(tidak ada token yang beririsan)_")

    # ---- 2. Vektor Q dan D ----
    st.markdown("##### 2. Vektor Query Mahasiswa (Q) & Vektor Dokumen Hima (D)")
    col_q, col_d = st.columns(2)
    with col_q:
        st.code(f"Q = {bd['vec_q']}", language=None)
    with col_d:
        st.code(f"D = {bd['vec_d']}", language=None)

    # ---- 3. Dot Product term-by-term ----
    st.markdown("##### 3. Dot Product (Q · D)")
    if bd["vocab"]:
        terms = []
        for i in range(len(bd["vec_q"])):
            qi = bd["vec_q"][i]
            di = bd["vec_d"][i]
            terms.append(f"({qi}×{di})")
        dot_formula = " + ".join(terms)
        st.latex(
            r"Q \cdot D = " + dot_formula + r" = " + f"{bd['dot_product']:.1f}"
        )
    else:
        st.latex(r"Q \cdot D = 0")

    # ---- 4. Norm values ----
    st.markdown("##### 4. Panjang Vektor (Norma)")
    col_normq, col_normd = st.columns(2)
    with col_normq:
        st.latex(r"\|Q\| = " + f"{bd['norm_q']:.4f}")
    with col_normd:
        st.latex(r"\|D\| = " + f"{bd['norm_d']:.4f}")

    # ---- 5. Full formula substitution ----
    st.markdown("##### 5. Substitusi Nilai ke Rumus Cosine Similarity")
    st.latex(
        r"\text{Sim}(Q, D) = "
        r"\frac{Q \cdot D}{\|Q\| \times \|D\|} = "
        r"\frac{" + f"{bd['dot_product']:.1f}" + r"}"
        r"{" + f"{bd['norm_q']:.4f}" + r" \times " + f"{bd['norm_d']:.4f}" + r"}"
    )

    # ---- 6. Final score ----
    st.markdown("##### 6. Nilai Akhir Kemiripan")
    score_pct = bd["cosine"] * 100
    st.markdown(
        f"<h2 style='text-align:center; color:#1f77b4;'>"
        f"{score_pct:.2f}%"
        f"</h2>",
        unsafe_allow_html=True,
    )


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    # --- Page config (must be first Streamlit command) ---
    st.set_page_config(
        page_title="Sistem Rekomendasi Hima — VSM Engine",
        page_icon="🎓",
        layout="wide",
    )

    # --- Load external data (cached) ---
    try:
        stopwords, hima_docs = _load_resources()
    except FileNotFoundError as e:
        st.error(
            f"❌ Gagal memuat data yang diperlukan:\n\n`{e}`\n\n"
            "Pastikan file `data/hima.json` dan `data/stopwords_id.txt` "
            "tersedia di direktori proyek."
        )
        st.stop()
    except ValueError as e:
        st.error(
            f"❌ Data file rusak atau kosong:\n\n`{e}`\n\n"
            "Periksa kembali file di direktori `data/`."
        )
        st.stop()
    except Exception as e:
        st.error(f"❌ Terjadi kesalahan tak terduga saat memuat data: {e}")
        st.stop()

    # --- Initialize session state ---
    if "page" not in st.session_state:
        st.session_state["page"] = "input"

    # --- Render header (always visible) ---
    _render_header()

    # --- Route to the correct screen ---
    if st.session_state["page"] == "input":
        _render_input_screen(stopwords, hima_docs)
    elif st.session_state["page"] == "results":
        _render_results_screen()


if __name__ == "__main__":
    main()
