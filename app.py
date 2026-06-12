"""Streamlit app for predicting mental health risk from social media text."""
from __future__ import annotations

import contextlib
import json
import html
import re
import pickle

from io import BytesIO

from pathlib import Path
from typing import Any, Iterator
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from textblob import TextBlob

from preprocess import preprocess_text

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"

THEME = {
    "bg_start": "#0a0e27",
    "bg_end": "#1a1a2e",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "accent_purple": "#8b5cf6",
    "accent_blue": "#3b82f6",
    "low_risk": "#22c55e",
    "moderate_risk": "#eab308",
    "high_risk": "#ef4444",
    "glass_border": "rgba(255, 255, 255, 0.12)",
    "glass_bg": "rgba(255, 255, 255, 0.06)",
}

RISK_COLORS = {
    "low_risk": THEME["low_risk"],
    "moderate_risk": THEME["moderate_risk"],
    "high_risk": THEME["high_risk"],
}

CHART_PALETTE = ["#8b5cf6", "#3b82f6", "#22c55e", "#eab308"]

NON_KEYWORD_TERMS = {
    "day",
    "today",
    "tomorrow",
    "yesterday",
    "week",
    "month",
    "year",
    "time",
    "thing",
    "things",
    "stuff",
}


st.set_page_config(
    page_title="Mental Health Risk Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_global_styles() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {{
            --bg-start: {THEME["bg_start"]};
            --bg-end: {THEME["bg_end"]};
            --text: {THEME["text"]};
            --muted: {THEME["muted"]};
            --purple: {THEME["accent_purple"]};
            --blue: {THEME["accent_blue"]};
            --glass-bg: {THEME["glass_bg"]};
            --glass-border: {THEME["glass_border"]};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}

        .stApp {{
            background:
                radial-gradient(ellipse at 15% 0%, rgba(139, 92, 246, 0.18) 0%, transparent 50%),
                radial-gradient(ellipse at 85% 10%, rgba(59, 130, 246, 0.14) 0%, transparent 45%),
                radial-gradient(ellipse at 50% 100%, rgba(139, 92, 246, 0.08) 0%, transparent 40%),
                linear-gradient(160deg, var(--bg-start) 0%, var(--bg-end) 55%, #12122a 100%);
            color: var(--text);
        }}

        #MainMenu, footer, header {{
            visibility: hidden;
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }}

        h1, h2, h3, h4, h5, h6, p, label, span, .stMarkdown {{
            color: var(--text);
            font-family: 'Inter', sans-serif !important;
        }}

        .stCaption, small {{
            color: var(--muted) !important;
        }}

        /* ── Animated gradient header ── */
        @keyframes gradientShift {{
            0%   {{ background-position: 0% 50%; }}
            50%  {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}
        @keyframes shimmer {{
            0%   {{ opacity: 0.4; transform: translateX(-100%); }}
            50%  {{ opacity: 0.8; }}
            100% {{ opacity: 0.4; transform: translateX(100%); }}
        }}
        @keyframes fadeSlideUp {{
            from {{ opacity: 0; transform: translateY(24px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes glowPulse {{
            0%, 100% {{ opacity: 0.6; }}
            50%      {{ opacity: 1; }}
        }}
        @keyframes typingCursor {{
            0%, 100% {{ border-right-color: rgba(255,255,255,0.15); }}
            50% {{ border-right-color: rgba(255,255,255,0.95); }}
        }}

        .soft-card {{
            background:
                linear-gradient(135deg, rgba(255,255,255,0.10), rgba(255,255,255,0.035)),
                radial-gradient(circle at 10% 0%, rgba(139, 92, 246, 0.16), transparent 45%),
                radial-gradient(circle at 90% 10%, rgba(59, 130, 246, 0.12), transparent 45%);
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 24px;
            padding: 22px;
            box-shadow:
                0 18px 48px rgba(0,0,0,0.28),
                inset 0 1px 0 rgba(255,255,255,0.08);
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        }}
        .soft-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(196, 181, 253, 0.35);
            box-shadow:
                0 22px 56px rgba(0,0,0,0.34),
                0 0 28px rgba(139, 92, 246, 0.12),
                inset 0 1px 0 rgba(255,255,255,0.1);
        }}
        .gradient-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            border-radius: 999px;
            padding: 0.45rem 0.8rem;
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.32), rgba(59, 130, 246, 0.24));
            border: 1px solid rgba(196, 181, 253, 0.35);
            color: #ffffff;
            font-weight: 800;
            font-size: 0.86rem;
            box-shadow: 0 10px 24px rgba(99, 102, 241, 0.22);
        }}
        .typing-line {{
            display: inline-block;
            max-width: 100%;
            padding: 0.75rem 0.9rem;
            border-radius: 14px;
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.1);
            line-height: 1.55;
            animation: fadeSlideUp 0.45s ease-out forwards, typingCursor 1.1s step-end infinite;
            border-right: 2px solid rgba(255,255,255,0.45);
        }}
        .typing-line.success {{
            background: rgba(34, 197, 94, 0.10);
            border-color: rgba(34, 197, 94, 0.24);
            color: #bbf7d0;
        }}
        .typing-line.warning {{
            background: rgba(234, 179, 8, 0.10);
            border-color: rgba(234, 179, 8, 0.24);
            color: #fde68a;
        }}
        .typing-line.error {{
            background: rgba(239, 68, 68, 0.10);
            border-color: rgba(239, 68, 68, 0.24);
            color: #fecaca;
        }}
        /* Removed keyword explanation CSS to avoid hover/stacking artifacts */



        .hero-card {{
            position: relative;
            overflow: hidden;
            border-radius: 24px;
            padding: 36px 40px;
            margin-bottom: 1.75rem;
            background: linear-gradient(
                -45deg,
                #0a0e27, #1a1a2e, #4c1d95, #6d28d9, #2563eb, #1a1a2e
            );
            background-size: 400% 400%;
            animation: gradientShift 10s ease infinite;
            border: 1px solid rgba(255, 255, 255, 0.14);
            box-shadow:
                0 24px 64px rgba(0, 0, 0, 0.45),
                0 0 0 1px rgba(139, 92, 246, 0.12) inset;
        }}
        .hero-card::before {{
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background: linear-gradient(90deg, transparent, rgba(255,255,255,0.06), transparent);
            animation: shimmer 6s ease-in-out infinite;
            pointer-events: none;
        }}
        .hero-card h1 {{
            font-size: 2rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.03em;
            margin-bottom: 0.5rem !important;
            background: linear-gradient(135deg, #ffffff 0%, #c4b5fd 50%, #93c5fd 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        .hero-badge {{
            background: rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 16px;
            padding: 14px 20px;
            min-width: 200px;
        }}
        .hero-badge-label {{
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: rgba(255,255,255,0.65);
            font-weight: 600;
        }}
        .hero-badge-value {{
            font-size: 1.05rem;
            font-weight: 700;
            margin-top: 0.3rem;
            color: #fff;
        }}
        .hero-subtitle {{
            color: rgba(255,255,255,0.78) !important;
            font-size: 1.05rem;
            line-height: 1.6;
            max-width: 720px;
        }}

        /* ── Glassmorphism cards ── */
        .glass-card, .metric-card, .subtle-panel, .keyword-box {{
            background: var(--glass-bg);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid var(--glass-border);
            border-radius: 20px;
            padding: 22px 24px;
            box-shadow:
                0 8px 32px rgba(0, 0, 0, 0.28),
                0 0 0 1px rgba(255, 255, 255, 0.04) inset;
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }}
        .glass-card:hover, .metric-card:hover {{
            border-color: rgba(139, 92, 246, 0.28);
            box-shadow:
                0 12px 40px rgba(0, 0, 0, 0.35),
                0 0 24px rgba(139, 92, 246, 0.08);
        }}

        /* Streamlit bordered containers (replaces broken open/close div wrappers) */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: var(--glass-bg);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid var(--glass-border) !important;
            border-radius: 20px !important;
            padding: 1.1rem 1.35rem;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.28);
        }}

        .prediction-accent {{
            height: 4px;
            border-radius: 4px;
            margin: 1.25rem 0 0.75rem;
            animation: fadeSlideUp 0.5s ease-out forwards;
        }}
        .prediction-accent.low_risk {{
            background: linear-gradient(90deg, transparent, #22c55e, transparent);
            box-shadow: 0 0 28px rgba(34, 197, 94, 0.45);
        }}
        .prediction-accent.moderate_risk {{
            background: linear-gradient(90deg, transparent, #eab308, transparent);
            box-shadow: 0 0 28px rgba(234, 179, 8, 0.45);
        }}
        .prediction-accent.high_risk {{
            background: linear-gradient(90deg, transparent, #ef4444, transparent);
            box-shadow: 0 0 28px rgba(239, 68, 68, 0.45);
        }}

        .stat-label {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--muted);
            font-weight: 600;
        }}
        .stat-value {{
            font-size: 1.6rem;
            font-weight: 800;
            margin: 0.4rem 0 0.2rem;
            background: linear-gradient(135deg, #fff 0%, #c4b5fd 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        .stat-caption {{
            font-size: 0.85rem;
            color: var(--muted);
        }}

        .result-animate-delay {{
            animation: fadeSlideUp 0.7s ease-out 0.15s forwards;
            opacity: 0;
        }}
        .section-title {{
            color: var(--text);
            font-size: 1.25rem;
            font-weight: 700;
            margin: 0 0 0.35rem;
        }}
        .section-caption {{
            color: var(--muted);
            font-size: 0.88rem;
            margin: 0 0 1rem;
        }}

        /* ── Keyword chips ── */
        .keyword-list {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 0.6rem;
        }}
        .keyword-chip {{
            display: inline-flex;
            align-items: center;
            padding: 0.45rem 0.85rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
            border: 1px solid transparent;
        }}
        .keyword-chip.low_risk {{
            background: rgba(34, 197, 94, 0.15);
            border-color: rgba(34, 197, 94, 0.35);
            color: #86efac;
        }}
        .keyword-chip.moderate_risk {{
            background: rgba(234, 179, 8, 0.15);
            border-color: rgba(234, 179, 8, 0.35);
            color: #fde047;
        }}
        .keyword-chip.high_risk {{
            background: rgba(239, 68, 68, 0.15);
            border-color: rgba(239, 68, 68, 0.35);
            color: #fca5a5;
        }}

        .highlighted-input {{
            line-height: 1.9;
            font-size: 1rem;
            color: var(--text);
            white-space: pre-wrap;
            word-wrap: break-word;
        }}
        .highlighted-input .low_risk {{
            background: rgba(34, 197, 94, 0.25);
            color: #86efac;
            border-radius: 0.35rem;
            padding: 0.1rem 0.3rem;
            font-weight: 700;
        }}
        .highlighted-input .moderate_risk {{
            background: rgba(234, 179, 8, 0.25);
            color: #fde047;
            border-radius: 0.35rem;
            padding: 0.1rem 0.3rem;
            font-weight: 700;
        }}
        .highlighted-input .high_risk {{
            background: rgba(239, 68, 68, 0.25);
            color: #fca5a5;
            border-radius: 0.35rem;
            padding: 0.1rem 0.3rem;
            font-weight: 700;
        }}

        .batch-upload-card {{
            background: rgba(255, 255, 255, 0.04);
            border: 1px dashed rgba(139, 92, 246, 0.4);
            border-radius: 18px;
            padding: 20px;
            margin-bottom: 0.5rem;
        }}
        .batch-upload-title {{
            font-weight: 700;
            color: var(--text);
            margin-bottom: 0.25rem;
        }}
        .batch-upload-desc {{
            color: var(--muted);
            font-size: 0.9rem;
        }}

        .workflow-step {{
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 18px;
            height: 100%;
        }}
        .workflow-step-num {{
            display: inline-block;
            background: linear-gradient(135deg, var(--purple), var(--blue));
            color: white;
            font-weight: 700;
            font-size: 0.75rem;
            padding: 4px 10px;
            border-radius: 999px;
            margin-bottom: 0.6rem;
        }}

        /* ── Sidebar ── */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0d1129 0%, #141428 100%) !important;
            border-right: 1px solid rgba(139, 92, 246, 0.2);
            box-shadow: 4px 0 32px rgba(0, 0, 0, 0.3);
        }}
        section[data-testid="stSidebar"] > div {{
            background: transparent !important;
        }}
        .sidebar-brand {{
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(139, 92, 246, 0.3);
            border-radius: 18px;
            padding: 20px;
            margin-bottom: 1.25rem;
            box-shadow:
                0 0 24px rgba(139, 92, 246, 0.12),
                inset 0 0 20px rgba(139, 92, 246, 0.04);
        }}
        .sidebar-brand h2 {{
            font-size: 1.1rem !important;
            font-weight: 700 !important;
            margin: 0 !important;
            color: #fff !important;
        }}
        .sidebar-brand p {{
            font-size: 0.82rem;
            color: var(--muted) !important;
            margin: 0.4rem 0 0 !important;
        }}
        .sidebar-label-pill {{
            display: inline-block;
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 0.8rem;
            font-weight: 600;
            margin: 4px 0;
        }}
        .pill-low {{ background: rgba(34,197,94,0.15); color: #86efac; border: 1px solid rgba(34,197,94,0.3); }}
        .pill-mod  {{ background: rgba(234,179,8,0.15); color: #fde047; border: 1px solid rgba(234,179,8,0.3); }}
        .pill-high {{ background: rgba(239,68,68,0.15); color: #fca5a5; border: 1px solid rgba(239,68,68,0.3); }}

        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {{
            color: var(--text) !important;
        }}

        /* ── Buttons ── */
        .stButton > button {{
            border-radius: 12px !important;
            border: 1px solid rgba(139, 92, 246, 0.35) !important;
            background: rgba(255, 255, 255, 0.06) !important;
            color: var(--text) !important;
            font-weight: 600 !important;
            font-family: 'Inter', sans-serif !important;
            padding: 0.55rem 1.2rem !important;
            transition: all 0.22s ease !important;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2) !important;
        }}
        .stButton > button:hover {{
            background: rgba(139, 92, 246, 0.18) !important;
            border-color: rgba(139, 92, 246, 0.55) !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 24px rgba(139, 92, 246, 0.25) !important;
        }}
        div[data-testid="stButton"] button[kind="primary"],
        div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {{
            background: linear-gradient(135deg, #7c3aed 0%, #6366f1 50%, #3b82f6 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
            box-shadow: 0 6px 24px rgba(99, 102, 241, 0.4) !important;
        }}
        div[data-testid="stButton"] button[kind="primary"]:hover,
        div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {{
            background: linear-gradient(135deg, #6d28d9 0%, #4f46e5 50%, #2563eb 100%) !important;
            transform: translateY(-2px) scale(1.01) !important;
            box-shadow: 0 10px 32px rgba(99, 102, 241, 0.5) !important;
        }}

        /* ── Download buttons ── */
        a[data-testid="stDownloadButton"],
        div[data-testid="stDownloadButton"] a,
        a.stDownloadButton,
        button[data-testid="stDownloadButton"],
        div[data-testid="stDownloadButton"] button,
        a[data-testid="stDownloadButton"]:visited {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            width: 100% !important;
            min-height: 42px !important;
            border-radius: 12px !important;
            border: 1px solid rgba(139, 92, 246, 0.45) !important;
            background: linear-gradient(135deg, #7c3aed 0%, #6366f1 50%, #3b82f6 100%) !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            font-family: 'Inter', sans-serif !important;
            text-decoration: none !important;
            box-shadow: 0 6px 24px rgba(99, 102, 241, 0.45) !important;
            transition: all 0.22s ease !important;
        }}
        a[data-testid="stDownloadButton"] *,
        div[data-testid="stDownloadButton"] a *,
        a.stDownloadButton *,
        button[data-testid="stDownloadButton"] *,
        div[data-testid="stDownloadButton"] button * {{
            color: #ffffff !important;
            background: transparent !important;
        }}
        a[data-testid="stDownloadButton"]:hover,
        div[data-testid="stDownloadButton"] a:hover,
        a.stDownloadButton:hover,
        button[data-testid="stDownloadButton"]:hover,
        div[data-testid="stDownloadButton"] button:hover {{
            background: linear-gradient(135deg, #6d28d9 0%, #4f46e5 50%, #2563eb 100%) !important;
            border-color: rgba(196, 181, 253, 0.8) !important;
            color: #ffffff !important;
            transform: translateY(-2px) scale(1.01) !important;
            box-shadow: 0 10px 32px rgba(99, 102, 241, 0.6) !important;
        }}

        /* ── Tabs ── */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: rgba(255,255,255,0.04);
            border-radius: 14px;
            padding: 6px;
            border: 1px solid rgba(255,255,255,0.08);
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 10px;
            color: var(--muted) !important;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
            padding: 10px 20px;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(135deg, rgba(124,58,237,0.35), rgba(59,130,246,0.35)) !important;
            color: #fff !important;
            border: 1px solid rgba(139, 92, 246, 0.4);
        }}

        /* ── Inputs ── */
        .stTextArea textarea, .stTextInput input {{
            background: linear-gradient(135deg, rgba(10, 14, 39, 0.85) 0%, rgba(13, 17, 23, 0.9) 100%) !important;
            backdrop-filter: blur(12px) !important;
            -webkit-backdrop-filter: blur(12px) !important;
            border: 1px solid transparent !important;
            border-image: linear-gradient(135deg, rgba(139, 92, 246, 0.3), rgba(59, 130, 246, 0.25)) 1 !important;
            border-radius: 12px !important;
            color: #ffffff !important;
            font-family: 'Inter', sans-serif !important;
            font-size: 0.95rem !important;
            padding: 14px 16px !important;
            box-shadow: 
                0 4px 16px rgba(0, 0, 0, 0.3),
                inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
            transition: all 0.3s ease !important;
        }}
        .stTextArea textarea::placeholder, .stTextInput input::placeholder {{
            color: #8892a4 !important;
            opacity: 0.7 !important;
        }}
        .stTextArea textarea:focus, .stTextInput input:focus {{
            outline: none !important;
            border: 1px solid rgba(139, 92, 246, 0.6) !important;
            box-shadow: 
                0 0 0 3px rgba(139, 92, 246, 0.2),
                0 0 24px rgba(139, 92, 246, 0.3),
                0 0 48px rgba(59, 130, 246, 0.15),
                inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
            background: linear-gradient(135deg, rgba(10, 14, 39, 0.95) 0%, rgba(13, 17, 23, 0.98) 100%) !important;
        }}
        .stTextArea textarea:hover, .stTextInput input:hover {{
            border: 1px solid rgba(139, 92, 246, 0.4) !important;
            box-shadow: 
                0 6px 20px rgba(0, 0, 0, 0.35),
                0 0 16px rgba(139, 92, 246, 0.15),
                inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
        }}

        /* ── Metrics ── */
        [data-testid="stMetric"] {{
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            padding: 14px 16px;
        }}
        [data-testid="stMetricLabel"] {{
            color: var(--muted) !important;
            font-size: 0.82rem !important;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--text) !important;
            font-weight: 700 !important;
        }}

        /* ── Alerts ── */
        .stAlert {{
            border-radius: 14px !important;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1) !important;
        }}
        div[data-testid="stNotificationContentSuccess"] {{
            background: rgba(34, 197, 94, 0.12) !important;
            color: #86efac !important;
        }}
        div[data-testid="stNotificationContentWarning"] {{
            background: rgba(234, 179, 8, 0.12) !important;
            color: #fde047 !important;
        }}
        div[data-testid="stNotificationContentInfo"] {{
            background: rgba(59, 130, 246, 0.12) !important;
            color: #93c5fd !important;
        }}

        /* ── Dataframes ── */
        [data-testid="stDataFrame"] {{
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.08);
        }}

        /* ── Divider ── */
        hr {{
            border-color: rgba(255,255,255,0.08) !important;
            margin: 2rem 0 !important;
        }}

        /* ── File uploader ── */
        [data-testid="stFileUploader"] {{
            background: rgba(255,255,255,0.03);
            border-radius: 14px;
            padding: 8px;
        }}

        .disclaimer {{
            text-align: center;
            color: var(--muted);
            font-size: 0.82rem;
            padding: 1rem;
            border-top: 1px solid rgba(255,255,255,0.06);
            margin-top: 2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


render_global_styles()


@contextlib.contextmanager
def glass_panel() -> Iterator[None]:
    """Wrap Streamlit widgets in a bordered container (avoids empty HTML div boxes)."""
    with st.container(border=True):
        yield


def apply_dark_chart_theme(figure: go.Figure, height: int | None = None) -> go.Figure:
    layout_kwargs: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(255,255,255,0.03)",
        "font": {"family": "Inter, sans-serif", "color": THEME["text"], "size": 13},
        "title_font": {"color": "#f8fafc", "size": 16, "family": "Inter, sans-serif"},
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": THEME["muted"], "family": "Inter, sans-serif"},
            "bordercolor": "rgba(255,255,255,0.08)",
        },
        "margin": dict(l=20, r=20, t=55, b=20),
    }
    if height is not None:
        layout_kwargs["height"] = height
    figure.update_layout(**layout_kwargs)
    figure.update_xaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.06)",
        tickfont=dict(color=THEME["muted"]),
        title_font=dict(color=THEME["muted"]),
    )
    figure.update_yaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.06)",
        tickfont=dict(color=THEME["muted"]),
        title_font=dict(color=THEME["muted"]),
    )
    return figure


def load_artifact() -> dict[str, Any] | None:
    if not BEST_MODEL_PATH.exists():
        return None
    with BEST_MODEL_PATH.open("rb") as file_handle:
        return pickle.load(file_handle)


def load_metrics() -> dict[str, Any] | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def normalize_metrics_payload(metrics_payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not metrics_payload:
        return metrics_payload

    configured_dataset_path = Path(metrics_payload.get("dataset_path", ""))
    if configured_dataset_path.is_absolute() and not configured_dataset_path.exists():
        metrics_payload["dataset_path"] = "dataset/reddit_mental_health_demo.csv"

    return metrics_payload


def load_comparison_table() -> pd.DataFrame | None:
    if COMPARISON_PATH.exists():
        return pd.read_csv(COMPARISON_PATH)
    return None


def resolve_metrics_dataset_path(metrics_payload: dict[str, Any] | None) -> Path:
    configured_path = metrics_payload.get("dataset_path") if metrics_payload else None
    candidates: list[Path] = []

    if configured_path:
        configured = Path(configured_path)
        if configured.is_absolute() and configured.exists():
            return configured
        candidates.append(ROOT_DIR / configured)
        candidates.append(configured)

    candidates.append(ROOT_DIR / "dataset" / "reddit_mental_health_demo.csv")

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[-1]


def analyze_sentiment(text: str) -> dict[str, float]:
    """Analyze sentiment using TextBlob."""
    try:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity  # -1 to 1
        
        # Convert to positive/neutral/negative percentages
        if polarity > 0.1:
            positive = polarity * 100
            negative = 0
            neutral = 100 - positive
        elif polarity < -0.1:
            negative = abs(polarity) * 100
            positive = 0
            neutral = 100 - negative
        else:
            neutral = 100 - abs(polarity) * 100
            positive = max(0, polarity * 50)
            negative = max(0, -polarity * 50)
        
        return {
            "positive": positive,
            "neutral": neutral,
            "negative": negative,
            "polarity": polarity
        }
    except:
        return {"positive": 33.3, "neutral": 33.3, "negative": 33.3, "polarity": 0.0}


def build_sentiment_bar(sentiment: dict[str, float]) -> str:
    """Create HTML sentiment bar visualization."""
    pos = sentiment["positive"]
    neu = sentiment["neutral"]
    neg = sentiment["negative"]
    
    return f"""
    <div style="margin: 1rem 0;">
        <div style="font-size: 0.85rem; color: var(--muted); margin-bottom: 0.5rem; font-weight: 600;">
            SENTIMENT ANALYSIS
        </div>
        <div style="display: flex; height: 32px; border-radius: 8px; overflow: hidden; border: 1px solid rgba(255,255,255,0.1);">
            <div style="width: {pos}%; background: linear-gradient(135deg, #22c55e, #16a34a); display: flex; align-items: center; justify-content: center; color: white; font-size: 0.75rem; font-weight: 700;">
                {pos:.0f}%
            </div>
            <div style="width: {neu}%; background: linear-gradient(135deg, #94a3b8, #64748b); display: flex; align-items: center; justify-content: center; color: white; font-size: 0.75rem; font-weight: 700;">
                {neu:.0f}%
            </div>
            <div style="width: {neg}%; background: linear-gradient(135deg, #ef4444, #dc2626); display: flex; align-items: center; justify-content: center; color: white; font-size: 0.75rem; font-weight: 700;">
                {neg:.0f}%
            </div>
        </div>
        <div style="display: flex; justify-content: space-between; margin-top: 0.4rem; font-size: 0.75rem; color: var(--muted);">
            <span>✓ Positive</span>
            <span>○ Neutral</span>
            <span>✗ Negative</span>
        </div>
    </div>
    """


def build_risk_timeline_chart(history: list[dict]) -> go.Figure:
    """Build risk timeline chart from prediction history."""
    if not history:
        return None
    
    # Convert risk levels to numeric scores
    risk_map = {"low_risk": 1, "moderate_risk": 2, "high_risk": 3}
    
    df = pd.DataFrame(history)
    df["risk_score"] = df["predicted_class"].map(risk_map)
    df["index"] = range(len(df), 0, -1)  # Reverse order (newest first)
    
    fig = go.Figure()
    
    # Add line
    fig.add_trace(go.Scatter(
        x=df["index"],
        y=df["risk_score"],
        mode="lines+markers",
        line=dict(color=THEME["accent_purple"], width=3),
        marker=dict(
            size=12,
            color=df["predicted_class"].map(RISK_COLORS),
            line=dict(color="white", width=2)
        ),
        hovertemplate="<b>Prediction %{x}</b><br>Risk: %{text}<br><extra></extra>",
        text=df["predicted_class"].str.replace("_", " ").str.title()
    ))
    
    fig.update_layout(
        title="Risk Level Timeline (Session History)",
        xaxis_title="Prediction Number (Most Recent →)",
        yaxis=dict(
            tickmode="array",
            tickvals=[1, 2, 3],
            ticktext=["Low Risk", "Moderate Risk", "High Risk"],
            range=[0.5, 3.5]
        ),
        height=280
    )
    
    return apply_dark_chart_theme(fig, height=280)


def generate_share_text(predicted_class: str, confidence: float) -> str:
    """Generate shareable summary text (without sensitive info)."""
    risk_display = predicted_class.replace("_", " ").title()
    
    share_text = f"""🧠 Mental Health Risk Analysis Result

Risk Level: {risk_display}
Confidence: {confidence:.0%}

Analyzed using AI-powered text classification with TF-IDF and ensemble models.

⚠️ This is an educational tool, not a medical diagnosis.
For professional support, please consult a mental health professional.

#MentalHealth #AI #MachineLearning"""
    
    return share_text


def create_copy_button_html(text_to_copy: str, button_id: str) -> str:
    """Create a copy-to-clipboard button with JavaScript."""
    escaped_text = text_to_copy.replace('"', '\\"').replace('\n', '\\n')
    
    return f"""
    <button onclick="copyToClipboard{button_id}()" style="
        background: linear-gradient(135deg, #7c3aed 0%, #6366f1 50%, #3b82f6 100%);
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        padding: 0.55rem 1.2rem;
        font-weight: 600;
        font-family: 'Inter', sans-serif;
        cursor: pointer;
        box-shadow: 0 6px 24px rgba(99, 102, 241, 0.4);
        transition: all 0.22s ease;
        width: 100%;
    " onmouseover="this.style.transform='translateY(-2px) scale(1.01)'; this.style.boxShadow='0 10px 32px rgba(99, 102, 241, 0.5)';" 
       onmouseout="this.style.transform=''; this.style.boxShadow='0 6px 24px rgba(99, 102, 241, 0.4)';">
        📋 Copy Result to Clipboard
    </button>
    <div id="copy-status-{button_id}" style="margin-top: 0.5rem; font-size: 0.85rem; color: #22c55e; text-align: center; min-height: 20px;"></div>
    <script>
    function copyToClipboard{button_id}() {{
        const text = "{escaped_text}";
        navigator.clipboard.writeText(text).then(function() {{
            document.getElementById('copy-status-{button_id}').innerHTML = '✓ Copied to clipboard!';
            setTimeout(function() {{
                document.getElementById('copy-status-{button_id}').innerHTML = '';
            }}, 2000);
        }}, function(err) {{
            document.getElementById('copy-status-{button_id}').innerHTML = '✗ Failed to copy';
        }});
    }}
    </script>
    """


def build_prediction_report_html(report_payload: dict[str, Any]) -> str:
    """Build a styled HTML prediction report."""
    predicted_class = str(report_payload.get("predicted_class", "unknown"))
    confidence = float(report_payload.get("confidence", 0))
    risk_display = predicted_class.replace("_", " ").title()
    risk_class = predicted_class if predicted_class in RISK_COLORS else "moderate_risk"
    risk_color = RISK_COLORS.get(risk_class, THEME["accent_purple"])
    risk_text_color = "#ffffff"
    keyword_terms = report_payload.get("top_keywords", []) or []
    probabilities = report_payload.get("probabilities", []) or []

    def keyword_chip_html(terms: list[dict[str, Any]]) -> str:
        if not terms:
            return "<span class='muted'>No strong terms detected.</span>"
        return "<div class='keyword-list'>" + "".join(
            f"<span class='keyword-chip {risk_class}'>{html.escape(str(item.get('term', '')))}</span>"
            for item in terms
        ) + "</div>"

    keyword_html = keyword_chip_html(keyword_terms)

    probability_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(row.get('label', '')))}</td>"
        f"<td>{float(row.get('probability', 0)):.2%}</td>"
        "</tr>"
        for row in probabilities
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Prediction Report - {html.escape(risk_display)}</title>
    <style>
        body {{
            margin: 0;
            font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: linear-gradient(160deg, #0a0e27 0%, #1a1a2e 60%, #12122a 100%);
            color: #f1f5f9;
        }}
        .container {{
            max-width: 920px;
            margin: 40px auto;
            padding: 32px;
            border-radius: 24px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.14);
            box-shadow: 0 24px 64px rgba(0, 0, 0, 0.35);
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            gap: 24px;
            align-items: flex-start;
            margin-bottom: 28px;
        }}
        h1 {{
            margin: 0 0 8px;
            font-size: 32px;
            letter-spacing: -0.03em;
        }}
        .subtitle {{
            margin: 0;
            color: #94a3b8;
            line-height: 1.6;
        }}
        .badge {{
            min-width: 180px;
            text-align: center;
            border-radius: 18px;
            padding: 18px 20px;
            background: {risk_color};
            color: {risk_text_color};
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
        }}
        .badge-label {{
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            opacity: 0.78;
            font-weight: 700;
        }}
        .badge-value {{
            margin-top: 8px;
            font-size: 24px;
            font-weight: 800;
        }}
        .section {{
            margin-top: 24px;
            padding: 22px;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.045);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}
        .section h2 {{
            margin: 0 0 14px;
            font-size: 18px;
            color: #c4b5fd;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px;
        }}
        .metric {{
            padding: 16px;
            border-radius: 14px;
            background: rgba(15, 23, 42, 0.55);
        }}
        .metric-label {{
            color: #94a3b8;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
        }}
        .metric-value {{
            margin-top: 8px;
            font-size: 22px;
            font-weight: 800;
        }}
        .text-box {{
            white-space: pre-wrap;
            line-height: 1.7;
            padding: 16px;
            border-radius: 14px;
            background: rgba(15, 23, 42, 0.55);
            color: #e2e8f0;
        }}
        .muted {{
            color: #94a3b8;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            overflow: hidden;
            border-radius: 14px;
        }}
        th, td {{
            padding: 12px 14px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            text-align: left;
        }}
        th {{
            color: #94a3b8;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }}
        .keyword-list {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .keyword-chip {{
            display: inline-flex;
            align-items: center;
            padding: 8px 12px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 700;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.12);
            color: #f8fafc;
        }}
        .keyword-explanation {{
            margin-top: 1rem;
            padding: 18px;
            border-radius: 18px;
            background: rgba(255,255,255,0.055);
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .keyword-explanation strong {{
            color: #c4b5fd;
        }}
        .disclaimer {{
            margin-top: 28px;
            padding: 16px;
            border-radius: 14px;
            color: #cbd5e1;
            background: rgba(234, 179, 8, 0.1);
            border: 1px solid rgba(234, 179, 8, 0.25);
            line-height: 1.6;
        }}
        @media (max-width: 720px) {{
            .container {{
                margin: 16px;
                padding: 20px;
            }}
            .header, .grid {{
                display: block;
            }}
            .badge {{
                margin-top: 18px;
            }}
        }}
    </style>
</head>
<body>
    <main class="container">
        <div class="header">
            <div>
                <h1>Mental Health Risk Prediction Report</h1>
                <p class="subtitle">Generated by the Mental Health Risk Detector. This report is for educational demonstration only.</p>
            </div>
            <div class="badge">
                <div class="badge-label">Predicted risk</div>
                <div class="badge-value">{html.escape(risk_display)}</div>
            </div>
        </div>

        <div class="grid">
            <div class="metric">
                <div class="metric-label">Confidence</div>
                <div class="metric-value">{confidence:.2%}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Model</div>
                <div class="metric-value">{html.escape(str(report_payload.get('model', 'N/A')))}</div>
            </div>
        </div>

        <section class="section">
            <h2>Input Text</h2>
            <div class="text-box">{html.escape(str(report_payload.get('input_text', '')))}</div>
        </section>

        <section class="section">
            <h2>Processed Text Used for Prediction</h2>
            <div class="text-box">{html.escape(str(report_payload.get('processed_text', '')))}</div>
        </section>

        <section class="section">
            <h2>Keyword Highlights</h2>
            {keyword_html}
        </section>

        <section class="section">
            <h2>Class Probability Breakdown</h2>
            <table>
                <thead>
                    <tr>
                        <th>Class</th>
                        <th>Probability</th>
                    </tr>
                </thead>
                <tbody>
                    {probability_rows}
                </tbody>
            </table>
        </section>

        <section class="section">
            <h2>Report Details</h2>
            <div class="grid">
                <div class="metric">
                    <div class="metric-label">Generated At</div>
                    <div class="metric-value" style="font-size: 16px;">{html.escape(str(report_payload.get('timestamp', 'N/A')))}</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Label Order</div>
                    <div class="metric-value" style="font-size: 16px;">{html.escape(', '.join(map(str, report_payload.get('label_order', []))))}</div>
                </div>
            </div>
        </section>

        <div class="disclaimer">
            Disclaimer: This tool is for educational and research demonstration only. It is not a medical diagnosis, clinical screening tool, or substitute for professional mental health support.
        </div>
    </main>
</body>
</html>"""


def build_prediction_report_pdf(report_payload: dict[str, Any]) -> bytes:
    """Build a printable PDF prediction report."""
    predicted_class = str(report_payload.get("predicted_class", "unknown"))
    confidence = float(report_payload.get("confidence", 0))
    risk_display = predicted_class.replace("_", " ").title()
    risk_class = predicted_class if predicted_class in RISK_COLORS else "moderate_risk"
    risk_color = colors.HexColor(RISK_COLORS.get(risk_class, THEME["accent_purple"]))
    keyword_terms = report_payload.get("top_keywords", []) or []
    keyword_explanation = report_payload.get("keyword_explanation", {}) or {}
    probabilities = report_payload.get("probabilities", []) or []
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=8,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=18,
    )
    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#4c1d95"),
        spaceBefore=14,
        spaceAfter=8,
    )
    normal_style = ParagraphStyle(
        "ReportNormal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    small_style = ParagraphStyle(
        "ReportSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#475569"),
    )

    def paragraph(text: str, style: ParagraphStyle = normal_style) -> Paragraph:
        safe_text = html.escape(str(text)).replace("\n", "<br/>")
        return Paragraph(safe_text, style)

    story = [
        Paragraph("Mental Health Risk Prediction Report", title_style),
        Paragraph("Generated by the Mental Health Risk Detector. This report is for educational demonstration only.", subtitle_style),
    ]

    header_table = Table(
        [
            [
                Paragraph(f"<b>Predicted Risk</b><br/>{html.escape(risk_display)}", normal_style),
                Paragraph(f"<b>Confidence</b><br/>{confidence:.2%}", normal_style),
                Paragraph(f"<b>Model</b><br/>{html.escape(str(report_payload.get('model', 'N/A')))}", normal_style),
            ]
        ],
        colWidths=[2.1 * inch, 1.7 * inch, 2.8 * inch],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#c4b5fd")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.extend([header_table, Spacer(1, 16)])

    story.append(Paragraph("Input Text", heading_style))
    story.append(Paragraph(str(report_payload.get("input_text", "")), normal_style))

    story.append(Paragraph("Processed Text Used for Prediction", heading_style))
    story.append(Paragraph(str(report_payload.get("processed_text", "")), normal_style))

    story.append(Paragraph("Keyword Explanation", heading_style))
    increased_terms = keyword_explanation.get("increased_terms", []) or keyword_terms
    reduced_terms = keyword_explanation.get("reduced_terms", [])
    if increased_terms:
        story.append(Paragraph(f"Words supporting this prediction: {', '.join(str(item.get('term', '')) for item in increased_terms)}", normal_style))
    else:
        story.append(Paragraph("No strong supporting keyword terms were detected.", small_style))
    if reduced_terms:
        story.append(Paragraph(f"Words pushing against this prediction: {', '.join(str(item.get('term', '')) for item in reduced_terms)}", normal_style))
    else:
        story.append(Paragraph("No strong opposing keyword terms were detected.", small_style))

    story.append(Paragraph("Class Probability Breakdown", heading_style))
    probability_table_data = [["Class", "Probability"]]
    for row in probabilities:
        probability_table_data.append([str(row.get("label", "")), f"{float(row.get('probability', 0)):.2%}"])
    probability_table = Table(probability_table_data, colWidths=[4.6 * inch, 1.8 * inch])
    probability_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6d28d9")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(probability_table)

    story.append(Paragraph("Report Details", heading_style))
    details_table = Table(
        [
            ["Generated At", str(report_payload.get("timestamp", "N/A"))],
            ["Label Order", ", ".join(map(str, report_payload.get("label_order", [])))],
        ],
        colWidths=[1.7 * inch, 4.9 * inch],
    )
    details_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend([details_table, Spacer(1, 12)])

    story.append(
        Paragraph(
            "Disclaimer: This tool is for educational and research demonstration only. It is not a medical diagnosis, clinical screening tool, or substitute for professional mental health support.",
            small_style,
        )
    )

    doc.build(story)
    return buffer.getvalue()


artifact = load_artifact()
metrics = normalize_metrics_payload(load_metrics())
comparison_table = load_comparison_table()

if "user_text" not in st.session_state:
    st.session_state.user_text = ""
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "risk_timeline_data" not in st.session_state:
    st.session_state.risk_timeline_data = []

example_inputs = {
    "Low risk": "I slept well, finished my tasks, and felt calm after spending time with family.",
    "Moderate risk": "I have been stressed and overthinking every little mistake this week.",
    "High risk": "I feel hopeless and cannot stop thinking about hurting myself.",
}


def set_text_from_example(example_name: str) -> None:
    st.session_state.user_text = example_inputs[example_name]


def clear_text() -> None:
    st.session_state.user_text = ""


def clear_history() -> None:
    st.session_state.prediction_history = []


def add_prediction_to_history(text: str, predicted_class: str, confidence: float) -> None:
    history_entry = {
        "text": text.replace("\n", " ").strip()[:50],
        "predicted_class": predicted_class,
        "confidence": f"{confidence:.2%}",
        "time": datetime.now().strftime("%H:%M:%S"),
    }
    st.session_state.prediction_history = [history_entry, *st.session_state.prediction_history[:4]]


def render_history_section() -> None:
    with glass_panel():
        history_column_1, history_column_2 = st.columns([0.78, 0.22])
        with history_column_1:
            st.subheader("Session History")
            st.caption("Last 5 predictions from this browser session.")
        with history_column_2:
            st.button("Clear history", width="stretch", on_click=clear_history)

        if st.session_state.prediction_history:
            history_frame = pd.DataFrame(st.session_state.prediction_history)
            st.dataframe(history_frame, width="stretch", hide_index=True)
        else:
            st.info("No predictions yet in this session.")


def render_session_analytics_section() -> None:
    history = st.session_state.prediction_history
    with glass_panel():
        st.subheader("Session Analytics")
        st.caption("Live summary of predictions made in this browser session.")

        if not history:
            st.info("Make a prediction to populate session analytics.")
            return

        history_frame = pd.DataFrame(history)
        counts = history_frame["predicted_class"].value_counts().reindex(["low_risk", "moderate_risk", "high_risk"], fill_value=0)
        total_predictions = int(counts.sum())

        analytics_column_1, analytics_column_2, analytics_column_3, analytics_column_4 = st.columns(4)
        with analytics_column_1:
            st.metric("Total predictions", total_predictions)
        with analytics_column_2:
            st.metric("Low risk", int(counts.get("low_risk", 0)))
        with analytics_column_3:
            st.metric("Moderate risk", int(counts.get("moderate_risk", 0)))
        with analytics_column_4:
            st.metric("High risk", int(counts.get("high_risk", 0)))

        distribution_frame = counts.reset_index()
        distribution_frame.columns = ["predicted_class", "count"]
        chart_column_1, chart_column_2 = st.columns([0.95, 1.05])
        with chart_column_1:
            st.plotly_chart(build_batch_distribution_chart(distribution_frame), use_container_width=True)
        with chart_column_2:
            st.plotly_chart(build_risk_timeline_chart(history), use_container_width=True)


def render_stat_card(title: str, value: str, caption: str) -> None:
    st.markdown(
        f"""
        <div class="glass-card metric-card">
            <div class="stat-label">{title}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_privacy_notice() -> None:
    st.info("Privacy: your text is processed locally in this session and is not stored.")


def render_typing_message(message: str, tone: str = "success") -> None:
    st.markdown(f'<div class="typing-line {tone}">{html.escape(message)}</div>', unsafe_allow_html=True)


def render_risk_meter(predicted_label: str, confidence: float) -> None:
    risk_map = {"low_risk": 1, "moderate_risk": 2, "high_risk": 3}
    risk_score = risk_map.get(predicted_label, 2)
    risk_width = int((risk_score / 3) * 100)
    risk_color = RISK_COLORS.get(predicted_label, THEME["accent_purple"])
    risk_display = predicted_label.replace("_", " ").title()

    st.caption("Risk meter")
    st.markdown(
        f"""
        <div style="height: 14px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; border: 1px solid rgba(255,255,255,0.08);">
            <div style="height: 100%; width: {risk_width}%; background: linear-gradient(90deg, {risk_color}, #ffffff); border-radius: 999px; transition: width 0.4s ease;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; margin-top: 0.45rem; color: var(--muted); font-size: 0.8rem;">
            <span>Low</span>
            <span>{risk_display} · {confidence:.0%} confidence</span>
            <span>High</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_safety_banner(predicted_label: str) -> None:
    if predicted_label == "high_risk":
        st.error(
            "High-risk language detected. If this text reflects current thoughts of self-harm or immediate danger, call emergency services now. India: 112 for emergency support, KIRAN mental health helpline 1800-599-0019. If outside India, use your local emergency number. Please share this with a trusted person or mental health professional. This tool is educational and is not a medical diagnosis."
        )
    elif predicted_label == "moderate_risk":
        st.warning(
            "Moderate-risk language detected. If distress continues, consider reaching out to a trusted person or mental health professional for support."
        )


def render_confidence_warning(confidence: float) -> None:
    if confidence < 0.60:
        st.error("Low confidence — please do not rely on this result. Re-check the input or seek professional support for important decisions.")


def build_probability_chart(probabilities: np.ndarray, labels: list[str], predicted_label: str) -> go.Figure:
    probability_frame = pd.DataFrame({"label": labels, "probability": probabilities})
    probability_frame["highlight"] = np.where(probability_frame["label"] == predicted_label, "Predicted", "Other")
    chart = px.bar(
        probability_frame,
        x="probability",
        y="label",
        orientation="h",
        color="highlight",
        color_discrete_map={"Predicted": THEME["accent_purple"], "Other": "rgba(148,163,184,0.35)"},
        text=probability_frame["probability"].map(lambda value: f"{value:.1%}"),
        title="Class Probability Breakdown",
    )
    chart.update_traces(
        textposition="outside",
        cliponaxis=False,
        marker_line_color="rgba(255,255,255,0.1)",
        marker_line_width=1,
    )
    chart.update_xaxes(range=[0, 1], tickformat=".0%")
    return apply_dark_chart_theme(chart, height=290)


def build_confidence_gauge(confidence: float, label: str) -> go.Figure:
    gauge_color = RISK_COLORS.get(label, THEME["accent_blue"])
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number={"suffix": "%", "font": {"size": 36, "color": THEME["text"], "family": "Inter"}},
            title={"text": f"Confidence ({confidence:.0%})", "font": {"size": 16, "color": THEME["muted"], "family": "Inter"}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickmode": "array",
                    "tickvals": [0, 20, 40, 60, 80, 100],
                    "ticktext": ["0%", "20%", "40%", "60%", "80%", "100%"],
                    "tickcolor": THEME["muted"],
                },
                "bar": {"color": gauge_color, "thickness": 0.75},
                "bgcolor": "rgba(255,255,255,0.04)",
                "bordercolor": "rgba(255,255,255,0.1)",
                "steps": [{"range": [0, 100], "color": "rgba(255,255,255,0.06)"}],
                "threshold": {
                    "line": {"color": gauge_color, "width": 3},
                    "thickness": 0.8,
                    "value": confidence * 100,
                },
            },
        )
    )
    return apply_dark_chart_theme(figure, height=300)


def build_batch_distribution_chart(distribution_frame: pd.DataFrame) -> go.Figure:
    chart = px.bar(
        distribution_frame,
        x="predicted_class",
        y="count",
        color="predicted_class",
        color_discrete_map=RISK_COLORS,
        title="Batch Prediction Distribution",
    )
    chart.update_traces(marker_line_color="rgba(255,255,255,0.1)", marker_line_width=1)
    chart.update_layout(showlegend=False)
    return apply_dark_chart_theme(chart, height=320)


def build_performance_chart(chart_data: pd.DataFrame) -> go.Figure:
    chart = px.bar(
        chart_data,
        x="model",
        y="score",
        color="metric",
        barmode="group",
        title="Accuracy, Precision, Recall, and F1 Score",
        color_discrete_sequence=CHART_PALETTE,
    )
    chart.update_layout(legend_title_text="Metric", yaxis_tickformat=".0%")
    chart.update_traces(marker_line_color="rgba(255,255,255,0.1)", marker_line_width=1)
    return apply_dark_chart_theme(chart, height=460)


def build_confusion_heatmap(confusion_matrix_data: np.ndarray, labels: list[str], model_name: str) -> go.Figure:
    figure = go.Figure(
        data=go.Heatmap(
            z=confusion_matrix_data,
            x=labels,
            y=labels,
            colorscale=[
                [0.0, "rgba(10,14,39,0.8)"],
                [0.3, "rgba(59,130,246,0.4)"],
                [0.6, "rgba(139,92,246,0.6)"],
                [1.0, "rgba(167,139,250,0.9)"],
            ],
            hovertemplate="Predicted=%{x}<br>Actual=%{y}<br>Count=%{z}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"Best Model: {model_name}",
        xaxis_title="Predicted label",
        yaxis_title="Actual label",
    )
    return apply_dark_chart_theme(figure, height=480)


def classify_risk_message(predicted_label: str) -> str:
    if predicted_label == "high_risk":
        return "High risk detected. This is not a medical diagnosis, but it indicates urgent language patterns that should be taken seriously."
    if predicted_label == "moderate_risk":
        return "Moderate risk detected. The text contains distress signals and may benefit from support, check-ins, or stress reduction."
    return "Low risk detected. The text appears comparatively stable and does not show strong distress markers."


def predict_batch_from_frame(dataframe: pd.DataFrame, progress_bar: Any | None = None) -> pd.DataFrame:
    if "text" not in dataframe.columns:
        raise ValueError('Uploaded CSV must contain a column named "text".')

    batch_frame = dataframe.copy()
    batch_frame["text"] = batch_frame["text"].fillna("").astype(str)
    batch_frame = batch_frame[batch_frame["text"].str.strip().astype(bool)].reset_index(drop=True)

    if batch_frame.empty:
        raise ValueError("No usable rows were found in the uploaded file.")

    chunk_size = 500
    results: list[pd.DataFrame] = []
    total_rows = len(batch_frame)

    for start_index in range(0, total_rows, chunk_size):
        end_index = min(start_index + chunk_size, total_rows)
        chunk = batch_frame.iloc[start_index:end_index].copy()
        processed_texts = chunk["text"].apply(preprocess_text)
        predicted_indices = model.predict(processed_texts.tolist())
        predicted_labels = label_encoder.inverse_transform(predicted_indices)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(processed_texts.tolist())
            confidence_scores = probabilities.max(axis=1)
        else:
            confidence_scores = np.ones(len(chunk), dtype=float)

        chunk_results = pd.DataFrame(
            {
                "text": chunk["text"],
                "predicted_class": predicted_labels,
                "confidence_score": confidence_scores,
            }
        )
        results.append(chunk_results)

        if progress_bar is not None:
            progress_fraction = end_index / total_rows
            progress_bar.progress(progress_fraction, text=f"Processing rows {end_index:,} of {total_rows:,}")

    return pd.concat(results, ignore_index=True)


def get_model_components() -> tuple[Any, Any] | tuple[None, None]:
    if artifact is None:
        return None, None
    pipeline = artifact["model"]
    if not hasattr(pipeline, "named_steps"):
        return None, None
    return pipeline.named_steps.get("tfidf"), pipeline.named_steps.get("model")


def extract_keyword_highlights(raw_text: str, predicted_label: str, top_n: int = 5) -> tuple[dict[str, list[dict[str, Any]]], str]:
    empty_explanation: dict[str, list[dict[str, Any]]] = {
        "terms": [],
        "increased_terms": [],
        "reduced_terms": [],
    }
    vectorizer, estimator = get_model_components()
    if vectorizer is None or estimator is None:
        escaped_text = html.escape(raw_text).replace("\n", "<br>")
        return empty_explanation, escaped_text

    processed_text = preprocess_text(raw_text)
    if not processed_text.strip():
        escaped_text = html.escape(raw_text).replace("\n", "<br>")
        return empty_explanation, escaped_text

    feature_names = np.array(vectorizer.get_feature_names_out())
    vector = vectorizer.transform([processed_text])
    active_indices = vector.nonzero()[1]
    if len(active_indices) == 0:
        escaped_text = html.escape(raw_text).replace("\n", "<br>")
        return empty_explanation, escaped_text

    predicted_encoded = int(label_encoder.transform([predicted_label])[0])
    class_index = 0
    if hasattr(estimator, "classes_") and predicted_encoded in list(estimator.classes_):
        class_index = int(np.where(estimator.classes_ == predicted_encoded)[0][0])

    if hasattr(estimator, "coef_"):
        class_weights = estimator.coef_[class_index]
        contributions = vector.toarray()[0] * class_weights
    elif hasattr(estimator, "feature_log_prob_"):
        class_log_prob = estimator.feature_log_prob_[class_index]
        other_class_means = np.mean(np.delete(estimator.feature_log_prob_, class_index, axis=0), axis=0)
        contributions = vector.toarray()[0] * (class_log_prob - other_class_means)
    else:
        contributions = vector.toarray()[0]

    scored_terms = [
        {"term": str(feature_names[index]), "score": float(contributions[index])}
        for index in active_indices
        if str(feature_names[index]).lower() not in NON_KEYWORD_TERMS
    ]
    scored_terms.sort(key=lambda item: item["score"], reverse=True)

    increased_terms = [
        {"term": item["term"], "score": round(item["score"], 4)}
        for item in scored_terms
        if item["score"] > 0
    ][:top_n]
    reduced_terms = [
        {"term": item["term"], "score": round(abs(item["score"]), 4)}
        for item in scored_terms
        if item["score"] < 0
    ][:top_n]

    highlight_terms = increased_terms if increased_terms else reduced_terms
    color_class = predicted_label if predicted_label in {"low_risk", "moderate_risk", "high_risk"} else "moderate_risk"
    highlight_matches: list[tuple[int, int, dict[str, Any]]] = []
    for item in sorted(highlight_terms, key=lambda value: len(value["term"]), reverse=True):
        for match in re.finditer(rf"\b{re.escape(item['term'])}\b", raw_text, re.IGNORECASE):
            start, end = match.span()
            if not any(start < existing_end and end > existing_start for existing_start, existing_end, _ in highlight_matches):
                highlight_matches.append((start, end, item))

    highlighted_parts: list[str] = []
    last_index = 0
    for start, end, item in sorted(highlight_matches):
        highlighted_parts.append(html.escape(raw_text[last_index:start]))
        highlighted_parts.append(f'<span class="{color_class}">{html.escape(raw_text[start:end])}</span>')
        last_index = end
    highlighted_parts.append(html.escape(raw_text[last_index:]))
    highlighted_text = "".join(highlighted_parts).replace("\n", "<br>")
    return {
        "terms": highlight_terms,
        "increased_terms": increased_terms,
        "reduced_terms": reduced_terms,
    }, highlighted_text


# ── Hero header ──
st.markdown(
    """
    <div class="hero-card">
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:20px; position:relative; z-index:1;">
            <div>
                <h1>Mental Health Risk Detector</h1>
                <p class="hero-subtitle">AI-powered analysis of social media text. Classify distress signals with confidence scores, keyword insights, and real-time probability breakdowns.</p>
            </div>
            <div class="hero-badge">
                <div class="hero-badge-label">Powered by ML</div>
                <div class="hero-badge-value">TF-IDF + Ensemble Classifiers</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if artifact is None:
    st.error("No trained model was found. Run `python train.py --dataset <your_csv>` first to build the pickle artifact.")
    st.stop()

model_bundle = artifact
model = model_bundle["model"]
label_encoder = model_bundle["label_encoder"]
label_names = label_encoder.classes_.tolist()

# ── Sidebar ──
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <h2>🧠 Control Panel</h2>
        <p>Configure inputs and explore risk label definitions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown("Use sample inputs for a quick demo or paste your own post.")
selected_example = st.sidebar.radio("Try a sample", list(example_inputs.keys()), index=1)
if st.sidebar.button("Load sample into editor", width="stretch"):
    st.session_state.user_text = example_inputs[selected_example]

st.sidebar.markdown("---")
st.sidebar.markdown("**Label Guide**")
st.sidebar.markdown(
    """
    <div class="sidebar-label-pill pill-low">low_risk — stable, low distress</div><br>
    <div class="sidebar-label-pill pill-mod">moderate_risk — stress & anxiety signals</div><br>
    <div class="sidebar-label-pill pill-high">high_risk — urgent distress language</div>
    """,
    unsafe_allow_html=True,
)

if metrics:
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Dataset Snapshot**")
    dataset_path = resolve_metrics_dataset_path(metrics)
    if dataset_path.exists():
        st.sidebar.write(f"Rows: **{len(pd.read_csv(dataset_path))}**")
    else:
        st.sidebar.write("Rows: **dataset file not bundled**")
    st.sidebar.write(f"Best model: **{metrics['best_model']}**")

stats_column_1, stats_column_2, stats_column_3 = st.columns(3)
with stats_column_1:
    render_stat_card("Best Model", model_bundle["model_name"], "Loaded from models/best_model.pkl")
with stats_column_2:
    render_stat_card("Risk Classes", str(len(label_names)), "low · moderate · high")
with stats_column_3:
    if metrics and metrics.get("models"):
        best_f1 = max(item["f1_score"] for item in metrics["models"])
        render_stat_card("Top F1 Score", f"{best_f1:.0%}", "Best test-set performance")
    else:
        render_stat_card("Top F1 Score", "N/A", "Train the model to populate metrics")

single_tab, batch_tab = st.tabs(["Single Prediction", "Batch Prediction"])

with single_tab:
    left_column, right_column = st.columns([1.05, 0.95], gap="large")

    with left_column:
        with glass_panel():
            st.subheader("Analyze Text")
            st.caption("Preprocessing from training is applied automatically before prediction.")
            render_privacy_notice()
            user_text = st.text_area(
                "Paste a social media post, comment, or message:",
                height=220,
                placeholder="Example: I have been feeling overwhelmed and isolated lately...",
                key="user_text",
                label_visibility="collapsed",
            )
            action_column_1, action_column_2 = st.columns(2)
            with action_column_1:
                predict_clicked = st.button("Predict risk class", type="primary", width="stretch")
            with action_column_2:
                st.button("Clear text", width="stretch", on_click=clear_text)

            example_column_1, example_column_2, example_column_3 = st.columns(3)
            with example_column_1:
                st.button("Low-risk example", width="stretch", on_click=set_text_from_example, args=("Low risk",))
            with example_column_2:
                st.button("Moderate example", width="stretch", on_click=set_text_from_example, args=("Moderate risk",))
            with example_column_3:
                st.button("High-risk example", width="stretch", on_click=set_text_from_example, args=("High risk",))

    with right_column:
        with glass_panel():
            st.subheader("Model Summary")
            st.markdown(
                f"""
                | | |
                |---|---|
                | **Algorithm** | {model_bundle['model_name']} |
                | **Text column** | `{model_bundle['text_column']}` |
                | **Label column** | `{model_bundle['label_column']}` |
                | **Pipeline** | TF-IDF → Classifier |
                """
            )
            st.caption("Steps: " + ", ".join(model_bundle["preprocessing_steps"]))

    if predict_clicked:
        if not user_text.strip():
            st.warning("Please enter some text before predicting.")
        else:
            processed_text = preprocess_text(user_text)
            prediction_index = model.predict([processed_text])[0]
            prediction_label = label_encoder.inverse_transform([prediction_index])[0]

            # Probability/certainty handling
            # - Some estimators may not expose predict_proba.
            # - In that case, provide a uniform distribution and a confidence derived from decision function if available.
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([processed_text])[0]
                confidence = float(np.max(probabilities))
            else:
                probabilities = np.ones(len(label_names), dtype=float) / len(label_names)
                confidence = 0.5
                # Attempt a better confidence estimate if the underlying model supports it.
                if hasattr(model, "decision_function"):
                    try:
                        scores = model.decision_function([processed_text])
                        scores = np.asarray(scores)
                        if scores.ndim == 1:
                            # Binary case: map to probability-like confidence.
                            confidence = float(1.0 / (1.0 + np.exp(-scores[0])))
                        else:
                            # Multiclass: use margin between top-1 and top-2 normalized via softmax.
                            ex = np.exp(scores - np.max(scores))
                            probs_like = ex / np.sum(ex)
                            confidence = float(np.max(probs_like))
                    except Exception:
                        confidence = 0.5


            risk_message = classify_risk_message(prediction_label)
            keyword_explanation, highlighted_input = extract_keyword_highlights(user_text, prediction_label)
            keyword_terms = keyword_explanation["terms"]
            top_probability_frame = pd.DataFrame({"label": label_names, "probability": probabilities})
            top_probability_frame = top_probability_frame.sort_values("probability", ascending=False)

            report_payload = {
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "predicted_class": prediction_label,
                "confidence": round(confidence, 4),
                "model": model_bundle["model_name"],
                "input_text": user_text,
                "processed_text": processed_text,
                "label_order": label_names,
                "top_keywords": keyword_terms,
                "keyword_explanation": keyword_explanation,
                "probabilities": top_probability_frame.to_dict(orient="records"),
            }
            add_prediction_to_history(user_text, prediction_label, confidence)

            risk_display = prediction_label.replace("_", " ").title()
            glow_class = prediction_label if prediction_label in RISK_COLORS else "moderate_risk"

            st.markdown(f'<div class="prediction-accent {glow_class}"></div>', unsafe_allow_html=True)
            with glass_panel():
                result_column_1, result_column_2 = st.columns([0.95, 1.05], gap="large")
                with result_column_1:
                    st.subheader("Prediction Result")
                    st.markdown(f'<div class="gradient-badge">Risk: {html.escape(risk_display)}</div>', unsafe_allow_html=True)
                    st.metric("Confidence score", f"{confidence:.2%}")
                    render_risk_meter(prediction_label, confidence)
                    render_typing_message(risk_message, tone="success" if prediction_label != "high_risk" else "error")
                    render_safety_banner(prediction_label)
                    render_confidence_warning(confidence)
                    report_html = build_prediction_report_html(report_payload)
                    report_pdf = build_prediction_report_pdf(report_payload)
                    download_column_1, download_column_2 = st.columns(2)
                    with download_column_1:
                        st.download_button(
                            "Download HTML report",
                            data=report_html,
                            file_name="prediction_report.html",
                            mime="text/html",
                            width="stretch",
                        )
                    with download_column_2:
                        st.download_button(
                            "Download PDF report",
                            data=report_pdf,
                            file_name="prediction_report.pdf",
                            mime="application/pdf",
                            width="stretch",
                        )
                with result_column_2:
                    if hasattr(model, "predict_proba"):
                        st.plotly_chart(build_confidence_gauge(confidence, prediction_label), width="stretch")

            st.markdown(
                f"""
                <div class="keyword-box result-animate-delay">
                    <div class="section-title">Keyword Highlighter</div>
                    <div class="highlighted-input">{highlighted_input}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with glass_panel():
                st.subheader("Probability Breakdown")
                st.plotly_chart(
                    build_probability_chart(
                        np.asarray(top_probability_frame.sort_values("label")["probability"]),
                        label_names,
                        prediction_label,
                    ),
                    width="stretch",
                )

    render_history_section()
    render_session_analytics_section()

with batch_tab:
    with glass_panel():
        st.subheader("Batch Prediction")
        st.caption('Upload a CSV with a "text" column to score every row in one pass.')
        st.markdown(
            """
            <div class="batch-upload-card">
                <div class="batch-upload-title">Drop your CSV here</div>
                <div class="batch-upload-desc">Drag and drop or browse. File must include a <b>text</b> column.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"], label_visibility="collapsed")
        process_batch = st.button("Run batch prediction", type="primary")

        if uploaded_file is not None and process_batch:
            try:
                uploaded_frame = pd.read_csv(uploaded_file)
                progress_bar = st.progress(0, text="Starting batch prediction...")
                batch_results = predict_batch_from_frame(uploaded_frame, progress_bar=progress_bar)
                progress_bar.empty()
                counts = batch_results["predicted_class"].value_counts().reindex(label_names, fill_value=0)

                st.markdown("#### Summary Stats")
                summary_column_1, summary_column_2, summary_column_3 = st.columns(3)
                with summary_column_1:
                    st.metric("low_risk detected", int(counts.get("low_risk", 0)))
                with summary_column_2:
                    st.metric("moderate_risk detected", int(counts.get("moderate_risk", 0)))
                with summary_column_3:
                    st.metric("high_risk detected", int(counts.get("high_risk", 0)))

                distribution_frame = counts.reset_index()
                distribution_frame.columns = ["predicted_class", "count"]
                st.plotly_chart(build_batch_distribution_chart(distribution_frame), width="stretch")

                display_frame = batch_results.copy()
                display_frame["confidence_score"] = display_frame["confidence_score"].map(lambda value: f"{value:.2%}")
                st.markdown("#### Results")
                st.dataframe(display_frame, width="stretch", hide_index=True)

                csv_data = batch_results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download results as CSV",
                    data=csv_data,
                    file_name="batch_prediction_results.csv",
                    mime="text/csv",
                    width="stretch",
                )
            except Exception as error:
                st.error(f"Batch prediction failed: {error}")
        elif uploaded_file is None:
            st.info('Upload a CSV file with a "text" column, then click "Run batch prediction".')

st.subheader("How It Works")
workflow_column_1, workflow_column_2, workflow_column_3 = st.columns(3)
with workflow_column_1:
    st.markdown(
        """
        <div class="workflow-step">
            <span class="workflow-step-num">Step 01</span>
            <h4 style="margin:0 0 0.5rem;">Clean Text</h4>
            <p style="color:#94a3b8; margin:0; font-size:0.9rem;">Lowercasing, punctuation removal, stopword filtering, tokenization, and lemmatization.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with workflow_column_2:
    st.markdown(
        """
        <div class="workflow-step">
            <span class="workflow-step-num">Step 02</span>
            <h4 style="margin:0 0 0.5rem;">Vectorize</h4>
            <p style="color:#94a3b8; margin:0; font-size:0.9rem;">TF-IDF converts cleaned text into weighted numerical features for the classifiers.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with workflow_column_3:
    st.markdown(
        """
        <div class="workflow-step">
            <span class="workflow-step-num">Step 03</span>
            <h4 style="margin:0 0 0.5rem;">Classify</h4>
            <p style="color:#94a3b8; margin:0; font-size:0.9rem;">The trained model predicts the most likely risk class with a confidence score.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

performance_column, confusion_column = st.columns([1.1, 0.9], gap="large")

with performance_column:
    with glass_panel():
        st.subheader("Model Performance")
        if comparison_table is not None and not comparison_table.empty:
            leaderboard = comparison_table.sort_values("f1_score", ascending=False).reset_index(drop=True)
            st.dataframe(
                leaderboard.assign(
                    accuracy=lambda frame: frame["accuracy"].map(lambda value: f"{value:.0%}"),
                    precision=lambda frame: frame["precision"].map(lambda value: f"{value:.0%}"),
                    recall=lambda frame: frame["recall"].map(lambda value: f"{value:.0%}"),
                    f1_score=lambda frame: frame["f1_score"].map(lambda value: f"{value:.0%}"),
                ),
                width="stretch",
                hide_index=True,
            )
            chart_data = comparison_table.melt(
                id_vars="model",
                value_vars=["accuracy", "precision", "recall", "f1_score"],
                var_name="metric",
                value_name="score",
            )
            st.plotly_chart(build_performance_chart(chart_data), width="stretch")
        else:
            st.info("Train the models to generate the comparison chart.")

with confusion_column:
    with glass_panel():
        st.subheader("Confusion Matrix")
        if metrics and metrics.get("models"):
            best_model = max(metrics["models"], key=lambda item: item["f1_score"])
            confusion_matrix_data = np.array(best_model["confusion_matrix"])
            labels = metrics.get("labels", [])
            st.plotly_chart(
                build_confusion_heatmap(confusion_matrix_data, labels, best_model["name"]),
                width="stretch",
            )
        else:
            st.info("Confusion matrix will appear after training.")

if metrics:
    with glass_panel():
        st.subheader("Stored Evaluation Metrics")
        metrics_frame = pd.DataFrame(metrics["models"])
        display_frame = metrics_frame[["name", "accuracy", "precision", "recall", "f1_score"]].rename(columns={"name": "model"})
        st.dataframe(display_frame, width="stretch", hide_index=True)

st.markdown(
    '<p class="disclaimer">This tool is for educational demonstration only and is not a substitute for professional mental health support or diagnosis.</p>',
    unsafe_allow_html=True,
)
