from __future__ import annotations

import html
from pathlib import Path
import sys

import streamlit as st

SERVICE_DIR = Path(__file__).resolve().parent
BASE_DIR = SERVICE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from analysis.normalizer import normalize_tech_list
from service.recommender_service import JobRecommenderService

BUNDLE_PATH = SERVICE_DIR / "artifacts" / "model_bundle.joblib"

st.set_page_config(
    page_title="소프트웨어학과 직무 적합도 & 보완 역량 분석 시스템",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 기술스택 카테고리 분류 규칙 (소문자 기준 매칭)
TECH_CATEGORIES: list[dict] = [
    {
        "id": "cat-blue",
        "title": "💻 프로그래밍 언어",
        "badge_bg": "#eff6ff",
        "badge_color": "#1d4ed8",
        "keywords": {
            "python", "java", "javascript", "typescript", "c", "c++", "c#",
            "go", "golang", "kotlin", "swift", "rust", "ruby", "php", "r",
            "scala", "dart", "sql", "shell", "bash", "objective-c", "perl", "matlab",
        },
    },
    {
        "id": "cat-rose",
        "title": "🎨 프론트엔드 · 모바일 · 게임",
        "badge_bg": "#fff1f2",
        "badge_color": "#be123c",
        "keywords": {
            "react", "vue", "vue.js", "vuejs", "angular", "next.js", "nextjs",
            "nuxt", "nuxt.js", "svelte", "html", "css", "html/css", "sass", "scss",
            "tailwind", "tailwindcss", "tailwind css", "jquery", "redux", "webpack",
            "vite", "flutter", "react native", "android", "ios", "swiftui", "jetpack",
            "unity", "unreal", "unreal engine", "three.js", "webgl", "figma",
        },
    },
    {
        "id": "cat-violet",
        "title": "⚙️ 백엔드 · 프레임워크 · API",
        "badge_bg": "#f5f3ff",
        "badge_color": "#6d28d9",
        "keywords": {
            "spring", "spring boot", "springboot", "node.js", "nodejs", "express",
            "nestjs", "django", "fastapi", "flask", "jpa", "hibernate", "mybatis",
            "graphql", "rest", "rest api", "restful", "grpc", ".net", "asp.net",
            "laravel", "rails", "ruby on rails", "nginx", "apache", "kafka",
            "rabbitmq", "celery", "msa", "microservices", "socket.io",
        },
    },
    {
        "id": "cat-emerald",
        "title": "🤖 AI · 데이터 · 데이터베이스",
        "badge_bg": "#ecfdf5",
        "badge_color": "#047857",
        "keywords": {
            "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn", "pandas",
            "numpy", "opencv", "huggingface", "langchain", "llm", "rag", "spark",
            "apache spark", "hadoop", "airflow", "tableau", "power bi", "mysql",
            "postgresql", "postgres", "oracle", "mongodb", "redis", "mariadb",
            "mssql", "elasticsearch", "sqlite", "dynamodb", "bigquery", "snowflake",
            "cassandra", "dbt", "mlflow", "cuda", "ros", "ros2", "nosql", "rdbms",
        },
    },
    {
        "id": "cat-amber",
        "title": "☁️ 클라우드 · DevOps · 협업 도구",
        "badge_bg": "#fffbeb",
        "badge_color": "#b45309",
        "keywords": {
            "aws", "gcp", "azure", "docker", "kubernetes", "k8s", "jenkins",
            "github actions", "gitlab", "gitlab ci", "git", "github", "terraform",
            "ansible", "linux", "ubuntu", "prometheus", "grafana", "datadog",
            "ci/cd", "jira", "confluence", "notion", "slack", "postman", "swagger",
            "selenium", "cypress", "jest", "junit", "playwright", "appium",
            "sonarqube", "argocd", "helm", "devops", "network", "security",
        },
    },
]

OTHER_CATEGORY = {
    "id": "cat-cyan",
    "title": "🧩 기타 기술스택",
    "badge_bg": "#ecfeff",
    "badge_color": "#0e7490",
}

ROLE_ICONS: dict[str, str] = {
    "백엔드 개발자": "🖥️",
    "프론트엔드 개발자": "🎨",
    "풀스택 개발자": "⚡",
    "AI 개발자": "🤖",
    "데이터 엔지니어": "🗄️",
    "데이터 분석가": "📊",
    "모바일 앱 개발자": "📱",
    "임베디드 개발자": "🔌",
    "게임 개발자": "🎮",
    "QA 엔지니어": "🧪",
    "정보보안 전문가": "🛡️",
    "시스템 운영/기술지원 엔지니어": "☁️",
    "서비스 기획자(PM/PO)": "🧭",
}

st.markdown(
    """
    <style>
    /* Deploy, 우측 상단 점 세 개 메뉴, 헤더바, 사이드바, 푸터 숨김 */
    #MainMenu,
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stAppDeployButton"],
    .stDeployButton,
    [data-testid="collapsedControl"],
    section[data-testid="stSidebar"],
    footer {
        display: none !important;
        visibility: hidden !important;
    }

    /* 화이트 + 은은한 파스텔 배경 강제 고정 */
    :root {
        color-scheme: light !important;
    }
    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: linear-gradient(180deg, #f3f6ff 0%, #f8fafc 38%, #ffffff 100%) !important;
        color: #0f172a !important;
    }
    [data-testid="stMainBlockContainer"] {
        background: transparent !important;
        color: #0f172a !important;
        max-width: 1120px !important;
        padding-top: 1.8rem !important;
        padding-bottom: 3.5rem !important;
        margin: 0 auto !important;
    }

    /* 기본 텍스트 · 코드 · 구분선 */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp label {
        color: #0f172a !important;
    }
    [data-testid="stCaptionContainer"] p {
        color: #64748b !important;
    }
    .stApp code {
        background-color: #eef2ff !important;
        color: #4338ca !important;
        border: 1px solid #c7d2fe;
    }
    .stApp hr {
        border-color: #e2e8f0 !important;
    }

    /* 히어로 헤더: 다크 우주 테마 + 흰색 텍스트 */
    .hero-wrap {
        background:
            radial-gradient(1.5px 1.5px at 14% 28%, rgba(255, 255, 255, 0.85), transparent 60%),
            radial-gradient(1.5px 1.5px at 28% 72%, rgba(224, 231, 255, 0.7), transparent 60%),
            radial-gradient(2px 2px at 78% 24%, rgba(255, 255, 255, 0.8), transparent 60%),
            radial-gradient(1.5px 1.5px at 88% 66%, rgba(199, 210, 254, 0.75), transparent 60%),
            radial-gradient(1px 1px at 52% 18%, rgba(255, 255, 255, 0.65), transparent 60%),
            radial-gradient(1.5px 1.5px at 64% 80%, rgba(255, 255, 255, 0.55), transparent 60%),
            radial-gradient(circle at 18% 20%, rgba(99, 102, 241, 0.28) 0%, transparent 48%),
            radial-gradient(circle at 82% 80%, rgba(139, 92, 246, 0.24) 0%, transparent 50%),
            linear-gradient(135deg, #070b1a 0%, #0f172a 48%, #1a163a 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 22px;
        padding: 32px 32px;
        margin-bottom: 22px;
        box-shadow: 0 14px 34px rgba(15, 23, 42, 0.22);
        text-align: center;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 900;
        color: #ffffff !important;
        line-height: 1.28;
        margin-bottom: 10px;
        letter-spacing: -0.02em;
        text-shadow: 0 2px 14px rgba(129, 140, 248, 0.28);
    }
    .hero-sub {
        font-size: 0.96rem;
        color: rgba(255, 255, 255, 0.88) !important;
        max-width: 720px;
        margin: 0 auto;
        line-height: 1.55;
    }

    /* 화이트 카드 섹션 컨테이너 */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .card-scope),
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .card-scope) {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 20px !important;
        padding: 24px 26px 20px 26px !important;
        box-shadow: 0 6px 22px rgba(15, 23, 42, 0.04) !important;
        margin-bottom: 18px !important;
    }

    /* 스텝 타이틀 */
    .step-title-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 4px;
    }
    .step-num-1 {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 999px;
        background: linear-gradient(135deg, #2563eb 0%, #6366f1 100%);
        color: #ffffff !important;
        font-size: 0.88rem;
        font-weight: 800;
        box-shadow: 0 3px 8px rgba(37, 99, 235, 0.25);
    }
    .step-num-2 {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px;
        height: 28px;
        border-radius: 999px;
        background: linear-gradient(135deg, #7c3aed 0%, #ec4899 100%);
        color: #ffffff !important;
        font-size: 0.88rem;
        font-weight: 800;
        box-shadow: 0 3px 8px rgba(124, 58, 237, 0.25);
    }
    .step-heading {
        font-size: 1.18rem;
        font-weight: 800;
        color: #0f172a !important;
    }
    .step-count-pill {
        display: inline-block;
        background: #eef2ff;
        color: #4338ca !important;
        border: 1px solid #c7d2fe;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.8rem;
        font-weight: 700;
    }
    .step-sub {
        font-size: 0.9rem;
        color: #64748b !important;
        margin-bottom: 12px;
    }

    /* 카테고리 라벨 */
    .cat-header {
        display: inline-block;
        font-size: 0.84rem;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 999px;
        margin: 8px 0 8px 0;
    }

    /* 입력창 */
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"],
    .stApp input {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        border-color: #cbd5e1 !important;
        border-radius: 12px !important;
        -webkit-text-fill-color: #0f172a !important;
    }
    .stApp input::placeholder {
        color: #94a3b8 !important;
        -webkit-text-fill-color: #94a3b8 !important;
    }

    /* 알림창 */
    [data-testid="stAlert"] {
        background-color: #eff6ff !important;
        border: 1px solid #bfdbfe !important;
        color: #1e3a8a !important;
        border-radius: 14px !important;
    }

    /* 탭: 빨간색 포인트 적용 */
    [data-baseweb="tab-list"] {
        background-color: #fef2f2 !important;
        border: 1px solid #fecaca !important;
        border-radius: 14px !important;
        padding: 4px !important;
        gap: 6px !important;
        border-bottom: none !important;
    }
    [data-baseweb="tab"] {
        background-color: transparent !important;
        border-radius: 10px !important;
        padding: 8px 18px !important;
    }
    [data-baseweb="tab"] p {
        color: #7f1d1d !important;
        font-weight: 600 !important;
    }
    [data-baseweb="tab"]:hover p {
        color: #dc2626 !important;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%) !important;
        box-shadow: 0 3px 10px rgba(220, 38, 38, 0.25) !important;
    }
    [data-baseweb="tab"][aria-selected="true"] p {
        color: #ffffff !important;
        font-weight: 800 !important;
    }
    [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* 기본 버튼 스타일 */
    .stButton > button[kind="secondary"],
    .stButton > button[data-testid$="Button-secondary"] {
        background-color: #ffffff !important;
        color: #334155 !important;
        border: 1.5px solid #e2e8f0 !important;
        border-radius: 11px !important;
        font-weight: 600 !important;
        min-height: 40px !important;
        padding: 0.35rem 0.65rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="secondary"] p,
    .stButton > button[data-testid$="Button-secondary"] p {
        color: #334155 !important;
        font-size: 0.88rem !important;
    }
    .stButton > button[kind="secondary"]:hover,
    .stButton > button[data-testid$="Button-secondary"]:hover {
        background-color: #f8fafc !important;
        border-color: #94a3b8 !important;
        transform: translateY(-1px);
    }

    .stButton > button[kind="primary"],
    .stButton > button[data-testid$="Button-primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 11px !important;
        font-weight: 700 !important;
        min-height: 40px !important;
        padding: 0.35rem 0.65rem !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25) !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="primary"] p,
    .stButton > button[data-testid$="Button-primary"] p {
        color: #ffffff !important;
        font-size: 0.88rem !important;
    }
    .stButton > button:disabled {
        background: #e2e8f0 !important;
        border: 1px solid #cbd5e1 !important;
        color: #94a3b8 !important;
        box-shadow: none !important;
    }
    .stButton > button:disabled p {
        color: #94a3b8 !important;
    }

    /* 카테고리별 파스텔 컬러 버튼: BLUE (언어) */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-blue) button[kind="secondary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-blue) button[kind="secondary"] {
        background-color: #eff6ff !important;
        border-color: #bfdbfe !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-blue) button[kind="secondary"] p,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-blue) button[kind="secondary"] p {
        color: #1d4ed8 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-blue) button[kind="secondary"]:hover,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-blue) button[kind="secondary"]:hover {
        background-color: #dbeafe !important;
        border-color: #60a5fa !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-blue) button[kind="primary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-blue) button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3) !important;
    }

    /* 카테고리별 파스텔 컬러 버튼: ROSE (프론트/모바일/게임) */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-rose) button[kind="secondary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-rose) button[kind="secondary"] {
        background-color: #fff1f2 !important;
        border-color: #fecdd3 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-rose) button[kind="secondary"] p,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-rose) button[kind="secondary"] p {
        color: #be123c !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-rose) button[kind="secondary"]:hover,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-rose) button[kind="secondary"]:hover {
        background-color: #ffe4e6 !important;
        border-color: #fda4af !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-rose) button[kind="primary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-rose) button[kind="primary"] {
        background: linear-gradient(135deg, #f43f5e 0%, #e11d48 100%) !important;
        box-shadow: 0 4px 12px rgba(225, 29, 72, 0.28) !important;
    }

    /* 카테고리별 파스텔 컬러 버튼: VIOLET (백엔드) */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-violet) button[kind="secondary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-violet) button[kind="secondary"] {
        background-color: #f5f3ff !important;
        border-color: #ddd6fe !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-violet) button[kind="secondary"] p,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-violet) button[kind="secondary"] p {
        color: #6d28d9 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-violet) button[kind="secondary"]:hover,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-violet) button[kind="secondary"]:hover {
        background-color: #ede9fe !important;
        border-color: #a78bfa !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-violet) button[kind="primary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-violet) button[kind="primary"] {
        background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%) !important;
        box-shadow: 0 4px 12px rgba(124, 58, 237, 0.28) !important;
    }

    /* 카테고리별 파스텔 컬러 버튼: EMERALD (AI/데이터/DB) */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-emerald) button[kind="secondary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-emerald) button[kind="secondary"] {
        background-color: #ecfdf5 !important;
        border-color: #a7f3d0 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-emerald) button[kind="secondary"] p,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-emerald) button[kind="secondary"] p {
        color: #047857 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-emerald) button[kind="secondary"]:hover,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-emerald) button[kind="secondary"]:hover {
        background-color: #d1fae5 !important;
        border-color: #34d399 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-emerald) button[kind="primary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-emerald) button[kind="primary"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
        box-shadow: 0 4px 12px rgba(5, 150, 105, 0.28) !important;
    }

    /* 카테고리별 파스텔 컬러 버튼: AMBER (클라우드/DevOps/협업) */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-amber) button[kind="secondary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-amber) button[kind="secondary"] {
        background-color: #fffbeb !important;
        border-color: #fde68a !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-amber) button[kind="secondary"] p,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-amber) button[kind="secondary"] p {
        color: #b45309 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-amber) button[kind="secondary"]:hover,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-amber) button[kind="secondary"]:hover {
        background-color: #fef3c7 !important;
        border-color: #fbbf24 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-amber) button[kind="primary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-amber) button[kind="primary"] {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%) !important;
        box-shadow: 0 4px 12px rgba(217, 119, 6, 0.28) !important;
    }

    /* 카테고리별 파스텔 컬러 버튼: CYAN (기타) */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-cyan) button[kind="secondary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-cyan) button[kind="secondary"] {
        background-color: #ecfeff !important;
        border-color: #a5f3fc !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-cyan) button[kind="secondary"] p,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-cyan) button[kind="secondary"] p {
        color: #0e7490 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-cyan) button[kind="secondary"]:hover,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-cyan) button[kind="secondary"]:hover {
        background-color: #cffafe !important;
        border-color: #22d3ee !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cat-cyan) button[kind="primary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cat-cyan) button[kind="primary"] {
        background: linear-gradient(135deg, #06b6d4 0%, #0891b2 100%) !important;
        box-shadow: 0 4px 12px rgba(8, 145, 178, 0.28) !important;
    }

    /* 희망 직무 버튼 스타일 */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .role-scope) button[kind="secondary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .role-scope) button[kind="secondary"] {
        background: linear-gradient(180deg, #ffffff 0%, #fafaff 100%) !important;
        border: 1.5px solid #e0e7ff !important;
        min-height: 48px !important;
        border-radius: 13px !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .role-scope) button[kind="secondary"] p,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .role-scope) button[kind="secondary"] p {
        color: #1e293b !important;
        font-weight: 700 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .role-scope) button[kind="secondary"]:hover,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .role-scope) button[kind="secondary"]:hover {
        background: #eef2ff !important;
        border-color: #818cf8 !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .role-scope) button[kind="primary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .role-scope) button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
        min-height: 48px !important;
        border-radius: 13px !important;
        box-shadow: 0 6px 16px rgba(99, 102, 241, 0.3) !important;
    }

    /* 분석 실행 대형 CTA 버튼 */
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cta-scope) button[kind="primary"],
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cta-scope) button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
        min-height: 54px !important;
        border-radius: 15px !important;
        box-shadow: 0 10px 24px rgba(79, 70, 229, 0.32) !important;
    }
    [data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] > .stMarkdown .cta-scope) button[kind="primary"] p,
    [data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] > .stMarkdown .cta-scope) button[kind="primary"] p {
        font-size: 1.04rem !important;
        font-weight: 800 !important;
    }

    /* 선택 요약 바 */
    .selected-box {
        background: linear-gradient(135deg, #f8faff 0%, #faf5ff 100%);
        border: 1px solid #e0e7ff;
        border-radius: 14px;
        padding: 13px 16px;
        margin-bottom: 14px;
    }
    .pill-selected {
        display: inline-block;
        background: linear-gradient(135deg, #2563eb 0%, #6366f1 100%);
        color: #ffffff !important;
        border-radius: 999px;
        padding: 4px 12px;
        margin: 3px 6px 3px 0;
        font-size: 0.84rem;
        font-weight: 700;
        box-shadow: 0 2px 6px rgba(79, 70, 229, 0.2);
    }

    /* TOP 3 카드 공통 스타일 (추천 직무 TOP 3 & 보완 역량 TOP 3 공용) */
    .top-card {
        border-radius: 18px;
        padding: 20px 22px;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
        min-height: 170px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .top-card-1 {
        border: 2px solid #f87171;
        background: linear-gradient(160deg, #fff1f2 0%, #fef2f2 45%, #ffffff 100%);
        box-shadow: 0 8px 22px rgba(239, 68, 68, 0.1);
    }
    .top-card-2,
    .top-card-3 {
        border: 1.5px solid #e2e8f0;
        background: #ffffff;
    }
    .rank-pill-1 {
        display: inline-block;
        background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%);
        color: #ffffff !important;
        font-size: 0.78rem;
        font-weight: 800;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 10px;
        width: fit-content;
    }
    .rank-pill-2,
    .rank-pill-3 {
        display: inline-block;
        background: #f1f5f9;
        color: #475569 !important;
        border: 1px solid #e2e8f0;
        font-size: 0.78rem;
        font-weight: 800;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 10px;
        width: fit-content;
    }
    .role-title {
        font-size: 1.5rem;
        font-weight: 900;
        color: #0f172a !important;
        margin-bottom: 10px;
        line-height: 1.28;
        letter-spacing: -0.02em;
    }
    .score-big {
        font-size: 2.15rem;
        font-weight: 900;
        color: #0f172a !important;
        line-height: 1.1;
    }
    .score-big-1 {
        font-size: 2.15rem;
        font-weight: 900;
        color: #dc2626 !important;
        line-height: 1.1;
    }
    .delta-neg {
        font-size: 0.84rem;
        font-weight: 600;
        color: #64748b !important;
        margin-top: 6px;
    }
    .delta-red {
        font-size: 0.84rem;
        font-weight: 700;
        color: #dc2626 !important;
        margin-top: 6px;
    }

    /* 전체 IT 직무별 적합도 비교 바 차트 */
    .bar-row {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 11px 15px;
        margin-bottom: 9px;
    }
    .bar-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.94rem;
        color: #0f172a !important;
        margin-bottom: 7px;
    }
    .bar-track {
        width: 100%;
        height: 13px;
        background: #f1f5f9;
        border-radius: 999px;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* 직무 핵심 기술 TOP 5 진단 카드 (1순위 직무 & 희망 직무 공용) */
    .top5-card {
        background: #ffffff;
        border: 1.5px solid #e0e7ff;
        border-radius: 18px;
        padding: 20px 24px;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
    }
    .top5-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 6px;
    }
    .top5-title {
        font-size: 1.06rem;
        font-weight: 800;
        color: #0f172a !important;
    }
    .top5-summary-pill {
        display: inline-block;
        background: #eef2ff;
        color: #3730a3 !important;
        border: 1px solid #c7d2fe;
        border-radius: 999px;
        padding: 4px 13px;
        font-size: 0.84rem;
        font-weight: 800;
    }
    .top5-sub {
        font-size: 0.84rem;
        color: #64748b !important;
        margin-bottom: 14px;
    }
    .top5-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 14px;
        padding: 11px 15px;
        margin-bottom: 8px;
        border-radius: 12px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
    }
    .top5-row:last-child {
        margin-bottom: 0;
    }
    .top5-row-owned {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
    }
    .top5-left {
        display: flex;
        align-items: center;
        gap: 10px;
        min-width: 155px;
    }
    .top5-rank {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 999px;
        background: #f1f5f9;
        color: #475569 !important;
        font-size: 0.78rem;
        font-weight: 800;
        flex-shrink: 0;
    }
    .top5-rank-owned {
        background: #10b981;
        color: #ffffff !important;
    }
    .top5-skill {
        font-size: 0.96rem;
        font-weight: 800;
        color: #0f172a !important;
    }
    .top5-bar-wrap {
        flex: 1;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .top5-bar-track {
        flex: 1;
        height: 10px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
    }
    .top5-bar-fill-owned {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #059669 0%, #10b981 100%);
    }
    .top5-bar-fill-miss {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #94a3b8 0%, #cbd5e1 100%);
    }
    .top5-ratio {
        font-size: 0.88rem;
        font-weight: 700;
        color: #334155 !important;
        min-width: 50px;
        text-align: right;
    }
    .top5-badge-owned {
        display: inline-block;
        background: #dcfce7;
        color: #047857 !important;
        border: 1px solid #86efac;
        border-radius: 999px;
        padding: 3px 10px;
        font-size: 0.78rem;
        font-weight: 800;
        min-width: 64px;
        text-align: center;
    }
    .top5-badge-miss {
        display: inline-block;
        background: #f1f5f9;
        color: #64748b !important;
        border: 1px solid #cbd5e1;
        border-radius: 999px;
        padding: 3px 10px;
        font-size: 0.78rem;
        font-weight: 700;
        min-width: 64px;
        text-align: center;
    }

    /* 배지 · 보유/보완 역량 칩 */
    .badge-hope {
        display: inline-block;
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        color: #92400e !important;
        border: 1px solid #fcd34d;
        font-size: 0.74rem;
        font-weight: 800;
        padding: 2px 9px;
        border-radius: 999px;
        margin-left: 6px;
        vertical-align: middle;
    }
    .badge-priority {
        display: inline-block;
        background: #fee2e2;
        color: #b91c1c !important;
        border: 1px solid #fca5a5;
        font-size: 0.73rem;
        font-weight: 800;
        padding: 2px 8px;
        border-radius: 999px;
        margin-left: 6px;
        vertical-align: middle;
    }
    .skill-panel-match {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 16px;
        padding: 16px 18px;
    }
    .skill-panel-miss {
        background: #fff1f2;
        border: 1px solid #fecdd3;
        border-radius: 16px;
        padding: 16px 18px;
    }
    .skill-panel-title {
        font-size: 0.98rem;
        font-weight: 800;
        margin-bottom: 10px;
    }
    .pill-match {
        display: inline-block;
        background: #ffffff;
        color: #047857 !important;
        border: 1.5px solid #6ee7b7;
        border-radius: 999px;
        padding: 5px 12px;
        margin: 4px 6px 4px 0;
        font-size: 0.87rem;
        font-weight: 700;
    }
    .pill-miss {
        display: inline-block;
        background: #ffffff;
        color: #be123c !important;
        border: 1.5px solid #fda4af;
        border-radius: 999px;
        padding: 5px 12px;
        margin: 4px 6px 4px 0;
        font-size: 0.87rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_service(path: str) -> JobRecommenderService:
    return JobRecommenderService(path)


def init_state(service: JobRecommenderService) -> None:
    if "selected_techs" not in st.session_state:
        st.session_state["selected_techs"] = []
    if "hope_role" not in st.session_state or st.session_state["hope_role"] not in service.roles:
        st.session_state["hope_role"] = service.roles[0]
    if "show_all_techs" not in st.session_state:
        st.session_state["show_all_techs"] = len(service.valid_techs) <= 70
    if "show_result" not in st.session_state:
        st.session_state["show_result"] = False


def toggle_tech(tech: str) -> None:
    current: list[str] = st.session_state["selected_techs"]
    if tech in current:
        current.remove(tech)
    else:
        current.append(tech)


def clear_techs() -> None:
    st.session_state["selected_techs"] = []


def select_role(role: str) -> None:
    st.session_state["hope_role"] = role


def toggle_show_all() -> None:
    st.session_state["show_all_techs"] = not st.session_state["show_all_techs"]


def start_analysis() -> None:
    st.session_state["search_query"] = {
        "raw_techs": list(st.session_state["selected_techs"]),
        "hope_role": st.session_state["hope_role"],
    }
    st.session_state["show_result"] = True


def back_to_selection() -> None:
    st.session_state["show_result"] = False


def attach_eul_reul(word: str) -> str:
    if not word:
        return word
    last_char = word[-1]
    if "가" <= last_char <= "힣":
        has_batchim = (ord(last_char) - ord("가")) % 28 != 0
        return f"{word}{'을' if has_batchim else '를'}"
    return f"{word}를"


def filter_tech_candidates(service: JobRecommenderService, query: str) -> list[str]:
    q = query.strip()
    if not q:
        return service.valid_techs if st.session_state["show_all_techs"] else service.popular_techs

    q_lower = q.lower()
    normalized_hits = set(normalize_tech_list([q]))
    return [
        tech
        for tech in service.valid_techs
        if q_lower in tech.lower() or tech in normalized_hits
    ]


def group_techs_by_category(techs: list[str]) -> list[tuple[dict, list[str]]]:
    buckets: dict[str, list[str]] = {cat["id"]: [] for cat in TECH_CATEGORIES}
    buckets[OTHER_CATEGORY["id"]] = []

    for tech in techs:
        t_low = tech.lower().strip()
        placed = False
        for cat in TECH_CATEGORIES:
            if t_low in cat["keywords"]:
                buckets[cat["id"]].append(tech)
                placed = True
                break
        if not placed:
            buckets[OTHER_CATEGORY["id"]].append(tech)

    grouped: list[tuple[dict, list[str]]] = []
    for cat in TECH_CATEGORIES:
        if buckets[cat["id"]]:
            grouped.append((cat, buckets[cat["id"]]))
    if buckets[OTHER_CATEGORY["id"]]:
        grouped.append((OTHER_CATEGORY, buckets[OTHER_CATEGORY["id"]]))
    return grouped


def get_bar_gradient(rank: int) -> str:
    if rank == 1:
        return "linear-gradient(90deg, #dc2626 0%, #ef4444 100%)"  # 1위: 빨간색
    if rank == 2:
        return "linear-gradient(90deg, #7c3aed 0%, #a855f7 100%)"  # 2위: 보라색
    if rank == 3:
        return "linear-gradient(90deg, #059669 0%, #10b981 100%)"  # 3위: 초록색
    return "linear-gradient(90deg, #94a3b8 0%, #cbd5e1 100%)"      # 나머지: 회색


def render_skill_pills(items: list[dict], kind: str) -> str:
    if not items:
        return "<span style='color:#64748b;font-size:0.9rem;'>해당 항목이 없습니다.</span>"

    chips = []
    for idx, item in enumerate(items, start=1):
        name = html.escape(item["skill"])
        if kind == "match":
            chips.append(f"<span class='pill-match'>✓ {name} · {item['ratio']}%</span>")
        else:
            chips.append(f"<span class='pill-miss'>TOP {idx} · +{name} ({item['ratio']}%)</span>")
    return "".join(chips)


def build_role_top5_skills(role_diag: dict) -> list[dict]:
    """해당 직무의 보유/미보유 기술을 합쳐 채용공고 요구율 상위 5개 핵심 기술을 반환"""
    combined: list[dict] = []
    seen: set[str] = set()

    for item in role_diag.get("matched_skills", []):
        key = str(item["skill"]).strip().lower()
        if key not in seen:
            seen.add(key)
            combined.append(
                {"skill": str(item["skill"]), "ratio": float(item["ratio"]), "owned": True}
            )

    for item in role_diag.get("missing_skills", []):
        key = str(item["skill"]).strip().lower()
        if key not in seen:
            seen.add(key)
            combined.append(
                {"skill": str(item["skill"]), "ratio": float(item["ratio"]), "owned": False}
            )

    combined.sort(key=lambda x: x["ratio"], reverse=True)
    return combined[:5]


def render_role_diagnosis_section(role: str, role_diag: dict, heading_prefix: str) -> None:
    """1순위 직무 진단과 희망 직무 진단을 동일한 UI 구조로 렌더링"""
    role_icon = ROLE_ICONS.get(role, "🎯")
    st.subheader(f"{role_icon} {heading_prefix}: {role}")

    if not role_diag["in_model"]:
        st.info(
            f"현재 모델 번들에 `{role}` 직무의 학습 표본이 적어 별도 보충 학습이 필요합니다."
        )

    top5_core_skills = build_role_top5_skills(role_diag)
    if not top5_core_skills:
        st.info(f"`{role}` 직무의 채용공고 핵심 기술 데이터가 없습니다.")
    else:
        owned_top5_count = sum(1 for item in top5_core_skills if item["owned"])
        top5_rows: list[str] = []
        for idx, item in enumerate(top5_core_skills, start=1):
            skill_esc = html.escape(item["skill"])
            ratio_val = item["ratio"]
            bar_w = min(max(ratio_val, 0.0), 100.0)
            if item["owned"]:
                row_cls = "top5-row top5-row-owned"
                rank_cls = "top5-rank top5-rank-owned"
                fill_cls = "top5-bar-fill-owned"
                badge_html = '<span class="top5-badge-owned">✓ 보유</span>'
            else:
                row_cls = "top5-row"
                rank_cls = "top5-rank"
                fill_cls = "top5-bar-fill-miss"
                badge_html = '<span class="top5-badge-miss">미보유</span>'

            top5_rows.append(
                f'<div class="{row_cls}">'
                f'<div class="top5-left">'
                f'<span class="{rank_cls}">{idx}</span>'
                f'<span class="top5-skill">{skill_esc}</span>'
                f"</div>"
                f'<div class="top5-bar-wrap">'
                f'<div class="top5-bar-track">'
                f'<div class="{fill_cls}" style="width:{bar_w:.1f}%;"></div>'
                f"</div>"
                f'<span class="top5-ratio">{ratio_val:.1f}%</span>'
                f"</div>"
                f"{badge_html}"
                f"</div>"
            )

        top5_card_html = (
            f'<div class="top5-card">'
            f'<div class="top5-header">'
            f'<div class="top5-title">{role_icon} {html.escape(role)} 핵심 기술 TOP {len(top5_core_skills)}</div>'
            f'<div class="top5-summary-pill">핵심 TOP {len(top5_core_skills)} 중 {owned_top5_count}개 보유</div>'
            f"</div>"
            f'<div class="top5-sub">해당 직무 채용공고에서 요구율이 가장 높은 상위 {len(top5_core_skills)}개 핵심 기술과 현재 보유 여부입니다.</div>'
            f'{"".join(top5_rows)}'
            f"</div>"
        )
        st.markdown(top5_card_html, unsafe_allow_html=True)

    st.markdown("")
    st.markdown(
        f"""
        <div class="skill-panel-match">
            <div class="skill-panel-title" style="color:#065f46;">
                ✅ {html.escape(role)} 보유 중인 일치 역량
                <span style="font-size:0.8rem;font-weight:500;color:#047857;">(공고 요구율)</span>
            </div>
            <div>{render_skill_pills(role_diag['matched_skills'], kind='match')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_selection_screen(service: JobRecommenderService) -> None:
    selected_techs: list[str] = st.session_state["selected_techs"]
    selected_set = set(selected_techs)
    hope_role: str = st.session_state["hope_role"]

    # ==========================================================
    # STEP 1 CARD: 보유 기술스택 선택 (카테고리별 파스텔 버튼)
    # ==========================================================
    with st.container():
        st.markdown('<div class="card-scope"></div>', unsafe_allow_html=True)

        top_left, top_right = st.columns([5, 1.1])
        with top_left:
            st.markdown(
                f"""
                <div class="step-title-row">
                    <span class="step-num-1">1</span>
                    <span class="step-heading">보유 기술스택 선택</span>
                    <span class="step-count-pill">{len(selected_techs)}개 선택됨 (최소 2개)</span>
                </div>
                <div class="step-sub">분야별 컬러 버튼을 클릭해 보유 기술을 <strong>2개 이상</strong> 선택하세요. 검색창으로 바로 찾을 수도 있습니다.</div>
                """,
                unsafe_allow_html=True,
            )
        with top_right:
            st.button(
                "🔄 초기화",
                use_container_width=True,
                disabled=(len(selected_techs) == 0),
                on_click=clear_techs,
            )

        if len(selected_techs) >= 2:
            pills = "".join(
                f"<span class='pill-selected'>✓ {html.escape(t)}</span>"
                for t in selected_techs
            )
            st.markdown(f"<div class='selected-box'>{pills}</div>", unsafe_allow_html=True)
        elif len(selected_techs) == 1:
            pills = "".join(
                f"<span class='pill-selected'>✓ {html.escape(t)}</span>"
                for t in selected_techs
            )
            st.markdown(
                f"<div class='selected-box'>{pills}"
                "<div style='color:#dc2626;font-size:0.83rem;font-weight:700;margin-top:6px;'>"
                "⚠️ 정확한 직무 적합도 분석을 위해 기술을 1개 더 선택해 주세요. (최소 2개 필수)"
                "</div></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='selected-box' style='color:#64748b;font-size:0.9rem;'>"
                "아직 선택된 기술이 없습니다. 아래 카테고리 버튼에서 보유 기술을 2개 이상 선택해 주세요."
                "</div>",
                unsafe_allow_html=True,
            )

        s_col, toggle_col = st.columns([4, 1.35])
        with s_col:
            tech_search = st.text_input(
                "기술 검색",
                placeholder="🔍 기술명 검색 (예: python, spring, react, docker, aws...)",
                label_visibility="collapsed",
            )
        with toggle_col:
            toggle_label = (
                f"⭐ 인기 기술만 ({len(service.popular_techs)}개)"
                if st.session_state["show_all_techs"]
                else f"📚 전체 기술 ({len(service.valid_techs)}개)"
            )
            st.button(
                toggle_label,
                use_container_width=True,
                on_click=toggle_show_all,
                disabled=bool(tech_search.strip()),
            )

        candidates = filter_tech_candidates(service, tech_search)
        if not candidates:
            st.info("검색어와 일치하는 학습 사전 기술이 없습니다.")
        else:
            grouped = group_techs_by_category(candidates)
            cols_per_row = 6
            for cat, cat_techs in grouped:
                with st.container():
                    st.markdown(
                        f"""
                        <div class="{cat['id']}">
                            <span class="cat-header" style="background:{cat['badge_bg']};color:{cat['badge_color']};">
                                {cat['title']} ({len(cat_techs)})
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    for start in range(0, len(cat_techs), cols_per_row):
                        row_items = cat_techs[start : start + cols_per_row]
                        cols = st.columns(cols_per_row)
                        for idx, tech in enumerate(row_items):
                            is_selected = tech in selected_set
                            label = f"✓ {tech}" if is_selected else tech
                            with cols[idx]:
                                st.button(
                                    label,
                                    key=f"tech_btn_{tech}",
                                    type="primary" if is_selected else "secondary",
                                    use_container_width=True,
                                    on_click=toggle_tech,
                                    args=(tech,),
                                )

    # ==========================================================
    # STEP 2 CARD: 희망 직무 선택 (13개 직무 아이콘 버튼)
    # ==========================================================
    with st.container():
        st.markdown('<div class="card-scope"></div>', unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="step-title-row">
                <span class="step-num-2">2</span>
                <span class="step-heading">희망 직무 선택</span>
                <span class="step-count-pill">총 {len(service.roles)}개 직무</span>
            </div>
            <div class="step-sub">보완 역량을 중점적으로 진단받을 희망 직무를 1개 선택하세요.</div>
            """,
            unsafe_allow_html=True,
        )

        with st.container():
            st.markdown('<div class="role-scope"></div>', unsafe_allow_html=True)
            role_cols_per_row = 4
            for start in range(0, len(service.roles), role_cols_per_row):
                row_roles = service.roles[start : start + role_cols_per_row]
                cols = st.columns(role_cols_per_row)
                for idx, role in enumerate(row_roles):
                    is_selected = role == hope_role
                    icon = ROLE_ICONS.get(role, "💼")
                    label = f"✓ {icon} {role}" if is_selected else f"{icon} {role}"
                    with cols[idx]:
                        st.button(
                            label,
                            key=f"role_btn_{role}",
                            type="primary" if is_selected else "secondary",
                            use_container_width=True,
                            on_click=select_role,
                            args=(role,),
                        )

    # ==========================================================
    # 분석 실행 대형 그라데이션 CTA 버튼 (2개 이상 선택 시 활성화)
    # ==========================================================
    with st.container():
        st.markdown('<div class="cta-scope"></div>', unsafe_allow_html=True)
        _, btn_col, _ = st.columns([1.1, 2.2, 1.1])
        with btn_col:
            st.button(
                "🔍 직무 적합도 & 보완 역량 분석하기",
                type="primary",
                use_container_width=True,
                disabled=(len(selected_techs) < 2),
                on_click=start_analysis,
            )

    st.markdown(
        f"<div style='text-align:center;color:#94a3b8;font-size:0.82rem;margin-top:8px;'>"
        f"적용 모델: <code>{html.escape(service.model_name)}</code> · "
        f"표준 직무 {len(service.roles)}개 · 기술 사전 {len(service.valid_techs)}개"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_result_screen(service: JobRecommenderService) -> None:
    query = st.session_state["search_query"]
    active_hope_role: str = query["hope_role"]
    result = service.predict_all_roles(query["raw_techs"])

    if len(result["clean_techs"]) < 2:
        st.info("보유 기술스택을 2개 이상 선택해야 분석이 가능합니다. 다시 선택해 주세요.")
        st.button("← 기술 · 직무 선택으로 돌아가기", on_click=back_to_selection)
        return

    rankings = result["rankings"]

    # 상단 요약 바 + 다시 선택하기 버튼
    info_col, action_col = st.columns([4.6, 1.4])
    with info_col:
        pills = "".join(
            f"<span class='pill-selected'>{html.escape(t)}</span>"
            for t in result["clean_techs"]
        )
        hope_icon = ROLE_ICONS.get(active_hope_role, "🎯")
        st.markdown(
            f"""
            <div class="selected-box" style="margin-bottom:0;">
                <div style="font-size:0.86rem;color:#475569;margin-bottom:7px;">
                    <strong>희망 직무:</strong>
                    <span class="badge-hope" style="margin-left:4px;font-size:0.83rem;">{hope_icon} {html.escape(active_hope_role)}</span>
                    &nbsp;·&nbsp;<strong>적용 기술 ({len(result['clean_techs'])}개)</strong>
                </div>
                <div>{pills}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with action_col:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        st.button(
            "🛠️ 다시 선택하기",
            type="secondary",
            use_container_width=True,
            on_click=back_to_selection,
        )

    st.markdown("")
    tab1, tab2 = st.tabs(["📊 직무 적합도 순위", "🔍 희망 직무 보완 역량"])

    # ==========================================================
    # TAB 1: 직무 적합도 순위
    # ==========================================================
    with tab1:
        st.markdown("")
        st.subheader("🏆 내 역량 기반 추천 직무 TOP 3")
        cols = st.columns(3)
        rank_medals = ["🥇 1순위 추천", "🥈 2순위 추천", "🥉 3순위 추천"]

        for idx, col in enumerate(cols):
            if idx >= len(rankings):
                continue
            item = rankings[idx]
            card_cls = f"top-card top-card-{idx + 1}"
            pill_cls = f"rank-pill-{idx + 1}"
            score_cls = "score-big-1" if idx == 0 else "score-big"
            icon = ROLE_ICONS.get(item["role"], "💼")
            hope_badge = (
                "<span class='badge-hope'>희망직무</span>"
                if item["role"] == active_hope_role
                else ""
            )

            with col:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div>
                            <div class="{pill_cls}">{rank_medals[idx]}</div>
                            <div class="role-title">{icon} {html.escape(item['role'])}{hope_badge}</div>
                        </div>
                        <div>
                            <div class="{score_cls}">{item['score']:.1f}%</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.subheader("📈 전체 IT 직무별 적합도 비교(%)")
        top5_rankings = rankings[:5]
        max_score = max(top5_rankings[0]["score"], 1.0) if top5_rankings else 1.0
        bars_html = []
        for item in top5_rankings:
            role_esc = html.escape(item["role"])
            icon = ROLE_ICONS.get(item["role"], "💼")
            is_hope = item["role"] == active_hope_role
            badge = "<span class='badge-hope'>희망직무</span>" if is_hope else ""
            untrained_tag = (
                " <span style='font-size:0.78rem;color:#94a3b8;'>(학습 표본 적음)</span>"
                if not item["in_model"]
                else ""
            )
            width_pct = min(100.0, (item["score"] / max_score) * 100.0)
            bar_bg = get_bar_gradient(item["rank"])

            bars_html.append(
                f"""
                <div class="bar-row">
                    <div class="bar-header">
                        <span><strong>{item['rank']}위. {icon} {role_esc}</strong>{badge}{untrained_tag}</span>
                        <span><strong>{item['score']:.1f}%</strong></span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width:{width_pct:.1f}%;background:{bar_bg};"></div>
                    </div>
                </div>
                """
            )
        st.markdown("".join(bars_html), unsafe_allow_html=True)

        # ==========================================================
        # 1순위 직무 진단 (희망 직무 진단과 동일 구조)
        # ==========================================================
        if rankings:
            st.markdown("---")
            top1_role = rankings[0]["role"]
            top1_diag = service.diagnose_role(result["clean_techs"], top1_role)
            render_role_diagnosis_section(top1_role, top1_diag, "1순위 직무 진단")

    # ==========================================================
    # TAB 2: 보완 역량 TOP 3 & 희망 직무 진단 (핵심 기술 TOP 5)
    # ==========================================================
    with tab2:
        st.markdown("")
        hope_diag = service.diagnose_role(result["clean_techs"], active_hope_role)

        # 1) 보완하면 좋은 역량 TOP 3 (상단 배치)
        st.subheader(f"📌 {attach_eul_reul(active_hope_role)} 위해 보완하면 좋은 역량 TOP 3")

        missing_top3 = hope_diag["missing_skills"][:3]
        if not missing_top3:
            st.success(f"현재 보유 기술만으로 `{active_hope_role}` 직무의 주요 핵심 역량을 모두 충족하고 있습니다!")
        else:
            skill_cols = st.columns(3)
            skill_medals = ["🥇 1순위 보완 역량", "🥈 2순위 보완 역량", "🥉 3순위 보완 역량"]
            skill_icons = ["🚀", "⚡", "📌"]

            for idx, col in enumerate(skill_cols):
                if idx >= len(missing_top3):
                    continue
                s_item = missing_top3[idx]
                card_cls = f"top-card top-card-{idx + 1}"
                pill_cls = f"rank-pill-{idx + 1}"
                score_cls = "score-big-1" if idx == 0 else "score-big"
                priority_badge = "<span class='badge-priority'>최우선 보완</span>" if idx == 0 else ""

                with col:
                    st.markdown(
                        f"""
                        <div class="{card_cls}">
                            <div>
                                <div class="{pill_cls}">{skill_medals[idx]}</div>
                                <div class="role-title">{skill_icons[idx]} {html.escape(s_item['skill'])}{priority_badge}</div>
                            </div>
                            <div>
                                <div class="{score_cls}">{s_item['ratio']:.1f}%</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # 2) 희망 직무 진단 (하단 배치)
        st.markdown("---")
        render_role_diagnosis_section(active_hope_role, hope_diag, "희망 직무 진단")


def main() -> None:
    if not BUNDLE_PATH.is_file():
        st.error("모델 번들 파일(`service/artifacts/model_bundle.joblib`)이 없습니다.")
        st.code("python service/train_export.py", language="bash")
        st.stop()

    service = load_service(str(BUNDLE_PATH))
    init_state(service)

    st.markdown(
        """
        <div class="hero-wrap">
            <div class="hero-title">
                소프트웨어학과 직무 적합도 &amp; 보완 역량 분석 시스템
            </div>
            <div class="hero-sub">
                보유 기술 스택을 기반으로 채용시장을 분석하여 소프트웨어학과 직무 적합도를 예측하고,
                보완 역량을 분석합니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state["show_result"]:
        render_result_screen(service)
    else:
        render_selection_screen(service)


if __name__ == "__main__":
    main()