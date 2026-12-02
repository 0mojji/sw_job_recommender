from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Iterable
import unicodedata
import pandas as pd

# 동일 기술의 표기 흔들림만 표준화 (spring과 spring boot는 별도 유지)
ALIAS_MAP: dict[str, str] = {
    "springboot": "spring boot",
    "spring-boot": "spring boot",
    "nodejs": "node.js",
    "node": "node.js",
    "nextjs": "next.js",
    "next": "next.js",
    "reactjs": "react",
    "react.js": "react",
    "vuejs": "vue",
    "vue.js": "vue",
    "angularjs": "angular",
    "k8s": "kubernetes",
    "js": "javascript",
    "ts": "typescript",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "elastic search": "elasticsearch",
    "amazon web services": "aws",
    "google cloud platform": "gcp",
    "ms-sql": "mssql",
    "csharp": "c#",
    "cpp": "c++",
    "html5": "html",
    "css3": "css",
    "sklearn": "scikit-learn",
}

# 프론트엔드 버튼 표시용 공식 명칭
DISPLAY_LABELS: dict[str, str] = {
    "python": "Python",
    "java": "Java",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "c": "C",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "rust": "Rust",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "spring": "Spring",
    "spring boot": "Spring Boot",
    "node.js": "Node.js",
    "next.js": "Next.js",
    "react": "React",
    "vue": "Vue",
    "angular": "Angular",
    "django": "Django",
    "fastapi": "FastAPI",
    "flask": "Flask",
    "mysql": "MySQL",
    "postgresql": "PostgreSQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "oracle": "Oracle",
    "mssql": "MSSQL",
    "elasticsearch": "Elasticsearch",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "linux": "Linux",
    "git": "Git",
    "jenkins": "Jenkins",
    "kafka": "Kafka",
    "nginx": "Nginx",
    "sql": "SQL",
    "jpa": "JPA",
    "mybatis": "MyBatis",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "Scikit-learn",
    "llm": "LLM",
    "rag": "RAG",
    "langchain": "LangChain",
}


def load_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"CSV 인코딩을 읽을 수 없습니다: {path}")


def parse_pipe(val) -> list[str]:
    if pd.isna(val) or not str(val).strip():
        return []
    return list(dict.fromkeys(item.strip() for item in str(val).split("|") if item.strip()))


def normalize_tech(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(raw).strip().lower())
    return ALIAS_MAP.get(cleaned, cleaned)


def normalize_tech_list(raw_techs: Iterable[str]) -> list[str]:
    normalized = []
    for tech in raw_techs:
        if pd.isna(tech) or not str(tech).strip():
            continue
        std = normalize_tech(str(tech))
        if std and std not in normalized:
            normalized.append(std)
    return normalized


def to_display_label(tech_id: str) -> str:
    if tech_id in DISPLAY_LABELS:
        return DISPLAY_LABELS[tech_id]
    return tech_id.upper() if len(tech_id) <= 3 else tech_id.title()


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(text))


def _truncate_width(text: str, max_width: int) -> str:
    text = str(text)
    if _display_width(text) <= max_width:
        return text
    chars, cur = [], 0
    for ch in text:
        w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if cur + w > max_width - 3:
            break
        chars.append(ch)
        cur += w
    return "".join(chars) + "..."


def _pad_text(text: str, width: int, align: str = "left") -> str:
    pad = max(0, width - _display_width(text))
    return (" " * pad + text) if align == "right" else (text + " " * pad)


def print_result_table(df: pd.DataFrame) -> None:
    """한글 2칸 폭과 최대 너비를 반영해 터미널 표를 깨짐 없이 출력"""
    if df.empty:
        print("조건에 일치하는 공고가 없습니다.")
        return

    max_limits = {
        "기업명": 18,
        "공고제목": 34,
        "매칭률(%)": 10,
        "일치_기술스택": 24,
        "부족_기술스택": 38,
    }
    cols = list(df.columns)
    rows_str = []

    for _, row in df.iterrows():
        formatted_row = [
            _truncate_width(str(row[col]), max_limits.get(col, 30))
            for col in cols
        ]
        rows_str.append(formatted_row)

    col_widths = [
        max(_display_width(col), *(_display_width(r[i]) for r in rows_str))
        for i, col in enumerate(cols)
    ]

    header = " | ".join(_pad_text(col, col_widths[i]) for i, col in enumerate(cols))
    divider = "-+-".join("-" * w for w in col_widths)
    print(header)
    print(divider)

    for r in rows_str:
        line = " | ".join(
            _pad_text(r[i], col_widths[i], align="right" if cols[i] == "매칭률(%)" else "left")
            for i in range(len(cols))
        )
        print(line)


def _inspect_dataset(df: pd.DataFrame) -> tuple[set[str], set[str], Counter]:
    raw_unique: set[str] = set()
    std_unique: set[str] = set()
    merged_log: Counter = Counter()

    for _, row in df.iterrows():
        raw_techs = parse_pipe(row.get("기술스택", ""))
        for r_tech in raw_techs:
            low = re.sub(r"\s+", " ", r_tech.strip().lower())
            raw_unique.add(low)
            std = normalize_tech(low)
            if low != std:
                merged_log[(low, std)] += 1
        std_unique.update(normalize_tech_list(raw_techs))

    return raw_unique, std_unique, merged_log


def build_tech_catalog(
    jobs_path: str | Path | None = None,
    single_jobs_path: str | Path | None = None,
    out_path: str | Path | None = None,
) -> list[dict]:
    base_dir = Path(__file__).resolve().parent.parent
    jobs_file = Path(jobs_path) if jobs_path else base_dir / "data" / "filtering_jobs.csv"
    single_file = Path(single_jobs_path) if single_jobs_path else base_dir / "data" / "single_role_jobs.csv"
    catalog_file = Path(out_path) if out_path else base_dir / "data" / "tech_catalog.json"

    df = load_csv(jobs_file)
    raw_unique, std_unique, merged_log = _inspect_dataset(df)

    tech_counter = Counter()
    tech_roles = defaultdict(Counter)

    for _, row in df.iterrows():
        roles = parse_pipe(row.get("모집분야", ""))
        std_techs = normalize_tech_list(parse_pipe(row.get("기술스택", "")))
        for tech in std_techs:
            tech_counter[tech] += 1
            for role in roles:
                tech_roles[tech][role] += 1

    catalog = []
    for tech_id, count in tech_counter.most_common():
        catalog.append({
            "id": tech_id,
            "label": to_display_label(tech_id),
            "count": count,
            "main_roles": [role for role, _ in tech_roles[tech_id].most_common(3)],
        })

    catalog_file.parent.mkdir(parents=True, exist_ok=True)
    catalog_file.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[1. 추천 대상 데이터 점검] {jobs_file.name}")
    print(f"- 원본 고유 기술: {len(raw_unique)}개 -> 표준화 후: {len(std_unique)}개 (병합 {len(merged_log)}종)")

    if single_file.exists():
        single_df = load_csv(single_file)
        s_raw, s_std, s_merged = _inspect_dataset(single_df)
        only_in_single = sorted(s_std - std_unique)
        print(f"\n[2. 학습용 단일직무 데이터 점검] {single_file.name}")
        print(f"- 원본 고유 기술: {len(s_raw)}개 -> 표준화 후: {len(s_std)}개 (병합 {len(s_merged)}종)")
        if only_in_single:
            print(f"- single_role_jobs에만 있는 기술({len(only_in_single)}개): {', '.join(only_in_single)}")
        else:
            print("- 모든 학습 기술스택이 추천 대상(filtering_jobs.csv) 집합 내에 포함됨")

    print(f"\n- UI 버튼용 카탈로그 저장 완료: {catalog_file}")
    return catalog


if __name__ == "__main__":
    build_tech_catalog()