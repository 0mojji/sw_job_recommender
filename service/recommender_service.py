from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from typing import Iterable

import joblib
import numpy as np

SERVICE_DIR = Path(__file__).resolve().parent
BASE_DIR = SERVICE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from analysis.normalizer import normalize_tech_list

# process_jobs.py FIELD_KEYWORDS 기준 13개 확정 표준 직무
STANDARD_ROLES: list[str] = [
    "백엔드 개발자",
    "프론트엔드 개발자",
    "풀스택 개발자",
    "AI 개발자",
    "데이터 엔지니어",
    "데이터 분석가",
    "모바일 앱 개발자",
    "임베디드 개발자",
    "게임 개발자",
    "QA 엔지니어",
    "정보보안 전문가",
    "시스템 운영/기술지원 엔지니어",
    "서비스 기획자(PM/PO)",
]


def identity_tokenizer(tokens: list[str]) -> list[str]:
    """joblib 저장/로딩 호환용 최상위 토크나이저 함수."""
    return tokens


class JobRecommenderService:
    """저장된 모델 번들(.joblib)을 불러와 13개 표준 직무 적합도와 부족 역량을 계산."""

    def __init__(self, bundle_path: str | Path):
        bundle = joblib.load(bundle_path)
        self.model_name: str = bundle.get("model_name", "UnknownModel")
        self.vectorizer = bundle.get("vectorizer")
        self.clf = bundle.get("clf")
        self.model = bundle.get("model")

        # 모델이 실제로 학습한 직무 목록(확률 벡터 인덱스 매핑용)
        self.model_roles: list[str] = list(bundle["roles"])
        self.model_role_to_idx: dict[str, int] = {
            role: idx for idx, role in enumerate(self.model_roles)
        }

        # UI 및 분석에 항상 13개 확정 직무가 모두 노출되도록 구성
        extra_roles = [r for r in self.model_roles if r not in STANDARD_ROLES]
        self.roles: list[str] = list(STANDARD_ROLES) + extra_roles
        self.untrained_roles: list[str] = [
            r for r in self.roles if r not in self.model_role_to_idx
        ]

        self.valid_techs: list[str] = list(bundle["valid_techs"])
        self.valid_tech_set: set[str] = set(self.valid_techs)
        self.role_skill_stats: dict[str, dict] = bundle.get("role_skill_stats", {})
        self.popular_techs: list[str] = self._build_popular_techs(
            bundle.get("popular_techs", []),
            limit=30,
        )

    def _build_popular_techs(self, bundle_popular: list[str], limit: int = 30) -> list[str]:
        """초기 버튼 그리드용 인기 기술 상위 N개 목록 생성."""
        ordered: list[str] = []
        seen: set[str] = set()

        for tech in bundle_popular:
            if tech in self.valid_tech_set and tech not in seen:
                ordered.append(tech)
                seen.add(tech)

        if len(ordered) < limit and self.role_skill_stats:
            freq: dict[str, float] = defaultdict(float)
            for stats in self.role_skill_stats.values():
                for item in stats.get("skills", []):
                    skill = item.get("skill")
                    if skill in self.valid_tech_set:
                        weight = float(item.get("count", item.get("ratio", 0.0)))
                        freq[skill] += weight
            for skill, _ in sorted(freq.items(), key=lambda x: -x[1]):
                if skill not in seen:
                    ordered.append(skill)
                    seen.add(skill)
                if len(ordered) >= limit:
                    break

        if len(ordered) < limit:
            for tech in self.valid_techs:
                if tech not in seen:
                    ordered.append(tech)
                    seen.add(tech)
                if len(ordered) >= limit:
                    break

        return ordered[:limit]

    def _predict_proba_batch(self, tech_docs: list[list[str]]) -> np.ndarray:
        """모델에 학습된 직무별 적합도(0~100)를 배치 연산으로 반환."""
        if not tech_docs:
            return np.empty((0, len(self.model_roles)), dtype=np.float64)

        if self.vectorizer is not None and self.clf is not None:
            X = self.vectorizer.transform(tech_docs)
            probs = self.clf.predict_proba(X)
            return np.asarray(probs, dtype=np.float64) * 100.0

        if self.model is not None and hasattr(self.model, "scores"):
            rows = []
            for doc in tech_docs:
                raw = np.clip(np.asarray(self.model.scores(doc), dtype=np.float64), 0.0, None)
                total = float(raw.sum())
                rows.append((raw / total * 100.0) if total > 0 else np.zeros(len(self.model_roles)))
            return np.asarray(rows, dtype=np.float64)

        raise RuntimeError("지원하지 않는 모델 번들 형식입니다.")

    def _predict_score_map(self, clean_techs: list[str]) -> dict[str, float]:
        """13개 전체 표준 직무에 대한 적합도 점수 맵 반환."""
        probs = self._predict_proba_batch([clean_techs])[0]
        score_map = {role: 0.0 for role in self.roles}
        for idx, role in enumerate(self.model_roles):
            score_map[role] = float(probs[idx])
        return score_map

    def normalize_input(self, raw_techs: Iterable[str]) -> tuple[list[str], list[str]]:
        """사용자 입력 기술을 표준화하고 학습 사전에 있는 기술과 없는 기술로 분리."""
        normalized = normalize_tech_list(list(raw_techs))
        valid = [t for t in normalized if t in self.valid_tech_set]
        unknown = [t for t in normalized if t not in self.valid_tech_set]
        return valid, unknown

    def predict_all_roles(self, raw_techs: Iterable[str]) -> dict:
        """13개 전체 직무별 적합도 순위 및 기준치(평균) 대비 차이 계산."""
        clean_techs, unknown_techs = self.normalize_input(raw_techs)
        baseline_score = round(100.0 / len(self.roles), 1) if self.roles else 0.0

        if not clean_techs:
            return {
                "clean_techs": [],
                "unknown_techs": unknown_techs,
                "baseline_score": baseline_score,
                "rankings": [],
            }

        score_map = self._predict_score_map(clean_techs)
        sorted_roles = sorted(self.roles, key=lambda r: -score_map[r])

        rankings = []
        for rank, role in enumerate(sorted_roles, start=1):
            score = round(score_map[role], 1)
            rankings.append({
                "rank": rank,
                "role": role,
                "score": score,
                "diff": round(score - baseline_score, 1),
                "in_model": role in self.model_role_to_idx,
            })

        return {
            "clean_techs": clean_techs,
            "unknown_techs": unknown_techs,
            "baseline_score": baseline_score,
            "rankings": rankings,
        }

    def diagnose_role(
        self,
        clean_techs: list[str],
        target_role: str,
        top_skill_pool: int = 18,
    ) -> dict:
        """특정 직무의 보유 핵심 기술과 주요 부족 기술(공고 요구율 기준) 집계."""
        score_map = self._predict_score_map(clean_techs)
        base_score = round(score_map.get(target_role, 0.0), 1)

        stats = self.role_skill_stats.get(target_role, {"job_count": 0, "skills": []})
        skill_pool = stats.get("skills", [])[:top_skill_pool]
        user_set = set(clean_techs)

        matched_skills = [item for item in skill_pool if item["skill"] in user_set]
        missing_skills = [item for item in skill_pool if item["skill"] not in user_set]

        core_pool = skill_pool[:10]
        core_matched = sum(1 for item in core_pool if item["skill"] in user_set)
        coverage_ratio = round((core_matched / len(core_pool)) * 100.0, 1) if core_pool else 0.0

        return {
            "role": target_role,
            "score": base_score,
            "job_count": stats.get("job_count", 0),
            "coverage_ratio": coverage_ratio,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "in_model": target_role in self.model_role_to_idx,
        }