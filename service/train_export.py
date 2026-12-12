from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import joblib

SERVICE_DIR = Path(__file__).resolve().parent
BASE_DIR = SERVICE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.weighted_rf import WeightedRandomForestMatcher
from service.recommender_service import identity_tokenizer


def build_role_skill_stats(jobs_df, roles: list[str], top_k: int = 30) -> dict[str, dict]:
    """직무별 공고 수와 핵심 기술 스택 출현 빈도(%)를 집계."""
    stats: dict[str, dict] = {}
    for role in roles:
        subset = jobs_df[jobs_df["parsed_roles"].apply(lambda rs: role in rs)]
        job_count = int(len(subset))
        counter = Counter()
        for techs in subset["parsed_techs"]:
            counter.update(set(techs))

        skills = [
            {
                "skill": tech,
                "count": int(cnt),
                "ratio": round((cnt / job_count) * 100.0, 1) if job_count > 0 else 0.0,
            }
            for tech, cnt in counter.most_common(top_k)
        ]
        stats[role] = {"job_count": job_count, "skills": skills}
    return stats


def main() -> None:
    print("[1/3] WeightedRandomForestMatcher 학습 중...")
    matcher = WeightedRandomForestMatcher()

    # joblib 직렬화 호환을 위해 lambda 토크나이저를 일반 함수로 교체
    if hasattr(matcher.vectorizer, "tfidf_"):
        matcher.vectorizer.tfidf_.tokenizer = identity_tokenizer

    # 웹 서비스 단건 추론 안정성 및 속도 확보
    matcher.clf.n_jobs = 1

    roles = [str(r) for r in matcher.clf.classes_]
    valid_techs = sorted(matcher.valid_techs)

    global_tech_counts = Counter(
        tech for techs in matcher.jobs_df["parsed_techs"] for tech in set(techs)
    )
    popular_techs = [tech for tech, _ in global_tech_counts.most_common(15)]

    print("[2/3] 직무별 핵심 기술 통계 집계 중...")
    role_skill_stats = build_role_skill_stats(matcher.jobs_df, roles, top_k=30)

    bundle = {
        "model_name": "WeightedRandomForestMatcher",
        "vectorizer": matcher.vectorizer,
        "clf": matcher.clf,
        "roles": roles,
        "valid_techs": valid_techs,
        "popular_techs": popular_techs,
        "role_skill_stats": role_skill_stats,
    }

    out_dir = SERVICE_DIR / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model_bundle.joblib"

    print("[3/3] 모델 번들 저장 중...")
    joblib.dump(bundle, out_path, compress=3)

    print(
        f"완료: {out_path}\n"
        f"- 모델: {bundle['model_name']}\n"
        f"- 학습 직무: {len(roles)}개 ({', '.join(roles[:5])}...)\n"
        f"- 등록 기술스택: {len(valid_techs)}개"
    )


if __name__ == "__main__":
    main()