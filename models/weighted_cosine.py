from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(__file__).resolve().parent
for p in (str(BASE_DIR), str(MODELS_DIR)):
    if p not in sys.path:
        sys.path.append(p)

from analysis.normalizer import load_csv, normalize_tech_list, parse_pipe, print_result_table

try:
    from models.logistic import LogisticMatcher
    from models.weighted import WeightedMatcher
except ImportError:
    from logistic import LogisticMatcher
    from weighted import WeightedMatcher


class WeightedCosineMatcher:
    def __init__(
        self,
        jobs_path: str | Path | None = None,
        single_jobs_path: str | Path | None = None,
        main_type: str = "weighted",
        main_weight: float = 0.6,
        cosine_weight: float = 0.4,
    ):
        self.jobs_path = Path(jobs_path) if jobs_path else BASE_DIR / "data" / "filtering_jobs.csv"
        self.single_jobs_path = (
            Path(single_jobs_path) if single_jobs_path else BASE_DIR / "data" / "single_role_jobs.csv"
        )

        total_w = main_weight + cosine_weight
        if total_w <= 0:
            raise ValueError("가중치 합계는 0보다 커야 합니다.")
        self.main_weight = main_weight / total_w
        self.cosine_weight = cosine_weight / total_w

        self.jobs_df = load_csv(self.jobs_path)
        self.jobs_df["parsed_roles"] = self.jobs_df["모집분야"].apply(parse_pipe)
        self.jobs_df["parsed_techs"] = self.jobs_df["기술스택"].apply(
            lambda x: normalize_tech_list(parse_pipe(x))
        )

        self.main_type = main_type.lower().strip()
        if self.main_type == "logistic":
            self.main_model = LogisticMatcher(
                jobs_path=self.jobs_path, single_jobs_path=self.single_jobs_path
            )
        else:
            self.main_type = "weighted"
            self.main_model = WeightedMatcher(
                jobs_path=self.jobs_path, single_jobs_path=self.single_jobs_path
            )

        valid_docs = [techs for techs in self.jobs_df["parsed_techs"] if len(techs) > 0]
        self.tfidf_vectorizer = TfidfVectorizer(
            tokenizer=lambda x: x, lowercase=False, token_pattern=None
        )
        self.tfidf_vectorizer.fit(valid_docs)

        self.centroid_roles, self.centroid_matrix = self._build_role_centroids()
        self.valid_roles: set[str] = self.main_model.valid_roles
        self.valid_techs: set[str] = {
            tech for techs in self.jobs_df["parsed_techs"] for tech in techs
        }

    def _build_role_centroids(self) -> tuple[list[str], np.ndarray]:
        source_path = self.single_jobs_path if self.single_jobs_path.exists() else self.jobs_path
        raw_df = load_csv(source_path)
        role_docs: dict[str, list[list[str]]] = {}
        for _, row in raw_df.iterrows():
            techs = normalize_tech_list(parse_pipe(row.get("기술스택", "")))
            if not techs:
                continue
            for role in parse_pipe(row.get("모집분야", "")):
                role_docs.setdefault(role, []).append(techs)

        roles = sorted(role_docs.keys())
        centroids = []
        for role in roles:
            mat = self.tfidf_vectorizer.transform(role_docs[role])
            centroids.append(np.asarray(mat.mean(axis=0)).ravel())
        return roles, np.vstack(centroids) if centroids else np.empty((0, 0))

    def predict_role(self, tech_list: Iterable[str]) -> str:
        norm_techs = normalize_tech_list(tech_list)
        if not norm_techs or not self.centroid_roles:
            return ""

        user_vec = self.tfidf_vectorizer.transform([norm_techs])
        cos_sims = cosine_similarity(user_vec, self.centroid_matrix).ravel()

        if self.main_type == "logistic" and hasattr(self.main_model, "clf"):
            clf_vec = self.main_model.vectorizer.transform([norm_techs])
            probs = self.main_model.clf.predict_proba(clf_vec).ravel()
            prob_map = dict(zip(self.main_model.clf.classes_, probs))
            main_scores = np.array([prob_map.get(r, 0.0) for r in self.centroid_roles])
        else:
            w_map_all = getattr(self.main_model, "role_weights_", {})
            min_w = getattr(self.main_model, "MIN_WEIGHT", 0.05)
            raw_scores = np.array([
                sum(w_map_all.get(r, {}).get(t, min_w) for t in norm_techs)
                for r in self.centroid_roles
            ])
            max_s = raw_scores.max()
            main_scores = raw_scores / max_s if max_s > 0 else raw_scores

        final_scores = (self.main_weight * main_scores) + (self.cosine_weight * cos_sims)
        return self.centroid_roles[int(np.argmax(final_scores))]

    def _cosine_score(self, job_techs: list[str], user_tech_list: list[str]) -> float:
        if not job_techs or not user_tech_list:
            return 0.0
        vecs = self.tfidf_vectorizer.transform([user_tech_list, job_techs])
        sim = float(cosine_similarity(vecs[0:1], vecs[1:2])[0][0])
        return sim * 100.0

    def score_job(self, job_techs: list[str], target_role: str, user_tech_set: set[str]) -> dict | None:
        if target_role not in self.valid_roles or not job_techs:
            return None

        main_res = self.main_model.score_job(job_techs, target_role, user_tech_set)
        if main_res is None:
            return None

        if not main_res["matched"]:
            return {
                "score": 0.0,
                "matched": [],
                "missing": main_res["missing"],
            }

        cos_score = self._cosine_score(job_techs, sorted(user_tech_set))
        final_score = round(
            (main_res["score"] * self.main_weight) + (cos_score * self.cosine_weight),
            1,
        )

        return {
            "score": final_score,
            "matched": main_res["matched"],
            "missing": main_res["missing"],
        }

    def recommend(self, target_role: str, user_techs: Iterable[str], top_n: int = 10) -> pd.DataFrame:
        target_role = target_role.strip()
        if target_role not in self.valid_roles:
            return pd.DataFrame()

        user_tech_set = set(normalize_tech_list(user_techs)) & self.valid_techs
        if not user_tech_set:
            return pd.DataFrame()

        target_jobs = self.jobs_df[self.jobs_df["parsed_roles"].apply(lambda roles: target_role in roles)]

        results = []
        for _, row in target_jobs.iterrows():
            res = self.score_job(row["parsed_techs"], target_role, user_tech_set)
            if res is None:
                continue

            results.append({
                "기업명": row.get("기업명", row.get("회사명", "")),
                "공고제목": row.get("공고제목", row.get("제목", "")),
                "매칭률(%)": res["score"],
                "일치_개수": len(res["matched"]),
                "일치_기술스택": ", ".join(res["matched"]),
                "부족_기술스택": ", ".join(res["missing"]),
            })

        result_df = pd.DataFrame(results)
        if result_df.empty:
            return result_df

        return (
            result_df.sort_values(by=["매칭률(%)", "일치_개수"], ascending=[False, False])
            .drop(columns=["일치_개수"])
            .head(top_n)
            .reset_index(drop=True)
        )


if __name__ == "__main__":
    model = WeightedCosineMatcher(main_type="weighted", main_weight=0.6, cosine_weight=0.4)
    role_counts = Counter(role for roles in model.jobs_df["parsed_roles"] for role in roles)
    top_roles = [role for role, _ in role_counts.most_common(5)]

    print(
        f"[WeightedCosineMatcher 로드 완료] 추천 대상 공고: {len(model.jobs_df)}건 | "
        f"직무: {len(model.valid_roles)}개 | 등록 기술스택: {len(model.valid_techs)}개"
    )
    print(
        f"결합 구성: WeightedMatcher({model.main_weight:.0%}) + "
        f"TF-IDF 코사인 유사도({model.cosine_weight:.0%})"
    )
    print(f"주요 모집분야: {', '.join(top_roles)}\n")

    target_role = input("희망 직무 입력: ").strip()
    if target_role not in model.valid_roles:
        print(f"'{target_role}' 직무의 공고가 없거나 학습되지 않은 직무입니다.")
    else:
        role_subset = model.jobs_df[model.jobs_df["parsed_roles"].apply(lambda r: target_role in r)]
        role_tech_counts = Counter(t for techs in role_subset["parsed_techs"] for t in techs)
        top_role_techs = [t for t, _ in role_tech_counts.most_common(10)]
        print(f"[{target_role} 주요 기술스택]: {', '.join(top_role_techs)}")

        raw_techs = input("보유 기술스택 입력 (쉼표로 구분): ").strip()
        std_user_techs = normalize_tech_list(raw_techs.split(","))

        valid_input = [t for t in std_user_techs if t in model.valid_techs]
        invalid_input = [t for t in std_user_techs if t not in model.valid_techs]

        if invalid_input:
            print(f"[경고] 등록되지 않은 기술스택 제외됨: {', '.join(invalid_input)}")

        if not valid_input:
            print("유효한 기술스택이 없습니다. 등록된 기술스택명을 정확히 입력해 주세요.")
        else:
            print(f"적용된 표준 기술스택: {valid_input}\n")
            result_df = model.recommend(target_role, valid_input, top_n=10)
            print("[매칭 결과]")
            print_result_table(result_df)