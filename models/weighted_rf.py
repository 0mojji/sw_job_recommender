from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from typing import Iterable
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(__file__).resolve().parent
for p in (str(BASE_DIR), str(MODELS_DIR)):
    if p not in sys.path:
        sys.path.append(p)

from analysis.normalizer import load_csv, normalize_tech_list, parse_pipe, print_result_table

try:
    from models.weighted import WeightedMatcher
except ImportError:
    from weighted import WeightedMatcher


class RoleWeightVectorizer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        role_weights: dict[str, dict[str, float]] | None = None,
        roles: list[str] | None = None,
        min_weight: float = 0.05,
    ):
        self.role_weights = role_weights
        self.roles = roles
        self.min_weight = min_weight

    def fit(self, X: Iterable[list[str]], y=None):
        self.tfidf_ = TfidfVectorizer(
            tokenizer=lambda x: x, lowercase=False, token_pattern=None
        )
        self.tfidf_.fit(X)
        w_map = self.role_weights or {}
        self.active_roles_ = sorted(self.roles) if self.roles else sorted(w_map.keys())
        return self

    def transform(self, X: Iterable[list[str]]):
        docs = list(X)
        tfidf_mat = self.tfidf_.transform(docs)
        w_map = self.role_weights or {}

        if not self.active_roles_:
            return tfidf_mat

        weight_rows = []
        for techs in docs:
            if not techs:
                weight_rows.append([0.0] * (len(self.active_roles_) * 3))
                continue

            sums = [
                sum(w_map.get(role, {}).get(t, self.min_weight) for t in techs)
                for role in self.active_roles_
            ]
            maxs = [
                max((w_map.get(role, {}).get(t, self.min_weight) for t in techs), default=0.0)
                for role in self.active_roles_
            ]
            total_sum = sum(sums)
            ratios = [s / total_sum if total_sum > 0 else 0.0 for s in sums]
            weight_rows.append(sums + maxs + ratios)

        weight_mat = csr_matrix(np.asarray(weight_rows, dtype=np.float64))
        return hstack([tfidf_mat, weight_mat]).tocsr()


class WeightedRandomForestMatcher:
    def __init__(
        self,
        jobs_path: str | Path | None = None,
        single_jobs_path: str | Path | None = None,
        n_estimators: int = 300,
        weight_blend: float = 0.7,
    ):
        self.jobs_path = Path(jobs_path) if jobs_path else BASE_DIR / "data" / "filtering_jobs.csv"
        self.single_jobs_path = (
            Path(single_jobs_path) if single_jobs_path else BASE_DIR / "data" / "single_role_jobs.csv"
        )
        self.n_estimators = n_estimators
        self.weight_blend = weight_blend

        self.jobs_df = load_csv(self.jobs_path)
        self.jobs_df["parsed_roles"] = self.jobs_df["모집분야"].apply(parse_pipe)
        self.jobs_df["parsed_techs"] = self.jobs_df["기술스택"].apply(
            lambda x: normalize_tech_list(parse_pipe(x))
        )

        self.weighted_model = WeightedMatcher(
            jobs_path=self.jobs_path, single_jobs_path=self.single_jobs_path
        )
        self.valid_techs: set[str] = {
            tech for techs in self.jobs_df["parsed_techs"] for tech in techs
        }

        role_weights = dict(getattr(self.weighted_model, "role_weights_", {}) or {})
        min_weight = getattr(self.weighted_model, "MIN_WEIGHT", 0.05)

        if self.single_jobs_path.exists():
            train_df = load_csv(self.single_jobs_path)
            train_df["role_list"] = train_df["모집분야"].apply(parse_pipe)
            train_df["tech_list"] = train_df["기술스택"].apply(
                lambda x: normalize_tech_list(parse_pipe(x))
            )
            train_df = train_df[
                (train_df["role_list"].map(len) > 0) & (train_df["tech_list"].map(len) > 0)
            ].copy()
            train_df["primary_role"] = train_df["role_list"].apply(lambda r: r[0])
            train_df = train_df[["primary_role", "tech_list"]].copy()
        else:
            train_df = pd.DataFrame(columns=["primary_role", "tech_list"])

        # 단일 직무 표본이 부족(< 5)한 직무는 전체 공고(filtering_jobs.csv)에서 보충
        all_jobs_roles = {
            role
            for roles, techs in zip(self.jobs_df["parsed_roles"], self.jobs_df["parsed_techs"])
            if techs
            for role in roles
        }
        base_counts = train_df["primary_role"].value_counts().to_dict()
        extra_rows = []
        for role in sorted(all_jobs_roles):
            cur_cnt = base_counts.get(role, 0)
            if cur_cnt < 5:
                matched = self.jobs_df[
                    self.jobs_df["parsed_roles"].apply(lambda rs: role in rs)
                    & (self.jobs_df["parsed_techs"].map(len) > 0)
                ]
                if self.single_jobs_path.exists() and cur_cnt > 0:
                    source_rows = matched[matched["parsed_roles"].map(len) > 1]
                else:
                    source_rows = matched

                for techs in source_rows["parsed_techs"]:
                    extra_rows.append({"primary_role": role, "tech_list": techs})

        if extra_rows:
            train_df = pd.concat([train_df, pd.DataFrame(extra_rows)], ignore_index=True)

        role_counts = train_df["primary_role"].value_counts()
        keep_roles = set(role_counts[role_counts >= 1].index)
        train_df = train_df[train_df["primary_role"].isin(keep_roles)].reset_index(drop=True)

        self.valid_roles: set[str] = set(self.weighted_model.valid_roles) | keep_roles

        # weighted_model에 가중치가 없는 보충 직무는 fallback 가중치로 채움
        fallback_weights = self._build_fallback_weights(train_df)
        for role in keep_roles:
            if not role_weights.get(role):
                role_weights[role] = fallback_weights.get(role, {})

        self.vectorizer = RoleWeightVectorizer(
            role_weights=role_weights,
            roles=sorted(keep_roles),
            min_weight=min_weight,
        )
        self.clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

        X_train = self.vectorizer.fit_transform(train_df["tech_list"].tolist())
        y_train = train_df["primary_role"].tolist()
        self.clf.fit(X_train, y_train)

    @staticmethod
    def _build_fallback_weights(df: pd.DataFrame) -> dict[str, dict[str, float]]:
        role_tech_counts: dict[str, Counter] = {}
        global_counts: Counter = Counter()
        for _, row in df.iterrows():
            role = row["primary_role"]
            techs = set(row["tech_list"])
            role_tech_counts.setdefault(role, Counter()).update(techs)
            global_counts.update(techs)

        weights: dict[str, dict[str, float]] = {}
        for role, counts in role_tech_counts.items():
            total_role = sum(counts.values()) or 1
            weights[role] = {
                tech: round((cnt / total_role) * np.log1p(len(df) / (global_counts[tech] + 1)), 4)
                for tech, cnt in counts.items()
            }
        return weights

    def predict_role(self, tech_list: Iterable[str]) -> str:
        norm_techs = normalize_tech_list(tech_list)
        if not norm_techs:
            return ""
        vec = self.vectorizer.transform([norm_techs])
        return str(self.clf.predict(vec)[0])

    def _role_probability(self, tech_list: list[str], target_role: str) -> float:
        if not tech_list or target_role not in self.clf.classes_:
            return 0.0
        vec = self.vectorizer.transform([tech_list])
        probs = self.clf.predict_proba(vec)[0]
        idx = list(self.clf.classes_).index(target_role)
        return float(probs[idx]) * 100.0

    def score_job(self, job_techs: list[str], target_role: str, user_tech_set: set[str]) -> dict | None:
        if target_role not in self.valid_roles or not job_techs:
            return None

        w_res = self.weighted_model.score_job(job_techs, target_role, user_tech_set)
        if w_res is None:
            return None

        if not w_res["matched"]:
            return {
                "score": 0.0,
                "matched": [],
                "missing": w_res["missing"],
            }

        rf_prob = self._role_probability(sorted(user_tech_set), target_role)
        final_score = round(
            (w_res["score"] * self.weight_blend) + (rf_prob * (1.0 - self.weight_blend)),
            1,
        )

        return {
            "score": final_score,
            "matched": w_res["matched"],
            "missing": w_res["missing"],
        }

    def recommend(self, target_role: str, user_techs: Iterable[str], top_n: int = 10) -> pd.DataFrame:
        target_role = target_role.strip()
        if target_role not in self.valid_roles:
            return pd.DataFrame()

        user_tech_set = set(normalize_tech_list(user_techs)) & self.valid_techs
        if not user_tech_set:
            return pd.DataFrame()

        target_jobs = self.jobs_df[
            self.jobs_df["parsed_roles"].apply(lambda roles: target_role in roles)
        ]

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
    model = WeightedRandomForestMatcher()
    role_counts = Counter(role for roles in model.jobs_df["parsed_roles"] for role in roles)
    top_roles = [role for role, _ in role_counts.most_common(5)]

    print(
        f"[WeightedRandomForestMatcher 로드 완료] 추천 대상 공고: {len(model.jobs_df)}건 | "
        f"직무: {len(model.valid_roles)}개 | 등록 기술스택: {len(model.valid_techs)}개"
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