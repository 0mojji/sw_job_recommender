from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from analysis.normalizer import load_csv, normalize_tech, normalize_tech_list, parse_pipe, print_result_table


class WeightedMatcher:
    MIN_WEIGHT = 0.05

    def __init__(
        self,
        jobs_path: str | Path | None = None,
        single_jobs_path: str | Path | None = None,
        weights_path: str | Path | None = None,
    ):
        self.jobs_path = Path(jobs_path) if jobs_path else BASE_DIR / "data" / "filtering_jobs.csv"
        self.single_jobs_path = (
            Path(single_jobs_path) if single_jobs_path else BASE_DIR / "data" / "single_role_jobs.csv"
        )
        self.weights_path = Path(weights_path) if weights_path else BASE_DIR / "data" / "tech_weights.csv"

        self.jobs_df = load_csv(self.jobs_path)
        self.jobs_df["parsed_roles"] = self.jobs_df["모집분야"].apply(parse_pipe)
        self.jobs_df["parsed_techs"] = self.jobs_df["기술스택"].apply(
            lambda x: normalize_tech_list(parse_pipe(x))
        )

        self.role_weights_: dict[str, dict[str, float]] = self._build_role_weights()

        job_roles = {role for roles in self.jobs_df["parsed_roles"] for role in roles}
        self.valid_roles: set[str] = job_roles & set(self.role_weights_.keys())
        self.valid_techs: set[str] = {
            tech for techs in self.jobs_df["parsed_techs"] for tech in techs
        }

    def _build_role_weights(self) -> dict[str, dict[str, float]]:
        if self.weights_path.exists():
            w_df = load_csv(self.weights_path)
            role_col = next((c for c in ("모집분야", "직무", "role") if c in w_df.columns), None)
            tech_col = next((c for c in ("기술스택", "기술", "tech") if c in w_df.columns), None)
            val_col = next(
                (c for c in ("가중치", "weight", "score", "점수", "tfidf") if c in w_df.columns), None
            )
            if role_col and tech_col and val_col:
                loaded: dict[str, dict[str, float]] = {}
                for _, row in w_df.iterrows():
                    role = str(row[role_col]).strip()
                    tech = normalize_tech(str(row[tech_col]))
                    weight = max(float(row[val_col]), self.MIN_WEIGHT)
                    if role and tech:
                        loaded.setdefault(role, {})[tech] = weight
                if loaded:
                    return loaded

        source_path = self.single_jobs_path if self.single_jobs_path.exists() else self.jobs_path
        raw_df = load_csv(source_path)

        if source_path == self.single_jobs_path:
            raw_df["true_role"] = raw_df["모집분야"].astype(str).str.strip()
            raw_df["tech_list"] = raw_df["기술스택"].apply(
                lambda x: normalize_tech_list(parse_pipe(x))
            )
            train_df = raw_df[raw_df["tech_list"].map(len) > 0].reset_index(drop=True)
        else:
            rows = []
            for _, row in raw_df.iterrows():
                techs = normalize_tech_list(parse_pipe(row.get("기술스택", "")))
                if not techs:
                    continue
                for role in parse_pipe(row.get("모집분야", "")):
                    rows.append({"true_role": role, "tech_list": techs})
            train_df = pd.DataFrame(rows).reset_index(drop=True)

        vectorizer = TfidfVectorizer(tokenizer=lambda x: x, lowercase=False, token_pattern=None)
        X = vectorizer.fit_transform(train_df["tech_list"])
        vocab = vectorizer.get_feature_names_out()

        role_weights: dict[str, dict[str, float]] = {}
        for role, group in train_df.groupby("true_role"):
            pos_indices = group.index.tolist()
            mean_vec = np.asarray(X[pos_indices].mean(axis=0)).ravel()
            role_weights[str(role)] = {
                tech: round(float(score) + self.MIN_WEIGHT, 4)
                for tech, score in zip(vocab, mean_vec)
            }

        return role_weights

    def _get_role_weight_map(self, target_role: str) -> dict[str, float]:
        return self.role_weights_.get(target_role, {})

    def predict_role(self, tech_list: Iterable[str]) -> str:
        norm_techs = normalize_tech_list(tech_list)
        if not norm_techs or not self.role_weights_:
            return ""
        best_role = ""
        best_score = -1.0
        for role, w_map in self.role_weights_.items():
            score = sum(w_map.get(t, self.MIN_WEIGHT) for t in norm_techs)
            if score > best_score:
                best_score = score
                best_role = role
        return best_role

    def score_job(self, job_techs: list[str], target_role: str, user_tech_set: set[str]) -> dict | None:
        if target_role not in self.valid_roles or not job_techs:
            return None

        w_map = self._get_role_weight_map(target_role)
        total_weight = sum(w_map.get(t, self.MIN_WEIGHT) for t in job_techs)
        if total_weight <= 0:
            return None

        matched = sorted(
            [t for t in job_techs if t in user_tech_set],
            key=lambda t: w_map.get(t, self.MIN_WEIGHT),
            reverse=True,
        )
        missing = sorted(
            [t for t in job_techs if t not in user_tech_set],
            key=lambda t: w_map.get(t, self.MIN_WEIGHT),
            reverse=True,
        )

        if not matched:
            return {"score": 0.0, "matched": [], "missing": missing}

        matched_weight = sum(w_map.get(t, self.MIN_WEIGHT) for t in matched)
        score = round((matched_weight / total_weight) * 100.0, 1)

        return {
            "score": score,
            "matched": matched,
            "missing": missing,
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
    model = WeightedMatcher()
    role_counts = Counter(role for roles in model.jobs_df["parsed_roles"] for role in roles)
    top_roles = [role for role, _ in role_counts.most_common(5)]

    print(
        f"[WeightedMatcher 로드 완료] 추천 대상 공고: {len(model.jobs_df)}건 | "
        f"직무: {len(model.valid_roles)}개 | 등록 기술스택: {len(model.valid_techs)}개"
    )
    print(f"주요 모집분야: {', '.join(top_roles)}\n")

    target_role = input("희망 직무 입력: ").strip()
    if target_role not in model.valid_roles:
        print(f"'{target_role}' 직무의 공고가 없거나 가중치가 산출되지 않은 직무입니다.")
    else:
        w_map = model._get_role_weight_map(target_role)
        top_weighted_techs = [
            f"{t}({w:.2f})"
            for t, w in sorted(w_map.items(), key=lambda item: item[1], reverse=True)[:10]
            if t in model.valid_techs
        ]
        print(f"[{target_role} 가중치 상위 기술스택]: {', '.join(top_weighted_techs)}")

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