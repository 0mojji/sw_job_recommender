from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from typing import Iterable
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from analysis.normalizer import load_csv, normalize_tech_list, parse_pipe, print_result_table


class RandomForestMatcher:
    def __init__(
        self,
        jobs_path: str | Path | None = None,
        single_jobs_path: str | Path | None = None,
    ):
        self.jobs_path = Path(jobs_path) if jobs_path else BASE_DIR / "data" / "filtering_jobs.csv"
        self.single_jobs_path = (
            Path(single_jobs_path) if single_jobs_path else BASE_DIR / "data" / "single_role_jobs.csv"
        )

        self.jobs_df = load_csv(self.jobs_path)
        self.jobs_df["parsed_roles"] = self.jobs_df["모집분야"].apply(parse_pipe)
        self.jobs_df["parsed_techs"] = self.jobs_df["기술스택"].apply(
            lambda x: normalize_tech_list(parse_pipe(x))
        )

        self.vectorizer = TfidfVectorizer(tokenizer=lambda x: x, lowercase=False, token_pattern=None)
        self.clf = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        self._fit_classifier()

        self.class_to_idx: dict[str, int] = {
            str(role): idx for idx, role in enumerate(self.clf.classes_)
        }
        job_roles = {role for roles in self.jobs_df["parsed_roles"] for role in roles}
        self.valid_roles: set[str] = job_roles & set(self.class_to_idx.keys())
        self.valid_techs: set[str] = {
            tech for techs in self.jobs_df["parsed_techs"] for tech in techs
        }

    def _fit_classifier(self) -> None:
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

        X = self.vectorizer.fit_transform(train_df["tech_list"])
        y = train_df["true_role"].to_numpy()
        self.clf.fit(X, y)

    def score_job(self, job_techs: list[str], target_role: str, user_tech_set: set[str]) -> dict | None:
        if target_role not in self.valid_roles or not job_techs:
            return None

        matched = [t for t in job_techs if t in user_tech_set]
        missing = [t for t in job_techs if t not in user_tech_set]

        if not matched:
            return {"score": 0.0, "matched": [], "missing": missing}

        role_idx = self.class_to_idx[target_role]

        matched_vec = self.vectorizer.transform([matched])
        matched_probs = self.clf.predict_proba(matched_vec)[0]
        max_prob = float(matched_probs.max())
        rf_match_score = (float(matched_probs[role_idx]) / max_prob * 100.0) if max_prob > 0 else 0.0

        job_vec = self.vectorizer.transform([job_techs])
        job_probs = self.clf.predict_proba(job_vec)[0]
        job_role_score = float(job_probs[role_idx]) * 100.0

        vocab = self.vectorizer.vocabulary_
        job_row = job_vec.toarray()[0]
        total_tfidf = float(job_row.sum())
        matched_tfidf = float(sum(job_row[vocab[t]] for t in set(matched) if t in vocab))
        coverage_score = (matched_tfidf / total_tfidf * 100.0) if total_tfidf > 0 else 0.0

        score = round(
            (coverage_score * 0.5) + (rf_match_score * 0.3) + (job_role_score * 0.2),
            1,
        )

        return {
            "score": min(score, 100.0),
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
    model = RandomForestMatcher()
    role_counts = Counter(role for roles in model.jobs_df["parsed_roles"] for role in roles)
    top_roles = [role for role, _ in role_counts.most_common(5)]

    print(
        f"[RandomForestMatcher 로드 완료] 추천 대상 공고: {len(model.jobs_df)}건 | "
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