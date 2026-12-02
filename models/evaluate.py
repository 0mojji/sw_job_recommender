from __future__ import annotations

import os
import warnings

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.simplefilter("ignore")
warnings.filterwarnings("ignore", category=UserWarning)

import importlib.util
import inspect
from pathlib import Path
import sys
import time
import unicodedata
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(__file__).resolve().parent
for p in (str(BASE_DIR), str(MODELS_DIR)):
    if p not in sys.path:
        sys.path.append(p)

from analysis.normalizer import load_csv, normalize_tech_list, parse_pipe

TOP_K_LIST = (3, 5)


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(text))


def _pad_text(text: str, width: int, align: str = "left") -> str:
    pad = max(0, width - _display_width(text))
    return (" " * pad + text) if align == "right" else (text + " " * pad)


def print_metric_table(df: pd.DataFrame, separator_after_rows: int = 0) -> None:
    cols = list(df.columns)
    rows_str = [[str(row[col]) for col in cols] for _, row in df.iterrows()]
    col_widths = [
        max(_display_width(col), *(_display_width(r[i]) for r in rows_str))
        for i, col in enumerate(cols)
    ]

    header = " | ".join(_pad_text(col, col_widths[i]) for i, col in enumerate(cols))
    divider = "-+-".join("-" * w for w in col_widths)
    print(header)
    print(divider)

    for row_idx, r in enumerate(rows_str, start=1):
        line = " | ".join(
            _pad_text(r[i], col_widths[i], align="right" if i > 2 else "left")
            for i in range(len(cols))
        )
        print(line)
        if separator_after_rows > 0 and row_idx == separator_after_rows:
            print(divider)


def resolve_model_path(raw_path: str) -> Path:
    cleaned = raw_path.strip().strip('"').strip("'")
    candidates = [
        Path(cleaned),
        Path.cwd() / cleaned,
        BASE_DIR / cleaned,
        MODELS_DIR / cleaned,
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {raw_path}")


def load_matcher_from_file(file_path: Path):
    module_name = f"dynamic_eval_{file_path.stem}_{int(time.time() * 1000)}"
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"모듈을 로드할 수 없습니다: {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    target_cls = None
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ == module.__name__ and any(
            hasattr(obj, attr) for attr in ("recommend", "predict_role", "predict", "clf")
        ):
            target_cls = obj
            break

    if target_cls is None:
        raise AttributeError(f"'{file_path.name}' 안에 평가 가능한 모델 클래스가 없습니다.")

    return target_cls()


def load_eval_dataset(eval_jobs_path: Path) -> tuple[pd.DataFrame, list[set[str]], list[str]]:
    raw_df = load_csv(eval_jobs_path)
    raw_df["role_list"] = raw_df["모집분야"].apply(
        lambda x: [r.strip() for r in parse_pipe(x) if r.strip()]
    )
    raw_df["tech_list"] = raw_df["기술스택"].apply(lambda x: normalize_tech_list(parse_pipe(x)))
    df = raw_df[(raw_df["role_list"].map(len) > 0) & (raw_df["tech_list"].map(len) > 0)].copy()
    df["primary_role"] = df["role_list"].apply(lambda roles: roles[0])

    role_counts = df["primary_role"].value_counts()
    valid_roles = set(role_counts[role_counts >= 5].index)
    df = df[df["primary_role"].isin(valid_roles)].reset_index(drop=True)

    true_role_sets = [{r for r in roles if r in valid_roles} for roles in df["role_list"]]
    classes = sorted(valid_roles)
    return df, true_role_sets, classes


def _call_recommend_safely(model, train_df: pd.DataFrame, techs: list[str], max_k: int):
    rec_fn = getattr(model, "recommend")
    sig = inspect.signature(rec_fn)
    params = [
        p for p in sig.parameters.values()
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]

    kwargs = {}
    positional_needed = []
    for p in params:
        name_l = p.name.lower()
        if any(tok in name_l for tok in ("top", "limit")) or name_l in ("k", "n"):
            kwargs[p.name] = max_k
        elif p.default is inspect.Parameter.empty:
            positional_needed.append(p.name.lower())

    if len(positional_needed) >= 2:
        if any(tok in positional_needed[0] for tok in ("tech", "user", "skill")):
            return rec_fn(techs, train_df, **kwargs)
        try:
            return rec_fn(train_df, techs, **kwargs)
        except TypeError:
            return rec_fn(techs, train_df, **kwargs)
    if len(positional_needed) == 1:
        if any(tok in positional_needed[0] for tok in ("df", "job", "data")):
            return rec_fn(train_df, **kwargs)
        return rec_fn(techs, **kwargs)

    try:
        return rec_fn(techs, **kwargs)
    except TypeError:
        return rec_fn(train_df, techs, **kwargs)


def _split_role_tokens(value) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    return [r.strip() for r in parse_pipe(text) if r.strip()]


def _extract_ranked_roles(
    model,
    estimator,
    vectorizer,
    train_df: pd.DataFrame,
    techs: list[str],
    classes: list[str],
    max_k: int,
) -> list[str]:
    ranked: list[str] = []

    if estimator is not None and vectorizer is not None:
        X = vectorizer.transform([techs])
        if hasattr(estimator, "predict_proba"):
            probs = estimator.predict_proba(X)[0]
            model_classes = list(getattr(estimator, "classes_", classes))
            order = np.argsort(probs)[::-1]
            ranked = [str(model_classes[idx]) for idx in order]
        else:
            pred = estimator.predict(X)[0]
            ranked = [str(pred)]
    elif hasattr(model, "predict_proba_role") and callable(getattr(model, "predict_proba_role")):
        scores = model.predict_proba_role(techs)
        if isinstance(scores, dict):
            ranked = [
                str(r)
                for r, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)
            ]
    elif hasattr(model, "recommend") and callable(getattr(model, "recommend")):
        try:
            recs = _call_recommend_safely(model, train_df, techs, max_k)
        except Exception:
            recs = None

        if isinstance(recs, pd.DataFrame):
            for col in ("role", "직무", "모집분야", "primary_role"):
                if col in recs.columns:
                    for v in recs[col].dropna().tolist():
                        ranked.extend(_split_role_tokens(v))
                    break
        elif isinstance(recs, dict):
            ranked = [
                str(r)
                for r, _ in sorted(recs.items(), key=lambda item: item[1], reverse=True)
            ]
        elif isinstance(recs, (list, tuple)):
            for item in recs:
                if isinstance(item, dict):
                    role = item.get("role") or item.get("직무") or item.get("모집분야")
                    ranked.extend(_split_role_tokens(role))
                elif isinstance(item, (list, tuple)) and item:
                    ranked.extend(_split_role_tokens(item[0]))
                elif item:
                    ranked.extend(_split_role_tokens(item))

    if not ranked:
        if hasattr(model, "predict_role") and callable(getattr(model, "predict_role")):
            pred = model.predict_role(techs)
            if pred:
                ranked = [str(pred)]
        elif hasattr(model, "predict") and callable(getattr(model, "predict")):
            pred = model.predict(techs)
            if pred:
                ranked = [str(pred)]

    deduped: list[str] = []
    seen: set[str] = set()
    for role in ranked:
        if role not in seen:
            seen.add(role)
            deduped.append(role)
        if len(deduped) >= max_k:
            break
    return deduped


def compute_theoretical_max_metrics(
    true_sets: list[set[str]],
    k: int,
) -> dict[str, str]:
    """모든 공고에서 정답 직무를 하나도 놓치지 않고 최대로 맞혔을 때의 이론상 상한선."""
    n_samples = len(true_sets)
    if n_samples == 0:
        return {
            "정확도(%)": "0.00",
            "정밀도(%)": "0.00",
            "재현율(%)": "0.00",
            "F1 스코어(%)": "0.00",
            "가중 F1(%)": "-",
        }

    hits = 0
    max_precs: list[float] = []
    max_recs: list[float] = []
    max_f1s: list[float] = []

    for true_set in true_sets:
        r_cnt = len(true_set)
        matched_cnt = min(r_cnt, k)
        if matched_cnt > 0:
            hits += 1
        p_i = matched_cnt / k
        r_i = (matched_cnt / r_cnt) if r_cnt > 0 else 0.0
        f1_i = (2.0 * p_i * r_i / (p_i + r_i)) if (p_i + r_i) > 0.0 else 0.0

        max_precs.append(p_i)
        max_recs.append(r_i)
        max_f1s.append(f1_i)

    return {
        "정확도(%)": f"{(hits / n_samples) * 100.0:.2f}",
        "정밀도(%)": f"{float(np.mean(max_precs)) * 100.0:.2f}",
        "재현율(%)": f"{float(np.mean(max_recs)) * 100.0:.2f}",
        "F1 스코어(%)": f"{float(np.mean(max_f1s)) * 100.0:.2f}",
        "가중 F1(%)": "-",
    }


def compute_topk_metrics(
    topk_preds: list[list[str]],
    true_sets: list[set[str]],
    classes: list[str],
    k: int,
) -> dict[str, str]:
    n_samples = len(topk_preds)
    if n_samples == 0:
        return {
            "정확도(%)": "0.00",
            "정밀도(%)": "0.00",
            "재현율(%)": "0.00",
            "F1 스코어(%)": "0.00",
            "가중 F1(%)": "0.00",
        }

    sliced_preds = [preds[:k] for preds in topk_preds]

    hits = 0
    sample_precs: list[float] = []
    sample_recs: list[float] = []
    sample_f1s: list[float] = []

    for preds, true_set in zip(sliced_preds, true_sets):
        matched_cnt = sum(1 for r in preds if r in true_set)
        if matched_cnt > 0:
            hits += 1
        p_i = matched_cnt / k
        r_i = (matched_cnt / len(true_set)) if true_set else 0.0
        f1_i = (2.0 * p_i * r_i / (p_i + r_i)) if (p_i + r_i) > 0.0 else 0.0

        sample_precs.append(p_i)
        sample_recs.append(r_i)
        sample_f1s.append(f1_i)

    acc = (hits / n_samples) * 100.0
    precision = float(np.mean(sample_precs)) * 100.0
    recall = float(np.mean(sample_recs)) * 100.0
    f1_score = float(np.mean(sample_f1s)) * 100.0

    f1s: list[float] = []
    supports: list[int] = []

    for cls in classes:
        tp = sum(1 for preds, true_set in zip(sliced_preds, true_sets) if cls in preds and cls in true_set)
        fp = sum(1 for preds, true_set in zip(sliced_preds, true_sets) if cls in preds and cls not in true_set)
        fn = sum(1 for preds, true_set in zip(sliced_preds, true_sets) if cls not in preds and cls in true_set)

        support = tp + fn
        supports.append(support)

        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

    total_support = sum(supports)
    weighted_f1 = (
        sum(f * s for f, s in zip(f1s, supports)) / total_support * 100.0
        if total_support > 0
        else 0.0
    )

    return {
        "정확도(%)": f"{acc:.2f}",
        "정밀도(%)": f"{precision:.2f}",
        "재현율(%)": f"{recall:.2f}",
        "F1 스코어(%)": f"{f1_score:.2f}",
        "가중 F1(%)": f"{weighted_f1:.2f}",
    }


def evaluate_model_topk(
    model,
    df: pd.DataFrame,
    true_role_sets: list[set[str]],
    classes: list[str],
) -> dict[int, dict[str, str]]:
    na_metric = {
        "정확도(%)": "N/A",
        "정밀도(%)": "N/A",
        "재현율(%)": "N/A",
        "F1 스코어(%)": "N/A",
        "가중 F1(%)": "N/A",
    }
    max_k = max(TOP_K_LIST)

    has_sklearn_clf = hasattr(model, "clf") and hasattr(model, "vectorizer")
    has_rank_or_pred = any(
        hasattr(model, attr) and callable(getattr(model, attr))
        for attr in ("predict_proba_role", "recommend", "predict_role", "predict")
    )

    if not (has_sklearn_clf or has_rank_or_pred):
        return {k: dict(na_metric) for k in TOP_K_LIST}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_primary_all = df["primary_role"].to_numpy()
    docs_all = df["tech_list"].tolist()

    topk_preds_eval: list[list[str]] = []
    true_sets_eval: list[set[str]] = []

    for train_idx, val_idx in skf.split(docs_all, y_primary_all):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        train_docs = [docs_all[i] for i in train_idx]
        val_docs = [docs_all[i] for i in val_idx]
        y_train = y_primary_all[train_idx]

        if has_sklearn_clf:
            vec = clone(model.vectorizer)
            clf = clone(model.clf)
            X_train = vec.fit_transform(train_docs)
            clf.fit(X_train, y_train)

            for idx, techs in zip(val_idx, val_docs):
                ranked = _extract_ranked_roles(model, clf, vec, train_df, techs, classes, max_k)
                topk_preds_eval.append(ranked)
                true_sets_eval.append(true_role_sets[idx])
        else:
            if hasattr(model, "fit") and callable(getattr(model, "fit")):
                try:
                    model.fit(train_df)
                except Exception:
                    pass

            for idx, techs in zip(val_idx, val_docs):
                ranked = _extract_ranked_roles(model, None, None, train_df, techs, classes, max_k)
                topk_preds_eval.append(ranked)
                true_sets_eval.append(true_role_sets[idx])

    if not topk_preds_eval:
        return {k: dict(na_metric) for k in TOP_K_LIST}

    return {
        k: compute_topk_metrics(topk_preds_eval, true_sets_eval, classes, k=k)
        for k in TOP_K_LIST
    }


def evaluate_file(
    raw_path: str,
    df: pd.DataFrame,
    true_role_sets: list[set[str]],
    classes: list[str],
) -> list[dict[str, str]]:
    file_path = resolve_model_path(raw_path)
    model = load_matcher_from_file(file_path)
    topk_results = evaluate_model_topk(model, df, true_role_sets, classes)

    rows: list[dict[str, str]] = []
    for k in TOP_K_LIST:
        row = {
            "파일명": file_path.name,
            "클래스명": model.__class__.__name__,
            "기준": f"TOP-{k}",
        }
        row.update(topk_results[k])
        rows.append(row)
    return rows


if __name__ == "__main__":
    eval_jobs_path = BASE_DIR / "data" / "filtering_jobs.csv"
    if not eval_jobs_path.exists():
        eval_jobs_path = BASE_DIR / "data" / "single_role_jobs.csv"

    if len(sys.argv) > 1:
        target_files = sys.argv[1:]
    else:
        raw_input = input("평가할 모델 파일 경로 입력 (여러 개면 쉼표로 구분): ").strip()
        target_files = [p.strip() for p in raw_input.split(",") if p.strip()]

    if not target_files:
        print("입력된 모델 파일이 없습니다.")
        sys.exit(1)

    df, true_role_sets, classes = load_eval_dataset(eval_jobs_path)
    label_counts = [len(s) for s in true_role_sets]

    all_rows: list[dict[str, str]] = []
    for k in TOP_K_LIST:
        row = {
            "파일명": "[이론상 만점]",
            "클래스명": "완벽 모델 상한선",
            "기준": f"TOP-{k}",
        }
        row.update(compute_theoretical_max_metrics(true_role_sets, k=k))
        all_rows.append(row)

    for f in target_files:
        print(f"[평가 실행 중] {f} ...")
        all_rows.extend(evaluate_file(f, df, true_role_sets, classes))

    print("\n=== [TOP-3 / TOP-5 추천 평가지표 측정 결과] ===")
    print(
        f"평가 공고 수: {len(true_role_sets)}건 | "
        f"공고당 정답 직무 수: 평균 {np.mean(label_counts):.2f}개 "
        f"(최소 {min(label_counts)}개 ~ 최대 {max(label_counts)}개)\n"
    )
    print_metric_table(pd.DataFrame(all_rows), separator_after_rows=len(TOP_K_LIST))
    print(
        "\n※ [이론상 만점]의 가중 F1(%)은 남는 추천 칸의 오답이 어느 직무에 배분되는지에 따라 "
        "상한이 달라지므로 '-'로 표기합니다."
    )