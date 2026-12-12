"""TF-IDF + Cosine Similarity 기반 직무 추천 모델 | 팀 공통 평가 프로토콜

실행:
  pip install pandas numpy scikit-learn
  python tfidf_cosine.py --data filtering_jobs.csv
  python tfidf_cosine.py --data data/filtering_jobs.csv --out tfidf_team_results

특징:
  * 실험 데이터가 없으면 실행을 중단합니다. 샘플/대체 CSV로 조용히 전환하지 않습니다.
  * 5-fold StratifiedKFold(shuffle=True, random_state=42).
  * 기존 노션 평가 코드와 같이: 직무가 1개 이상이고 기술스택이 있는 행만 사용,
    첫 번째 직무 빈도 >= 5인 클래스만 유지.
  * TF-IDF는 각 폴드의 학습 데이터에서만 fit 합니다.
  * 기술스택 TF-IDF 벡터 -> 직무별 학습 공고 중심 벡터 -> cosine similarity.
  * Top-3 / Top-5 hit rate, precision, recall, sample-F1, weighted-F1.

평가 데이터의 모집분야 라벨은 전처리 단계에서 제목/본문 규칙으로 생성된
약한 정답(weak label)일 수 있으므로, 측정치는 사용자 선호 추천 성능과 다릅니다.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold

# 팀 프로젝트 루트에서 실행하면 analysis.normalizer의 동일한 기술 표준화 규칙을 사용
try:
    from analysis.normalizer import parse_pipe as team_parse_pipe
    from analysis.normalizer import normalize_tech_list as team_normalize_tech_list
except ImportError:
    team_parse_pipe = None
    team_normalize_tech_list = None


def parse_pipe(value):
    if team_parse_pipe:
        return team_parse_pipe(value)
    if pd.isna(value) or not str(value).strip():
        return []
    return list(dict.fromkeys(t.strip() for t in str(value).split('|') if t.strip()))


def normalize_techs(value):
    techs = parse_pipe(value)
    if team_normalize_tech_list:
        return team_normalize_tech_list(techs)
    # 최신 filtering_jobs.csv는 기술 표준화 완료 상태를 전제함.
    # 팀 normalizer가 없다면 안전한 공백/대소문자 통일만 진행.
    return list(dict.fromkeys(' '.join(t.casefold().split()) for t in techs))


def _identity_techs(technologies):
    return technologies


class TfidfCosineMatcher:
    """모델 공통 평가 코드와 호환: fit(train_df), recommend(train_df, techs, top_n=5)."""
    def __init__(self):
        self.vectorizer = None
        self.roles = []
        self.centroids = None

    def fit(self, train_df):
        df = train_df.reset_index(drop=True)
        docs = df['tech_list'].tolist() if 'tech_list' in df else df['기술스택'].map(normalize_techs).tolist()
        role_sets = df['role_list'].tolist() if 'role_list' in df else df['모집분야'].map(parse_pipe).tolist()
        self.roles = sorted({r for role_list in role_sets for r in role_list})
        if not self.roles or not any(docs):
            raise ValueError('모델 학습에 필요한 직무/기술스택이 없습니다')
        self.vectorizer = TfidfVectorizer(analyzer=_identity_techs, norm='l2', use_idf=True)
        x = self.vectorizer.fit_transform(docs)
        self.centroids = np.vstack([
            np.asarray(x[[i for i, labels in enumerate(role_sets) if r in labels]].mean(axis=0)).ravel()
            for r in self.roles
        ])
        return self

    def scores(self, techs):
        if self.vectorizer is None:
            raise RuntimeError('fit() 이후 사용하세요')
        user = normalize_techs('|'.join(techs)) if isinstance(techs, (list, tuple, set)) else normalize_techs(techs)
        x = self.vectorizer.transform([user])
        return cosine_similarity(x, self.centroids).ravel()

    def rank(self, techs, k=5):
        similarities = self.scores(techs)
        order = np.argsort(-similarities, kind='stable')[:k]
        return [(self.roles[i], float(similarities[i])) for i in order]

    def recommend(self, train_df, techs, top_n=5):
        # 호출 측에서 매 폴드 fit()을 호출하지 않는 경우에도 안전하게 동작
        if self.vectorizer is None:
            self.fit(train_df)
        return [{'role': role, 'score': score} for role, score in self.rank(techs, top_n)]


def load_dataset(path):
    if not path.is_file():
        raise FileNotFoundError(
            f'팀 데이터 파일을 찾지 못했습니다: {path}\n'
            '노션의 "공고 개수 별 csv파일 (1)"에서 filtering_jobs.csv를 받아 '
            '실행 경로에 두거나 --data로 정확한 경로를 지정하세요. '
            '다른 샘플 CSV는 사용하지 않습니다.'
        )
    try:
        df = pd.read_csv(path, encoding='utf-8-sig')
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding='cp949')
    for col in ('모집분야', '기술스택'):
        if col not in df.columns:
            raise ValueError(f'필수 컬럼 누락: {col}')
    df = df.copy()
    df['role_list'] = df['모집분야'].map(parse_pipe)
    df['tech_list'] = df['기술스택'].map(normalize_techs)
    df = df[df['role_list'].map(bool) & df['tech_list'].map(bool)].copy()
    df['primary_role'] = df['role_list'].map(lambda x: x[0])
    cnt = df['primary_role'].value_counts()
    valid = set(cnt[cnt >= 5].index)
    df = df[df['primary_role'].isin(valid)].reset_index(drop=True)
    df['role_list'] = df['role_list'].map(lambda xs: [x for x in xs if x in valid])
    if df.empty or len(valid) < 2:
        raise ValueError('직무 클래스가 2개 미만입니다. 클래스 분포와 전처리를 확인하세요.')
    return df


def topk_metrics(truth_sets, ranks, k, roles):
    ps, rs, fs, hits = [], [], [], []
    preds_all = [pred[:k] for pred in ranks]
    for truth, predicted in zip(truth_sets, preds_all):
        hit = sum(role in truth for role in predicted)
        p = hit / k
        r = hit / len(truth) if truth else 0
        f = 2*p*r / (p+r) if p+r else 0
        ps.append(p); rs.append(r); fs.append(f); hits.append(hit > 0)
    weighted_num, support_tot, role_rows = 0.0, 0, []
    for role in roles:
        tp = sum(role in pr and role in t for pr,t in zip(preds_all,truth_sets))
        fp = sum(role in pr and role not in t for pr,t in zip(preds_all,truth_sets))
        fn = sum(role not in pr and role in t for pr,t in zip(preds_all,truth_sets))
        sup = tp+fn
        p = tp/(tp+fp) if tp+fp else 0
        r = tp/sup if sup else 0
        f = 2*p*r/(p+r) if p+r else 0
        weighted_num += f*sup
        support_tot += sup
        role_rows.append({'TopK':k, '직무':role, 'support':sup, 'Precision':p, 'Recall':r, 'F1':f})
    return {
        'TopK':k,
        'HitRate':float(np.mean(hits)),
        'PrecisionAtK':float(np.mean(ps)),
        'RecallAtK':float(np.mean(rs)),
        'SampleF1AtK':float(np.mean(fs)),
        'WeightedF1AtK':float(weighted_num/support_tot) if support_tot else 0,
    }, role_rows


def run(path, out):
    df = load_dataset(path)
    roles = sorted(df['primary_role'].unique())
    y = df['primary_role'].to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ranks_by_id = [None]*len(df)
    scores_by_id = [None]*len(df)
    folds_by_id = [-1]*len(df)
    for fold, (train_ids, test_ids) in enumerate(cv.split(df, y), start=1):
        model = TfidfCosineMatcher().fit(df.iloc[train_ids])
        for idx in test_ids:
            ranked = model.rank(df.iloc[idx]['tech_list'], k=len(roles))
            ranks_by_id[idx] = [role for role,_ in ranked]
            scores_by_id[idx] = [score for _,score in ranked]
            folds_by_id[idx] = fold
    truths = [set(xs) for xs in df['role_list']]
    summaries, all_roles = [], []
    for k in (3,5):
        summary, per_role = topk_metrics(truths, ranks_by_id, k, roles)
        summaries.append(summary); all_roles.extend(per_role)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(out/'tfidf_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(all_roles).to_csv(out/'tfidf_per_role.csv',index=False,encoding='utf-8-sig')
    results = pd.DataFrame({
        'fold':folds_by_id,
        '회사명':df['회사명'] if '회사명' in df else ['']*len(df),
        '공고제목':df['공고제목'] if '공고제목' in df else ['']*len(df),
        '입력_기술스택':df['tech_list'].map(lambda x:'|'.join(x)),
        '실제직무':df['role_list'].map(lambda x:'|'.join(x)),
        'Top1': [x[0] for x in ranks_by_id],
        'Top3':['|'.join(x[:3]) for x in ranks_by_id],
        'Top5':['|'.join(x[:5]) for x in ranks_by_id],
        'Top5_유사도':[json.dumps(s[:5]) for s in scores_by_id],
        'Top1_정답여부':[r[0] in t for r,t in zip(ranks_by_id,truths)],
    })
    results.to_csv(out/'tfidf_cv_predictions.csv',index=False,encoding='utf-8-sig')
    results[~results['Top1_정답여부']].to_csv(out/'tfidf_errors.csv',index=False,encoding='utf-8-sig')
    # 저장본은 __main__ 대신 import 가능한 모듈의 클래스를 사용 (joblib 로딩 호환)
    from tfidf_cosine import TfidfCosineMatcher as _PortableMatcher
    full = _PortableMatcher().fit(df)
    import joblib
    joblib.dump(full, out/'tfidf_cosine_model.joblib')
    example = [('Python','SQL','Airflow'),('Java','Spring Boot','MySQL'),('React','TypeScript')]
    (out/'example_recommendations.json').write_text(
        json.dumps({'|'.join(x):full.rank(list(x),5) for x in example},ensure_ascii=False,indent=2),encoding='utf-8'
    )
    (out/'run_metadata.json').write_text(json.dumps({
        'dataset_path':str(path.resolve()), 'original_rows':int(len(pd.read_csv(path))),
        'used_rows':len(df), 'classes':roles,
        'cv':'StratifiedKFold(5, shuffle=True, random_state=42)',
        'note':'TopK HitRate를 일반적 Accuracy와 혼동하지 말 것',
        'team_normalizer_used':bool(team_normalize_tech_list),
    },ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'팀 데이터: {path} / 평가 샘플: {len(df)} / 클래스: {len(roles)}')
    print(pd.DataFrame(summaries).round(4).to_string(index=False))
    print('결과 저장:',out.resolve())


if __name__ == '__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--data', default=None, help='팀 filtering_jobs.csv 위치 (기본: 스크립트 또는 data 폴더에서 탐색)')
    a.add_argument('--out', default='tfidf_team_results')
    args=a.parse_args()
    try:
        if args.data:
            data_path = Path(args.data)
        else:
            root = Path(__file__).resolve().parent
            candidates = [Path('filtering_jobs.csv'), Path('data/filtering_jobs.csv'),
                          root / 'filtering_jobs.csv', root / 'data' / 'filtering_jobs.csv']
            data_path = next((p for p in candidates if p.is_file()), candidates[0])
        run(data_path, Path(args.out))
    except (FileNotFoundError, ValueError) as e:
        print(f'[실험 중단] {e}',file=sys.stderr)
        sys.exit(2)
