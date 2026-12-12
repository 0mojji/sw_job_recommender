from collections import Counter
import math
from pathlib import Path
import pandas as pd

# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent
input_path = BASE_DIR / "data" / "single_role_jobs.csv"
output_path = BASE_DIR / "data" / "feature" / "tech_idf.csv"

# 2. 데이터 로드
df = pd.read_csv(input_path)
total_docs = len(df)

def parse_techs(val):
    if pd.isna(val) or not str(val).strip():
        return []
    return list(dict.fromkeys(t.strip().lower() for t in str(val).split("|") if t.strip()))

# 3. 전체 단일공고 기준 기술별 등장 공고 수(df) 집계
doc_freq = Counter()
for val in df["기술스택"]:
    doc_freq.update(parse_techs(val))

# 4. Smooth IDF 계산: ln((N + 1) / (df + 1)) + 1.0
rows = []
for tech, count in doc_freq.items():
    idf_score = round(math.log((total_docs + 1) / (count + 1)) + 1.0, 4)
    rows.append({
        "기술스택": tech,
        "등장공고수": count,
        "전체_단일공고수": total_docs,
        "IDF": idf_score
    })

idf_df = pd.DataFrame(rows).sort_values(by=["IDF", "기술스택"], ascending=[False, True])

# 5. 결과 저장
output_path.parent.mkdir(parents=True, exist_ok=True)
idf_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"저장 완료 ({output_path}): 총 {len(idf_df)}개 고유 기술 (기준 공고 수: {total_docs}건)")