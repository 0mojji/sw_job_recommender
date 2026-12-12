from collections import Counter
from pathlib import Path
import pandas as pd

# 1. 경로 설정 (프로젝트 루트 기준)
BASE_DIR = Path(__file__).resolve().parent.parent
input_path = BASE_DIR / "data" / "single_role_jobs.csv"
output_path = BASE_DIR / "data" / "feature" / "tech_frequency.csv"

# 2. 데이터 로드
df = pd.read_csv(input_path)

def parse_techs(val):
    if pd.isna(val) or not str(val).strip():
        return []
    return list(dict.fromkeys(t.strip().lower() for t in str(val).split("|") if t.strip()))

df["직무"] = df["모집분야"].apply(lambda x: str(x).split("|")[0].strip())
df["parsed_techs"] = df["기술스택"].apply(parse_techs)

# 3. 직무별 기술 등장빈도 및 비율 계산
rows = []
for role, group in df.groupby("직무"):
    total_jobs = len(group)
    tech_counter = Counter()
    
    for techs in group["parsed_techs"]:
        tech_counter.update(techs)
        
    for tech, count in tech_counter.items():
        freq_ratio = round(count / total_jobs, 4)
        is_valid = "Y" if (freq_ratio >= 0.05 and count >= 2) else "N"
        rows.append({
            "직무": role,
            "기술스택": tech,
            "등장공고수": count,
            "직무_전체공고수": total_jobs,
            "등장비율": freq_ratio,
            "유효여부": is_valid
        })

freq_df = pd.DataFrame(rows).sort_values(
    by=["직무", "등장비율", "등장공고수"], ascending=[True, False, False]
)

# 4. 결과 저장
output_path.parent.mkdir(parents=True, exist_ok=True)
freq_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"저장 완료 ({output_path}): 총 {len(freq_df)}개 직무-기술 조합 (유효 'Y': {(freq_df['유효여부'] == 'Y').sum()}개)")