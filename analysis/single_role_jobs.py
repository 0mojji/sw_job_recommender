import os
import pandas as pd

# 1. 경로 설정
input_path = "data/filtering_jobs.csv"
output_path = "data/single_role_jobs.csv"

# 2. 1차 정제 데이터 로드
df = pd.read_csv(input_path)

# 3. 공고별 모집분야 개수 계산 ('|' 구분자 분리 및 공백·중복 제거)
def count_roles(val):
    if pd.isna(val) or not str(val).strip():
        return 0
    roles = list(dict.fromkeys(r.strip() for r in str(val).split("|") if r.strip()))
    return len(roles)

role_counts = df["모집분야"].apply(count_roles)

# 4. 모집분야가 정확히 1개인 단일직무 공고만 필터링
single_df = df[role_counts == 1].copy()

# 5. 결과 저장
os.makedirs(os.path.dirname(output_path), exist_ok=True)
single_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"입력 공고 (1~3개 직무): {len(df)}건")
print(f"제외된 다중직무 공고 (2~3개 직무): {len(df) - len(single_df)}건")
print(f"저장 완료 ({output_path}): {len(single_df)}건")