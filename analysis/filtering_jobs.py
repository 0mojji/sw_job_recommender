import os
import pandas as pd

# 1. 경로 설정
input_path = "data/all_jobs.csv"
output_path = "data/filtering_jobs.csv"

# 2. 원본 데이터 로드
df = pd.read_csv(input_path)

# 3. 공고별 모집분야 개수 계산 ('|' 구분자 분리 및 공백·중복 제거)
def count_roles(val):
    if pd.isna(val) or not str(val).strip():
        return 0
    roles = list(dict.fromkeys(r.strip() for r in str(val).split("|") if r.strip()))
    return len(roles)

role_counts = df["모집분야"].apply(count_roles)

# 4. 모집분야가 1~3개인 공고만 필터링 (4개 이상 통합공채 및 빈 값 제거)
filtering_df = df[(role_counts >= 1) & (role_counts <= 3)].copy()

# 5. 결과 저장
os.makedirs(os.path.dirname(output_path), exist_ok=True)
filtering_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"전체 원본 공고: {len(df)}건")
print(f"제외된 공고 (빈 값 및 4개 이상 직무): {len(df) - len(filtering_df)}건")
print(f"저장 완료 ({output_path}): {len(filtering_df)}건")