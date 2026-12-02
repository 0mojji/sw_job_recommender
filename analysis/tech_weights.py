from pathlib import Path
import pandas as pd

# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent
freq_path = BASE_DIR / "data" / "feature" / "tech_frequency.csv"
idf_path = BASE_DIR / "data" / "feature" / "tech_idf.csv"
output_path = BASE_DIR / "data" / "feature" / "tech_weights.csv"

# 2. 등장비율 및 희소성 피처 로드
freq_df = pd.read_csv(freq_path)
idf_df = pd.read_csv(idf_path)

# 3. 유효 기술('Y') 필터링 후 IDF 컬럼 병합
valid_freq_df = freq_df[freq_df["유효여부"] == "Y"].copy()
weights_df = valid_freq_df.merge(idf_df[["기술스택", "IDF"]], on="기술스택", how="left")

# 4. 최종 가중치 계산 (직무 내 등장비율 × 전체 희소성 IDF)
weights_df["최종가중치"] = (weights_df["등장비율"] * weights_df["IDF"]).round(4)

# 5. 컬럼 정리 및 직무별 가중치 내림차순 정렬
final_cols = ["직무", "기술스택", "등장비율", "IDF", "최종가중치"]
weights_df = weights_df[final_cols].sort_values(
    by=["직무", "최종가중치"], ascending=[True, False]
)

# 6. 결과 저장
output_path.parent.mkdir(parents=True, exist_ok=True)
weights_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"저장 완료 ({output_path}): 총 {len(weights_df)}개 직무별 최종 가중치 산출 완료")