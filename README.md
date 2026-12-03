<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:111111,100:E10600&height=200&section=header&text=Car%20Fuel%20Efficiency%20Analysis&fontSize=40&fontColor=ffffff&desc=무엇이%20자동차%20연비를%20결정하나%20—%20UCI%20Auto%20MPG&descAlignY=65&fontAlignY=38" width="100%"/>

![Python](https://img.shields.io/badge/Python-111111?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-E10600?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-111111?style=for-the-badge&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-E10600?style=for-the-badge&logoColor=white)

</div>

## 🏁 한 줄 요약

**1970~82년식 자동차 398대를 점검한 결과, 연비와 가장 강하게 함께 움직인 변수는 "무게"(r = -0.83)였고, 같은 무게대에서도 늦은 연식일수록 연비가 높았다.**

![요약 대시보드](images/07_dashboard.png)

---

## 🔍 질문

1. 연비와 가장 강하게 관련된 차량 특성은 무엇인가? (무게·배기량·마력·실린더)
2. 1970→1982년, 두 번의 오일쇼크를 거치며 연비는 얼마나 달라졌나?
3. 일본·유럽 차가 미국 차보다 연비가 좋은 건 "가벼워서"일까?

## 📦 데이터

| 항목 | 내용 |
|---|---|
| 데이터셋 | [UCI Machine Learning Repository — Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg) |
| 라이선스 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| 규모 | 398대 × 9열 (모델 연식 1970~1982) |
| 주요 열 | mpg(연비), cylinders, displacement(in³), horsepower, weight(lb), acceleration(0→60mph 초), model_year, origin(1 미국 / 2 유럽 / 3 일본), car_name |
| 결측 | horsepower 6개 (`?`로 표기) |

> 단위 변환: 연비 **km/L = mpg × 0.425144**, 무게 kg = lb × 0.453592, 배기량 L = in³ × 0.0163871.
> 이 README의 연비는 **km/L를 메인**으로, mpg를 괄호로 함께 적었다.

## 🔧 분석 과정 — 정비 체크리스트

`analysis.py` 하나가 아래 순서를 처음부터 끝까지 실행한다.

- [x] **① 입고 점검(읽기·구조)** — 398행 × 9열, 자료형·기초 통계 확인
- [x] **② 부품 보충(결측 처리)** — horsepower 결측 6대를 **실린더 그룹별 중앙값**으로 채움
  - 근거: 마력은 실린더 수와 강하게 연관(r = 0.84). 전체 중앙값(93.5)보다 같은 실린더끼리의 중앙값이 현실적
  - 4기통 5대 → 78.0hp, 6기통 1대 → 100.0hp. 채운 행은 `hp_imputed` 열로 표시
- [x] **③ 이상 신호 점검(IQR 이상치)** — 지우지 않고 "오류인가, 신호인가" 판단
  - mpg 1개(mazda glc, 46.6mpg), horsepower 11개(200hp 이상 8기통), acceleration 7개(8.0초대 8기통 머슬카, 23~25초대 디젤·저출력 4기통)
  - 모두 실제로 존재하는 차종의 특성 → **입력 오류가 아니라 신호**로 보고 유지
- [x] **④ 중복 부품 확인** — 완전 중복 행 0개. 차 이름이 겹치는 149행은 연식·사양이 달라 별개 모델로 유지
- [x] **⑤ 파생 열 장착** — 제조국 이름, 연도(1970~), km/L, kg, L, 실린더 그룹, 시기(오일쇼크 기준 3구간)
- [x] **⑥ 그룹 비교** — 제조국·실린더·연식·시기별 `groupby`
- [x] **⑦ 상관 분석** — 피어슨 상관 + 무게 구간(3등분) × 시기 교차표
- [x] **⑧ 시각화** — 그래프 7장 (`images/`)
- [x] **⑨ 출고(결론)** — 정제 데이터 `data/processed/auto_mpg_clean.csv` 저장

## 📊 핵심 발견

### 1. 연비와 가장 강하게 함께 움직인 변수는 무게 (r = -0.83)

![무게-연비 산점도](images/04_weight_vs_kml.png)

| 변수 | 연비(km/L)와의 상관계수 r |
|---|---|
| 무게(kg) | **-0.83** |
| 배기량(L) | -0.80 |
| 마력(hp) | -0.78 |
| 실린더 수 | -0.78 |
| 연식 | +0.58 |
| 가속(0→60mph, 초) | +0.42 |

- 단순 직선 추세로 보면 **무게 100kg당 약 -0.72 km/L**.
- 다만 무게·배기량·마력·실린더는 서로 0.84~0.95로 강하게 얽혀 있다. "큰 차 = 무겁고 엔진도 큼"이라 **어느 하나만의 효과로 떼어 말하기는 어렵다.**

![상관 히트맵](images/05_correlation_heatmap.png)

### 2. 4기통은 8기통보다 평균 연비가 약 2배

![실린더별 평균 연비](images/06_cylinders_bar.png)

| 실린더 | 대수 | 평균 연비 |
|---|---|---|
| 4기통 | 204 | **12.5 km/L** (29.3 mpg) |
| 6기통 | 84 | 8.5 km/L (20.0 mpg) |
| 8기통 | 103 | **6.4 km/L** (15.0 mpg) |

- 3기통(4대)·5기통(3대)은 표본이 너무 적어 비교에서 제외하고 해석했다.

### 3. 1970 → 1982년, 평균 연비 7.5 → 13.5 km/L (+80%)

![연식별 연비 추세](images/02_year_trend.png)

| 시기 | 대수 | 평균 연비 | 평균 무게 | 평균 마력 |
|---|---|---|---|---|
| 1970~73 (1차 오일쇼크 전) | 125 | 7.9 km/L (18.5 mpg) | 1,485 kg | 126.7 hp |
| 1974~79 | 184 | 9.7 km/L (22.8 mpg) | 1,364 kg | 100.5 hp |
| 1980~82 (2차 오일쇼크 후) | 89 | **13.6 km/L** (31.9 mpg) | 1,121 kg | 80.0 hp |

- 연도별 평균은 1970년 7.5 km/L(17.7 mpg) → 1982년 13.5 km/L(31.7 mpg).
- 오일쇼크 이후 시기로 갈수록 차는 **가벼워지고 마력은 낮아졌다.** 가장 큰 점프는 1979→1980년(10.7 → 14.3 km/L).

### 4. 무게를 비슷하게 맞춰도, 늦은 연식일수록 연비가 높았다

무게를 3등분해 같은 무게대끼리 시기를 비교했다 (평균 km/L).

| 무게 구간 | 1970~73 | 1974~79 | 1980~82 |
|---|---|---|---|
| 가벼움 | 10.8 | 13.0 | **15.4** |
| 중간 | 8.5 | 9.5 | **12.0** |
| 무거움 | 5.9 | 7.3 | **9.1** |

- 세 구간 모두 시기가 늦을수록 연비가 올랐다. "차가 가벼워진 것" 말고도 **다른 요인(엔진·변속기 등 기술 변화로 추정)이 있었을 가능성**을 보여준다. 단, 이 데이터만으로 원인을 확정할 수는 없다.

### 5. 일본·유럽 차가 미국 차보다 연비가 좋았고, 평균 무게도 가벼웠다

![제조국별 연비](images/03_origin_boxplot.png)

| 제조국 | 대수 | 평균 연비 | 중앙값 | 평균 무게 | 평균 마력 |
|---|---|---|---|---|---|
| 미국 | 249 | 8.5 km/L (20.1 mpg) | 7.9 km/L | 1,525 kg | 118.5 hp |
| 유럽 | 70 | 11.9 km/L (27.9 mpg) | 11.3 km/L | 1,099 kg | 80.5 hp |
| 일본 | 79 | **12.9 km/L** (30.5 mpg) | 13.4 km/L | 1,008 kg | 79.8 hp |

- 미국 차는 일본 차보다 평균 약 518kg(1,525.0 vs 1,007.5kg) 무거웠다. 제조국 차이의 상당 부분이 **차급·무게 구성 차이**와 겹쳐 있다는 뜻이다.
- 1982년식만 보면 미국 차 평균도 12.5 km/L까지 올라와, 1970년(6.5 km/L) 대비 격차가 줄었다.

<details>
<summary>연비 분포 전체 보기</summary>

![연비 분포](images/01_kml_distribution.png)

- 평균 10.0 km/L (23.5 mpg), 중앙값 9.8 km/L (23.0 mpg). 최저 3.8 km/L(9.0 mpg) ~ 최고 19.8 km/L(46.6 mpg).

</details>

## ⚠️ 한계

- **상관 ≠ 인과.** "무게가 연비를 떨어뜨린다"는 물리적으로 그럴듯하지만, 이 분석은 함께 움직이는 정도를 본 것이지 원인을 증명한 것이 아니다.
- **변수끼리 강하게 얽혀 있다(다중공선성).** 무게·배기량·마력·실린더가 서로 r 0.84~0.95라 개별 효과를 분리하지 못했다.
- **1970~82년 미국 시장 데이터.** 하이브리드·전기차·터보 다운사이징이 없는 시대다. 오늘날 차에 그대로 적용하면 안 된다.
- **표본 수.** 398대, 연도당 27~40대. 3·5기통은 7대뿐이고 제조국도 미국이 249대로 치우쳐 있다.
- **측정 방식.** 연비 측정 조건(주행 모드 등)이 데이터에 명시돼 있지 않다.
- **결측 대체.** 마력 6개는 실린더별 중앙값으로 채운 추정값이다 (`hp_imputed` 열로 구분 가능).
- **무게 구간 비교의 한계.** 3등분 구간 안에서도 시기별로 무게 분포가 완전히 같지는 않다.

## 🚀 다음 단계

- [ ] **선형 회귀**로 무게·연식을 함께 넣었을 때 각 변수의 효과 크기 추정 (앞으로 배울 머신러닝 과정)
- [ ] 다중공선성 진단(VIF) 후 변수 선택
- [ ] 미국 EPA 연비 데이터 등 **최신 데이터**와 비교해 40년 사이 변화 보기
- [ ] 차 이름에서 브랜드를 추출해 브랜드별 비교

## ▶️ 실행 방법

```bash
git clone https://github.com/shqudgn-crypto/car-fuel-efficiency-analysis.git
cd car-fuel-efficiency-analysis
pip install -r requirements.txt
python analysis.py
```

- 실행하면 콘솔에 ①~⑨ 단계별 결과가 출력되고, `images/`의 그래프 7장과 `data/processed/auto_mpg_clean.csv`가 다시 만들어진다.
- 그래프 한글 폰트로 **맑은 고딕(Malgun Gothic, Windows 기본)** 을 사용한다. macOS/Linux에서는 `setup_style()`의 폰트 이름을 설치된 한글 폰트로 바꿔야 한다.
- 개발 환경: Python 3.14, pandas 3.1, NumPy 2.5, Matplotlib 3.11, Seaborn 0.13

```
car-fuel-efficiency-analysis/
├─ README.md
├─ analysis.py                      # 전체 분석 스크립트
├─ requirements.txt
├─ data/
│  ├─ raw/auto-mpg.data             # UCI 원본
│  └─ processed/auto_mpg_clean.csv  # 정제 + 파생 열
└─ images/                          # 그래프 7장
```

## 📚 출처

- Quinlan, R. (1993). *Auto MPG* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H
- 라이선스: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) — 원본 데이터를 변경 없이 `data/raw/`에 포함했고, 정제본(`data/processed/`)은 결측 대체·단위 변환·파생 열을 추가한 2차 가공물이다.

---

<div align="center">

Made by [shqudgn-crypto](https://github.com/shqudgn-crypto) 🏎️

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:E10600,100:111111&height=100&section=footer" width="100%"/>

</div>
