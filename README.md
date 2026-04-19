# ⚖️ 몇대몇 AI - LSTM 승률 예측 모델

LoL 게임 내 분쟁 상황의 핵심 구간을 탐지하기 위한 AI 모델

## 사용법

### 1. 라이브러리 설치
pip install torch pandas numpy matplotlib requests

### 2. 매치 데이터 수집
python fetch_match_data.py API키
python fetch_all_matches.py API키

### 3. LSTM 학습
python lstm_test.py
python lstm_train_multi.py

## 기술 스택
- PyTorch (LSTM 모델)
- Riot API (매치 데이터 수집)
- pandas, numpy, matplotlib