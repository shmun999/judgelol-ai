"""
몇대몇 프로젝트 - LSTM 승률 예측 모델 파이프라인
사용법: python lstm_test.py

※ 1경기 데이터로 파이프라인 동작을 테스트합니다.
※ 실제 학습은 수천 경기 데이터가 필요합니다.
※ 필요 라이브러리: pip install torch pandas numpy matplotlib
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')  # GUI 없이 이미지 저장
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정 (Windows)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ===== 설정 =====
DATA_DIR = "match_data"
MATCH_ID = "KR_8168169064"
OUTPUT_DIR = "lstm_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("⚖️  몇대몇 - LSTM 승률 예측 모델 파이프라인")
print("=" * 60)


# ============================================================
# 1단계: 데이터 로드
# ============================================================
print("\n📊 1단계: 데이터 로드")
print("-" * 40)

csv_path = os.path.join(DATA_DIR, f"{MATCH_ID}_participants.csv")
df = pd.read_csv(csv_path)
print(f"  파일: {csv_path}")
print(f"  크기: {df.shape[0]}행 × {df.shape[1]}열")

# 승패 확인
blue_win = df[df['teamId'] == 100]['win'].iloc[0]
label = 1 if blue_win else 0
print(f"  결과: {'블루팀 승리 (label=1)' if blue_win else '레드팀 승리 (label=0)'}")


# ============================================================
# 2단계: 피처 선택 및 전처리
# ============================================================
print("\n📊 2단계: 피처 선택 및 전처리")
print("-" * 40)

# 식별용 열 (모델에 넣지 않음)
id_columns = ['frame', 'timestamp_min', 'participantId', 'team', 'teamId',
              'position', 'champion', 'win', 'is_me']

# 수치형 피처만 추출
feature_columns = [col for col in df.columns if col not in id_columns]

# 혹시 NaN이 있으면 0으로 채우기
df[feature_columns] = df[feature_columns].fillna(0)

print(f"  피처 수 (1인당): {len(feature_columns)}개")
print(f"  참가자 수: 10명")
print(f"  프레임 수: {df['frame'].nunique()}개")

# 포지션 순서 정의
position_order = ['TOP', 'JUNGLE', 'MIDDLE', 'BOTTOM', 'UTILITY']

def build_frame_vector(df, frame_idx, feature_columns):
    """
    한 프레임(1분)의 데이터를 하나의 벡터로 변환
    
    순서: 블루탑, 블루정글, 블루미드, 블루봇, 블루서포터,
          레드탑, 레드정글, 레드미드, 레드봇, 레드서포터
    
    반환: 1D numpy array (10명 × 피처수)
    """
    frame_data = df[df['frame'] == frame_idx]
    
    vector = []
    
    # 블루팀 (teamId == 100) → 포지션 순서대로
    for pos in position_order:
        player = frame_data[(frame_data['teamId'] == 100) & (frame_data['position'] == pos)]
        if len(player) > 0:
            vector.extend(player[feature_columns].values[0])
        else:
            vector.extend([0] * len(feature_columns))
    
    # 레드팀 (teamId == 200) → 포지션 순서대로
    for pos in position_order:
        player = frame_data[(frame_data['teamId'] == 200) & (frame_data['position'] == pos)]
        if len(player) > 0:
            vector.extend(player[feature_columns].values[0])
        else:
            vector.extend([0] * len(feature_columns))
    
    return np.array(vector, dtype=np.float32)


# 전체 프레임을 시퀀스로 변환
frames = sorted(df['frame'].unique())
sequence = []

for f in frames:
    vec = build_frame_vector(df, f, feature_columns)
    sequence.append(vec)

sequence = np.array(sequence)  # shape: (T, 10*F)

total_features = len(feature_columns) * 10
print(f"\n  시퀀스 shape: {sequence.shape}")
print(f"    → {sequence.shape[0]}분 × {sequence.shape[1]}개 피처")
print(f"    → ({sequence.shape[0]}프레임 × 10명 × {len(feature_columns)}피처/명)")


# ============================================================
# 3단계: 정규화 (Normalization)
# ============================================================
print("\n📊 3단계: 정규화")
print("-" * 40)

# Min-Max 정규화 (0~1 범위)
# 1경기에서는 각 열별 min/max 사용
# 실제 학습 시에는 전체 데이터셋의 min/max를 사용해야 함

seq_min = sequence.min(axis=0)
seq_max = sequence.max(axis=0)

# max == min인 경우 (상수 피처) 처리
diff = seq_max - seq_min
diff[diff == 0] = 1  # 0으로 나누기 방지

sequence_norm = (sequence - seq_min) / diff

print(f"  정규화 전 범위: [{sequence.min():.1f}, {sequence.max():.1f}]")
print(f"  정규화 후 범위: [{sequence_norm.min():.4f}, {sequence_norm.max():.4f}]")

# 상수 피처 (변하지 않는 값) 개수 확인
constant_features = np.sum(seq_max == seq_min)
print(f"  상수 피처 (변동 없음): {constant_features}개 / {total_features}개")
print(f"  유효 피처 (변동 있음): {total_features - constant_features}개")


# ============================================================
# 4단계: PyTorch 데이터셋 생성
# ============================================================
print("\n📊 4단계: PyTorch 데이터셋 생성")
print("-" * 40)

class MatchDataset(Dataset):
    """
    매치 데이터셋
    
    각 샘플: (시퀀스[0:t], 라벨)
    - 시퀀스[0:t]: 0분부터 t분까지의 데이터
    - 라벨: 최종 승패 (블루 승=1, 패=0)
    
    슬라이딩 윈도우 방식으로 하나의 경기에서 여러 샘플 생성
    예: 22분 경기 → [0:5], [0:6], [0:7], ..., [0:21] = 17개 샘플
    """
    
    def __init__(self, sequences, labels, min_length=5):
        """
        sequences: list of (T, F) numpy arrays
        labels: list of int (0 or 1)
        min_length: 최소 시퀀스 길이 (분)
        """
        self.samples = []
        
        for seq, label in zip(sequences, labels):
            T = seq.shape[0]
            # 최소 min_length분부터 전체 길이까지 샘플 생성
            for t in range(min_length, T + 1):
                self.samples.append((
                    torch.FloatTensor(seq[:t]),  # 0분 ~ t-1분
                    torch.FloatTensor([label])   # 승패
                ))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    """가변 길이 시퀀스를 패딩하여 배치로 만듦"""
    sequences = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    # 패딩 (가장 긴 시퀀스에 맞춤)
    max_len = max(seq.shape[0] for seq in sequences)
    feature_dim = sequences[0].shape[1]
    
    padded = torch.zeros(len(sequences), max_len, feature_dim)
    lengths = []
    
    for i, seq in enumerate(sequences):
        length = seq.shape[0]
        padded[i, :length, :] = seq
        lengths.append(length)
    
    labels = torch.stack(labels)
    lengths = torch.LongTensor(lengths)
    
    return padded, labels, lengths


# 데이터셋 생성 (1경기)
dataset = MatchDataset(
    sequences=[sequence_norm],
    labels=[label],
    min_length=5  # 최소 5분부터
)

print(f"  1경기에서 생성된 샘플 수: {len(dataset)}개")
print(f"  (5분부터 {len(frames)}분까지, 각각 다른 길이의 시퀀스)")

# DataLoader
dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
print(f"  배치 크기: 4")
print(f"  총 배치 수: {len(dataloader)}")


# ============================================================
# 5단계: LSTM 모델 정의
# ============================================================
print("\n📊 5단계: LSTM 모델 정의")
print("-" * 40)

class LoLWinPredictor(nn.Module):
    """
    LoL 승률 예측 LSTM 모델
    
    구조:
    입력 (T, input_size) → LSTM Layer 1 (128) → LSTM Layer 2 (64) 
    → FC (64→32→1) → Sigmoid → 승률 (0~1)
    """
    
    def __init__(self, input_size, hidden_size1=128, hidden_size2=64, dropout=0.3):
        super(LoLWinPredictor, self).__init__()
        
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size1,
            batch_first=True,
            dropout=dropout
        )
        
        self.lstm2 = nn.LSTM(
            input_size=hidden_size1,
            hidden_size=hidden_size2,
            batch_first=True,
            dropout=dropout
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, lengths=None):
        """
        x: (batch, T, features)
        lengths: (batch,) 각 시퀀스의 실제 길이
        
        반환: (batch, 1) 승률
        """
        # LSTM Layer 1
        out1, _ = self.lstm1(x)
        
        # LSTM Layer 2
        out2, _ = self.lstm2(out1)
        
        # 마지막 유효한 시점의 출력 사용
        if lengths is not None:
            # 각 샘플의 마지막 유효 시점 인덱스
            idx = (lengths - 1).unsqueeze(1).unsqueeze(2).expand(-1, 1, out2.size(2))
            last_output = out2.gather(1, idx).squeeze(1)
        else:
            last_output = out2[:, -1, :]
        
        # Fully Connected
        prediction = self.fc(last_output)
        
        return prediction
    
    def predict_per_minute(self, sequence):
        """
        한 경기의 시퀀스를 넣으면 매 분마다 승률을 반환
        
        sequence: (T, features) numpy array (정규화 완료)
        반환: list of float (각 분의 승률)
        """
        self.eval()
        predictions = []
        
        with torch.no_grad():
            for t in range(1, len(sequence) + 1):
                # 0분 ~ t-1분까지의 데이터
                x = torch.FloatTensor(sequence[:t]).unsqueeze(0)  # (1, t, F)
                pred = self.forward(x)
                predictions.append(pred.item())
        
        return predictions


# 모델 생성
model = LoLWinPredictor(input_size=total_features)

# 파라미터 수 계산
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"  모델 구조:")
print(f"    입력 크기: {total_features} (10명 × {len(feature_columns)}피처)")
print(f"    LSTM Layer 1: {total_features} → 128")
print(f"    LSTM Layer 2: 128 → 64")
print(f"    FC: 64 → 32 → 1")
print(f"    출력: Sigmoid (0~1 승률)")
print(f"\n  총 파라미터: {total_params:,}개")
print(f"  학습 가능 파라미터: {trainable_params:,}개")


# ============================================================
# 6단계: 학습 (1경기 파이프라인 테스트)
# ============================================================
print("\n📊 6단계: 학습 (파이프라인 테스트)")
print("-" * 40)
print("  ⚠️  1경기 데이터이므로 과적합됩니다. 파이프라인 동작 확인 목적입니다.")

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

losses = []
num_epochs = 50

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    num_batches = 0
    
    for batch_x, batch_y, batch_lengths in dataloader:
        optimizer.zero_grad()
        
        predictions = model(batch_x, batch_lengths)
        loss = criterion(predictions, batch_y)
        
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        num_batches += 1
    
    avg_loss = epoch_loss / num_batches
    losses.append(avg_loss)
    
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d}/{num_epochs} | Loss: {avg_loss:.4f}")

print(f"\n  최종 Loss: {losses[-1]:.4f}")


# ============================================================
# 7단계: 분별 승률 예측 (추론)
# ============================================================
print("\n📊 7단계: 분별 승률 예측")
print("-" * 40)

per_minute_probs = model.predict_per_minute(sequence_norm)

print(f"\n  {'분':>4} | {'블루팀 승률':>10} | {'변화':>8} | 상태")
print("  " + "-" * 45)

prev_prob = 0.5
for i, prob in enumerate(per_minute_probs):
    change = prob - prev_prob
    
    # 급변 감지 (10% 이상 변동)
    if abs(change) > 0.10 and i > 0:
        status = "⚡ 급변!"
    elif abs(change) > 0.05 and i > 0:
        status = "📈" if change > 0 else "📉"
    else:
        status = ""
    
    change_str = f"+{change:.1%}" if change >= 0 else f"{change:.1%}"
    print(f"  {i:4d}분 | {prob:10.1%} | {change_str:>8} | {status}")
    
    prev_prob = prob


# ============================================================
# 8단계: 급변 구간 탐지
# ============================================================
print("\n📊 8단계: 급변 구간 탐지")
print("-" * 40)

# 방법 A: 단순 차이 (임계값 5%)
print("\n  [방법 A] 단순 차이 (임계값 5%)")
changes = []
for i in range(1, len(per_minute_probs)):
    change = per_minute_probs[i] - per_minute_probs[i-1]
    changes.append((i, change))

significant_a = [(minute, change) for minute, change in changes if abs(change) > 0.05]
if significant_a:
    for minute, change in significant_a:
        direction = "블루 유리" if change > 0 else "레드 유리"
        print(f"    ⚡ {minute}분: {change:+.1%} ({direction})")
else:
    print("    5% 이상 변동 구간 없음")

# 방법 B: 기울기 기반 (3분 이동 평균)
print("\n  [방법 B] 기울기 기반 (3분 이동평균)")
window = 3
slopes = []
for i in range(window, len(per_minute_probs)):
    slope = (per_minute_probs[i] - per_minute_probs[i - window]) / window
    slopes.append((i, slope))

if slopes:
    # 절대값 기준 상위 3개
    top_slopes = sorted(slopes, key=lambda x: abs(x[1]), reverse=True)[:3]
    for minute, slope in top_slopes:
        direction = "블루 유리" if slope > 0 else "레드 유리"
        print(f"    ⚡ {minute}분: 기울기 {slope:+.4f} ({direction})")

# 방법 C: 표준편차 기반
print("\n  [방법 C] 표준편차 기반 (2σ)")
if changes:
    change_values = [c for _, c in changes]
    mean_change = np.mean(change_values)
    std_change = np.std(change_values)
    
    print(f"    변화량 평균: {mean_change:+.4f}")
    print(f"    변화량 표준편차: {std_change:.4f}")
    print(f"    2σ 임계값: ±{2 * std_change:.4f}")
    
    significant_c = [(m, c) for m, c in changes if abs(c - mean_change) > 2 * std_change]
    if significant_c:
        for minute, change in significant_c:
            direction = "블루 유리" if change > 0 else "레드 유리"
            print(f"    ⚡ {minute}분: {change:+.1%} ({direction})")
    else:
        print("    2σ 이상 변동 구간 없음")


# ============================================================
# 9단계: 개인별 원인 분석 (급변 구간)
# ============================================================
print("\n📊 9단계: 개인별 원인 분석")
print("-" * 40)

# 급변 구간 중 가장 큰 변동이 있는 시점 선택
if changes:
    biggest_change_minute, biggest_change = max(changes, key=lambda x: abs(x[1]))
    print(f"\n  가장 큰 변동: {biggest_change_minute}분 ({biggest_change:+.1%})")
    
    # 해당 시점의 개인별 데이터 비교
    frame_data = df[df['frame'] == biggest_change_minute]
    prev_frame_data = df[df['frame'] == biggest_change_minute - 1]
    
    print(f"\n  [라인별 골드 격차 분석] ({biggest_change_minute}분 시점)")
    print(f"  {'포지션':>6} | {'블루 챔피언':<12} | {'블루 골드':>8} | {'레드 챔피언':<12} | {'레드 골드':>8} | {'격차':>8}")
    print("  " + "-" * 72)
    
    for pos in position_order:
        blue = frame_data[(frame_data['teamId'] == 100) & (frame_data['position'] == pos)]
        red = frame_data[(frame_data['teamId'] == 200) & (frame_data['position'] == pos)]
        
        if len(blue) > 0 and len(red) > 0:
            blue_gold = blue['totalGold'].values[0]
            red_gold = red['totalGold'].values[0]
            diff = blue_gold - red_gold
            blue_champ = blue['champion'].values[0]
            red_champ = red['champion'].values[0]
            
            marker = " ⚠️" if abs(diff) > 1000 else ""
            print(f"  {pos:>6} | {blue_champ:<12} | {blue_gold:>8.0f} | {red_champ:<12} | {red_gold:>8.0f} | {diff:>+8.0f}{marker}")
    
    # 팀 전체 골드
    blue_total = frame_data[frame_data['teamId'] == 100]['totalGold'].sum()
    red_total = frame_data[frame_data['teamId'] == 200]['totalGold'].sum()
    print(f"  {'합계':>6} | {'':12} | {blue_total:>8.0f} | {'':12} | {red_total:>8.0f} | {blue_total - red_total:>+8.0f}")
    
    # 딜량 분석
    print(f"\n  [라인별 딜량 격차 분석] ({biggest_change_minute}분 시점)")
    print(f"  {'포지션':>6} | {'블루 딜량':>10} | {'레드 딜량':>10} | {'격차':>10}")
    print("  " + "-" * 50)
    
    for pos in position_order:
        blue = frame_data[(frame_data['teamId'] == 100) & (frame_data['position'] == pos)]
        red = frame_data[(frame_data['teamId'] == 200) & (frame_data['position'] == pos)]
        
        if len(blue) > 0 and len(red) > 0:
            blue_dmg = blue['ds_totalDamageDoneToChampions'].values[0] if 'ds_totalDamageDoneToChampions' in blue.columns else 0
            red_dmg = red['ds_totalDamageDoneToChampions'].values[0] if 'ds_totalDamageDoneToChampions' in red.columns else 0
            diff = blue_dmg - red_dmg
            
            marker = " ⚠️" if abs(diff) > 2000 else ""
            print(f"  {pos:>6} | {blue_dmg:>10.0f} | {red_dmg:>10.0f} | {diff:>+10.0f}{marker}")


# ============================================================
# 10단계: 시각화 (그래프 저장)
# ============================================================
print("\n📊 10단계: 시각화")
print("-" * 40)

fig, axes = plt.subplots(3, 1, figsize=(14, 16))
fig.suptitle(f'몇대몇 AI 분석 - 매치 {MATCH_ID}', fontsize=16, fontweight='bold')

# 그래프 1: 분별 승률 예측
ax1 = axes[0]
minutes = list(range(len(per_minute_probs)))
ax1.plot(minutes, per_minute_probs, 'o-', color='#00e5e5', linewidth=2, markersize=6, label='블루팀 승률')
ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50% 기준선')

# 급변 구간 표시
for minute, change in changes:
    if abs(change) > 0.05:
        ax1.axvline(x=minute, color='red', alpha=0.3, linestyle='--')
        ax1.annotate(f'{change:+.1%}', xy=(minute, per_minute_probs[minute]),
                    xytext=(0, 15), textcoords='offset points',
                    fontsize=9, color='red', fontweight='bold', ha='center')

ax1.set_xlabel('시간 (분)')
ax1.set_ylabel('블루팀 승률')
ax1.set_title('분별 승률 예측 (LSTM)')
ax1.set_ylim(0, 1)
ax1.legend()
ax1.grid(True, alpha=0.3)

# 그래프 2: 팀 골드 격차
team_csv = os.path.join(DATA_DIR, f"{MATCH_ID}_team_summary.csv")
if os.path.exists(team_csv):
    team_df = pd.read_csv(team_csv)
    
    ax2 = axes[1]
    ax2.fill_between(team_df['frame'], team_df['diff_gold'], 0,
                     where=team_df['diff_gold'] >= 0, color='#00e5e5', alpha=0.3, label='블루 우세')
    ax2.fill_between(team_df['frame'], team_df['diff_gold'], 0,
                     where=team_df['diff_gold'] < 0, color='#ff4444', alpha=0.3, label='레드 우세')
    ax2.plot(team_df['frame'], team_df['diff_gold'], 'o-', color='white', linewidth=1.5, markersize=4)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('시간 (분)')
    ax2.set_ylabel('골드 격차 (블루 - 레드)')
    ax2.set_title('팀 골드 격차 추이')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

# 그래프 3: 개인별 골드 추이
ax3 = axes[2]
blue_colors = ['#00e5e5', '#00b8b8', '#008888', '#006666', '#004444']
red_colors = ['#ff4444', '#cc3333', '#993333', '#773333', '#553333']

for i, pos in enumerate(position_order):
    # 블루팀
    blue_data = df[(df['teamId'] == 100) & (df['position'] == pos)]
    if len(blue_data) > 0:
        champ = blue_data['champion'].iloc[0]
        ax3.plot(blue_data['frame'], blue_data['totalGold'], '-',
                color=blue_colors[i], linewidth=1.5, label=f'블루 {pos} ({champ})')
    
    # 레드팀
    red_data = df[(df['teamId'] == 200) & (df['position'] == pos)]
    if len(red_data) > 0:
        champ = red_data['champion'].iloc[0]
        ax3.plot(red_data['frame'], red_data['totalGold'], '--',
                color=red_colors[i], linewidth=1.5, label=f'레드 {pos} ({champ})')

ax3.set_xlabel('시간 (분)')
ax3.set_ylabel('총 골드')
ax3.set_title('개인별 골드 추이')
ax3.legend(fontsize=7, ncol=2, loc='upper left')
ax3.grid(True, alpha=0.3)

plt.tight_layout()

# 배경색 설정
fig.patch.set_facecolor('#0a1628')
for ax in axes:
    ax.set_facecolor('#0a1628')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for spine in ax.spines.values():
        spine.set_color('#333333')

fig.suptitle(f'몇대몇 AI 분석 - 매치 {MATCH_ID}', fontsize=16, fontweight='bold', color='white')

chart_path = os.path.join(OUTPUT_DIR, f"{MATCH_ID}_analysis.png")
plt.savefig(chart_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print(f"  ✅ 그래프 저장: {chart_path}")

# Loss 그래프
fig2, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(1, len(losses)+1), losses, '-', color='#00e5e5', linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss (BCE)')
ax.set_title('학습 Loss 변화')
ax.grid(True, alpha=0.3)
fig2.patch.set_facecolor('#0a1628')
ax.set_facecolor('#0a1628')
ax.tick_params(colors='white')
ax.xaxis.label.set_color('white')
ax.yaxis.label.set_color('white')
ax.title.set_color('white')
for spine in ax.spines.values():
    spine.set_color('#333333')

loss_path = os.path.join(OUTPUT_DIR, f"{MATCH_ID}_loss.png")
plt.savefig(loss_path, dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close()
print(f"  ✅ Loss 그래프 저장: {loss_path}")


# ============================================================
# 11단계: 모델 저장
# ============================================================
print("\n📊 11단계: 모델 저장")
print("-" * 40)

model_path = os.path.join(OUTPUT_DIR, f"model_test.pth")
torch.save({
    'model_state_dict': model.state_dict(),
    'feature_columns': feature_columns,
    'total_features': total_features,
    'seq_min': seq_min,
    'seq_max': seq_max,
    'position_order': position_order,
}, model_path)
print(f"  ✅ 모델 저장: {model_path}")


# ============================================================
# 최종 요약
# ============================================================
print("\n" + "=" * 60)
print("📋 최종 요약")
print("=" * 60)

print(f"""
  매치: {MATCH_ID}
  결과: {'블루팀 승리' if blue_win else '레드팀 승리'}
  
  모델 정보:
    입력 피처: {total_features}개 (10명 × {len(feature_columns)}피처)
    유효 피처: {total_features - constant_features}개 (변동 있는 것만)
    파라미터 수: {total_params:,}개
  
  학습 결과:
    Epochs: {num_epochs}
    최종 Loss: {losses[-1]:.4f}
  
  분별 승률:
    시작: {per_minute_probs[0]:.1%}
    최고: {max(per_minute_probs):.1%} ({per_minute_probs.index(max(per_minute_probs))}분)
    최저: {min(per_minute_probs):.1%} ({per_minute_probs.index(min(per_minute_probs))}분)
    마지막: {per_minute_probs[-1]:.1%}
  
  생성된 파일:
    ├── {chart_path}     (분석 그래프)
    ├── {loss_path}      (Loss 그래프)
    └── {model_path}     (모델 가중치)

  ⚠️ 주의: 1경기로 학습했으므로 과적합 상태입니다.
  → 실제 학습은 수천 경기 데이터가 필요합니다.
  → 이 스크립트는 파이프라인 동작 확인 목적입니다.
""")

print("✅ 완료! lstm_results 폴더를 확인하세요.")
