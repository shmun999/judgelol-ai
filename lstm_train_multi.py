"""
몇대몇 프로젝트 - LSTM 승률 예측 모델 (다중 경기 학습)
사용법: python lstm_train_multi.py

match_data 폴더 안의 모든 _participants.csv 파일을 읽어서 학습합니다.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import glob
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

DATA_DIR = "match_data"
OUTPUT_DIR = "lstm_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("⚖️  몇대몇 - LSTM 다중 경기 학습")
print("=" * 60)


# ============================================================
# 1단계: 전체 매치 데이터 로드
# ============================================================
print("\n📊 1단계: 전체 매치 데이터 로드")
print("-" * 40)

csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*_participants.csv")))
print(f"  발견된 매치 파일: {len(csv_files)}개")

# 식별용 열
id_columns = ['match_id', 'frame', 'timestamp_min', 'participantId', 'team', 'teamId',
              'position', 'champion', 'win', 'is_me', 'blue_win']

all_matches = []  # (DataFrame, blue_win) 리스트
feature_columns = None

for csv_file in csv_files:
    df = pd.read_csv(csv_file)
    match_id = os.path.basename(csv_file).replace("_participants.csv", "")
    
    # match_id 열이 없으면 추가 (이전 스크립트 호환)
    if 'match_id' not in df.columns:
        df['match_id'] = match_id
    
    # blue_win 열이 없으면 추가
    if 'blue_win' not in df.columns:
        blue_win = df[df['teamId'] == 100]['win'].iloc[0]
        df['blue_win'] = blue_win
    else:
        blue_win = df['blue_win'].iloc[0]
    
    # 피처 열 결정 (첫 번째 파일 기준)
    if feature_columns is None:
        feature_columns = [col for col in df.columns if col not in id_columns]
    
    frames = df['frame'].nunique()
    result = "블루 승" if blue_win else "레드 승"
    print(f"  {match_id}: {frames}분, {result}")
    
    all_matches.append((df, blue_win))

print(f"\n  총 매치 수: {len(all_matches)}개")
print(f"  피처 수 (1인당): {len(feature_columns)}개")
print(f"  총 피처 수 (10명): {len(feature_columns) * 10}개")

total_features = len(feature_columns) * 10
position_order = ['TOP', 'JUNGLE', 'MIDDLE', 'BOTTOM', 'UTILITY']


# ============================================================
# 2단계: 데이터 전처리
# ============================================================
print("\n📊 2단계: 데이터 전처리")
print("-" * 40)

def build_sequence(df, feature_columns):
    """한 경기 DataFrame → (T, 10*F) numpy array"""
    df[feature_columns] = df[feature_columns].fillna(0)
    frames = sorted(df['frame'].unique())
    sequence = []
    
    for f in frames:
        frame_data = df[df['frame'] == f]
        vector = []
        
        for team_id in [100, 200]:
            for pos in position_order:
                player = frame_data[(frame_data['teamId'] == team_id) & (frame_data['position'] == pos)]
                if len(player) > 0:
                    vector.extend(player[feature_columns].values[0])
                else:
                    vector.extend([0] * len(feature_columns))
        
        sequence.append(vector)
    
    return np.array(sequence, dtype=np.float32)


# 모든 매치를 시퀀스로 변환
sequences = []
labels = []

for df, blue_win in all_matches:
    seq = build_sequence(df, feature_columns)
    sequences.append(seq)
    labels.append(1 if blue_win else 0)
    
    # 데이터 증강: 블루/레드 뒤집기
    # 블루 데이터(0~4)와 레드 데이터(5~9)를 스왑
    n_feat = len(feature_columns)
    seq_flipped = np.copy(seq)
    for t in range(len(seq)):
        blue_part = seq[t][:5 * n_feat]
        red_part = seq[t][5 * n_feat:]
        seq_flipped[t] = np.concatenate([red_part, blue_part])
    sequences.append(seq_flipped)
    labels.append(0 if blue_win else 1)  # 라벨도 뒤집기

print(f"  원본 매치: {len(all_matches)}개")
print(f"  증강 후: {len(sequences)}개 (블루/레드 뒤집기)")

for i, (seq, label) in enumerate(zip(sequences, labels)):
    print(f"    [{i}] shape={seq.shape}, label={label} ({'블루 승' if label==1 else '레드 승'})")


# ============================================================
# 3단계: 정규화
# ============================================================
print("\n📊 3단계: 정규화")
print("-" * 40)

# 전체 데이터에서 min/max 계산
all_data = np.concatenate(sequences, axis=0)
global_min = all_data.min(axis=0)
global_max = all_data.max(axis=0)
diff = global_max - global_min
diff[diff == 0] = 1

sequences_norm = []
for seq in sequences:
    seq_norm = (seq - global_min) / diff
    sequences_norm.append(seq_norm)

constant_features = np.sum(global_max == global_min)
print(f"  전체 데이터 shape: {all_data.shape}")
print(f"  상수 피처: {constant_features}개 / {total_features}개")
print(f"  유효 피처: {total_features - constant_features}개")


# ============================================================
# 4단계: Dataset / DataLoader
# ============================================================
print("\n📊 4단계: Dataset 생성")
print("-" * 40)

class MatchDataset(Dataset):
    def __init__(self, sequences, labels, min_length=3):
        self.samples = []
        for seq, label in zip(sequences, labels):
            T = seq.shape[0]
            for t in range(min_length, T + 1):
                self.samples.append((
                    torch.FloatTensor(seq[:t]),
                    torch.FloatTensor([label])
                ))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]

def collate_fn(batch):
    sequences = [item[0] for item in batch]
    labels_batch = [item[1] for item in batch]
    max_len = max(seq.shape[0] for seq in sequences)
    feature_dim = sequences[0].shape[1]
    padded = torch.zeros(len(sequences), max_len, feature_dim)
    lengths = []
    for i, seq in enumerate(sequences):
        length = seq.shape[0]
        padded[i, :length, :] = seq
        lengths.append(length)
    return padded, torch.stack(labels_batch), torch.LongTensor(lengths)

# Train/Val 분리 (80/20)
np.random.seed(42)
n_total = len(sequences_norm)
indices = np.random.permutation(n_total)
n_train = max(int(n_total * 0.8), 1)

train_seqs = [sequences_norm[i] for i in indices[:n_train]]
train_labels = [labels[i] for i in indices[:n_train]]
val_seqs = [sequences_norm[i] for i in indices[n_train:]]
val_labels = [labels[i] for i in indices[n_train:]]

# val이 비어있으면 train에서 일부 사용
if len(val_seqs) == 0:
    val_seqs = train_seqs[:1]
    val_labels = train_labels[:1]

train_dataset = MatchDataset(train_seqs, train_labels, min_length=3)
val_dataset = MatchDataset(val_seqs, val_labels, min_length=3)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

print(f"  Train: {len(train_seqs)}개 매치 → {len(train_dataset)}개 샘플")
print(f"  Val:   {len(val_seqs)}개 매치 → {len(val_dataset)}개 샘플")


# ============================================================
# 5단계: LSTM 모델
# ============================================================
print("\n📊 5단계: LSTM 모델 생성")
print("-" * 40)

class LoLWinPredictor(nn.Module):
    def __init__(self, input_size, hidden_size1=128, hidden_size2=64, dropout=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=input_size, hidden_size=hidden_size1,
                            batch_first=True, dropout=dropout)
        self.lstm2 = nn.LSTM(input_size=hidden_size1, hidden_size=hidden_size2,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, lengths=None):
        out1, _ = self.lstm1(x)
        out2, _ = self.lstm2(out1)
        if lengths is not None:
            idx = (lengths - 1).unsqueeze(1).unsqueeze(2).expand(-1, 1, out2.size(2))
            last_output = out2.gather(1, idx).squeeze(1)
        else:
            last_output = out2[:, -1, :]
        return self.fc(last_output)
    
    def predict_per_minute(self, sequence):
        self.eval()
        predictions = []
        with torch.no_grad():
            for t in range(1, len(sequence) + 1):
                x = torch.FloatTensor(sequence[:t]).unsqueeze(0)
                pred = self.forward(x)
                predictions.append(pred.item())
        return predictions

model = LoLWinPredictor(input_size=total_features)
total_params = sum(p.numel() for p in model.parameters())
print(f"  입력: {total_features} (10명 × {len(feature_columns)}피처)")
print(f"  구조: LSTM(128) → LSTM(64) → FC(32) → Sigmoid")
print(f"  파라미터: {total_params:,}개")


# ============================================================
# 6단계: 학습
# ============================================================
print("\n📊 6단계: 학습")
print("-" * 40)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 100
train_losses = []
val_losses = []
best_val_loss = float('inf')
patience = 15
patience_counter = 0

for epoch in range(num_epochs):
    # Train
    model.train()
    epoch_train_loss = 0
    n_train_batches = 0
    
    for batch_x, batch_y, batch_lengths in train_loader:
        optimizer.zero_grad()
        pred = model(batch_x, batch_lengths)
        loss = criterion(pred, batch_y)
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item()
        n_train_batches += 1
    
    avg_train_loss = epoch_train_loss / max(n_train_batches, 1)
    train_losses.append(avg_train_loss)
    
    # Validation
    model.eval()
    epoch_val_loss = 0
    n_val_batches = 0
    
    with torch.no_grad():
        for batch_x, batch_y, batch_lengths in val_loader:
            pred = model(batch_x, batch_lengths)
            loss = criterion(pred, batch_y)
            epoch_val_loss += loss.item()
            n_val_batches += 1
    
    avg_val_loss = epoch_val_loss / max(n_val_batches, 1)
    val_losses.append(avg_val_loss)
    
    # Early Stopping
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        # 최고 모델 저장
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))
    else:
        patience_counter += 1
    
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Patience: {patience_counter}/{patience}")
    
    if patience_counter >= patience:
        print(f"\n  ⏹️ Early Stopping at Epoch {epoch+1}")
        break

print(f"\n  최종 Train Loss: {train_losses[-1]:.4f}")
print(f"  최저 Val Loss: {best_val_loss:.4f}")

# 최고 모델 로드
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_model.pth")))


# ============================================================
# 7단계: 전체 매치 분석 (분별 승률 예측)
# ============================================================
print("\n📊 7단계: 전체 매치 분석")
print("-" * 40)

# 원본 매치만 분석 (증강 데이터 제외)
analysis_results = []

for i, (df, blue_win) in enumerate(all_matches):
    match_id = df['match_id'].iloc[0] if 'match_id' in df.columns else f"match_{i}"
    seq = build_sequence(df, feature_columns)
    seq_norm = (seq - global_min) / diff
    
    per_minute_probs = model.predict_per_minute(seq_norm)
    
    result = "블루 승" if blue_win else "레드 승"
    final_pred = "블루 승" if per_minute_probs[-1] > 0.5 else "레드 승"
    correct = "✅" if (per_minute_probs[-1] > 0.5) == blue_win else "❌"
    
    print(f"\n  [{match_id}] 실제: {result} | 예측: {final_pred} {correct}")
    print(f"    승률 변화: {per_minute_probs[0]:.1%} → {per_minute_probs[-1]:.1%}")
    
    # 급변 구간 탐지
    changes = []
    for t in range(1, len(per_minute_probs)):
        change = per_minute_probs[t] - per_minute_probs[t-1]
        changes.append((t, change))
    
    significant = [(m, c) for m, c in changes if abs(c) > 0.05]
    if significant:
        print(f"    급변 구간:")
        for minute, change in significant:
            direction = "블루↑" if change > 0 else "레드↑"
            print(f"      ⚡ {minute}분: {change:+.1%} ({direction})")
    
    analysis_results.append({
        "match_id": match_id,
        "blue_win": blue_win,
        "per_minute_probs": per_minute_probs,
        "changes": changes,
        "df": df,
    })


# ============================================================
# 8단계: 시각화
# ============================================================
print("\n📊 8단계: 시각화")
print("-" * 40)

n_matches = len(analysis_results)
fig, axes = plt.subplots(n_matches, 2, figsize=(16, 5 * n_matches))
fig.suptitle('몇대몇 AI 분석 - 전체 매치', fontsize=18, fontweight='bold', color='white')

if n_matches == 1:
    axes = axes.reshape(1, -1)

for i, result in enumerate(analysis_results):
    match_id = result["match_id"]
    probs = result["per_minute_probs"]
    changes = result["changes"]
    df_match = result["df"]
    blue_win = result["blue_win"]
    
    # 좌측: 승률 예측
    ax1 = axes[i][0]
    minutes = list(range(len(probs)))
    ax1.plot(minutes, probs, 'o-', color='#00e5e5', linewidth=2, markersize=5)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    
    for minute, change in changes:
        if abs(change) > 0.05:
            ax1.axvline(x=minute, color='red', alpha=0.3, linestyle='--')
    
    win_str = "블루 승" if blue_win else "레드 승"
    ax1.set_title(f'{match_id}\n({win_str})', color='white', fontsize=11)
    ax1.set_xlabel('시간 (분)', color='white')
    ax1.set_ylabel('블루팀 승률', color='white')
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.2)
    ax1.set_facecolor('#0a1628')
    ax1.tick_params(colors='white')
    for spine in ax1.spines.values():
        spine.set_color('#333333')
    
    # 우측: 팀 골드 격차
    ax2 = axes[i][1]
    team_csv = os.path.join(DATA_DIR, f"{match_id}_team_summary.csv")
    if os.path.exists(team_csv):
        team_df = pd.read_csv(team_csv)
        ax2.fill_between(team_df['frame'], team_df['diff_gold'], 0,
                        where=team_df['diff_gold'] >= 0, color='#00e5e5', alpha=0.3)
        ax2.fill_between(team_df['frame'], team_df['diff_gold'], 0,
                        where=team_df['diff_gold'] < 0, color='#ff4444', alpha=0.3)
        ax2.plot(team_df['frame'], team_df['diff_gold'], 'o-', color='white', linewidth=1.5, markersize=3)
        ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    ax2.set_title(f'골드 격차', color='white', fontsize=11)
    ax2.set_xlabel('시간 (분)', color='white')
    ax2.set_ylabel('골드 격차 (블루-레드)', color='white')
    ax2.grid(True, alpha=0.2)
    ax2.set_facecolor('#0a1628')
    ax2.tick_params(colors='white')
    for spine in ax2.spines.values():
        spine.set_color('#333333')

fig.patch.set_facecolor('#0a1628')
plt.tight_layout()

chart_path = os.path.join(OUTPUT_DIR, "all_matches_analysis.png")
plt.savefig(chart_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print(f"  ✅ 전체 매치 그래프: {chart_path}")

# Loss 그래프
fig2, ax = plt.subplots(figsize=(10, 5))
ax.plot(range(1, len(train_losses)+1), train_losses, '-', color='#00e5e5', linewidth=2, label='Train Loss')
ax.plot(range(1, len(val_losses)+1), val_losses, '-', color='#fbbf24', linewidth=2, label='Val Loss')
ax.set_xlabel('Epoch', color='white')
ax.set_ylabel('Loss (BCE)', color='white')
ax.set_title('학습 Loss 변화', color='white')
ax.legend()
ax.grid(True, alpha=0.2)
fig2.patch.set_facecolor('#0a1628')
ax.set_facecolor('#0a1628')
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_color('#333333')

loss_path = os.path.join(OUTPUT_DIR, "multi_match_loss.png")
plt.savefig(loss_path, dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close()
print(f"  ✅ Loss 그래프: {loss_path}")


# ============================================================
# 9단계: 모델 저장
# ============================================================
print("\n📊 9단계: 모델 및 설정 저장")
print("-" * 40)

model_path = os.path.join(OUTPUT_DIR, "model_multi.pth")
torch.save({
    'model_state_dict': model.state_dict(),
    'feature_columns': feature_columns,
    'total_features': total_features,
    'global_min': global_min,
    'global_max': global_max,
    'position_order': position_order,
    'n_matches_trained': len(all_matches),
}, model_path)
print(f"  ✅ 모델 저장: {model_path}")


# ============================================================
# 최종 요약
# ============================================================
print("\n" + "=" * 60)
print("📋 최종 요약")
print("=" * 60)

# 정확도 계산
correct_count = 0
for r in analysis_results:
    pred_win = r["per_minute_probs"][-1] > 0.5
    if pred_win == r["blue_win"]:
        correct_count += 1

accuracy = correct_count / len(analysis_results) * 100

print(f"""
  학습 데이터:
    원본 매치: {len(all_matches)}개
    증강 후: {len(sequences)}개 (블루/레드 뒤집기)
    Train 샘플: {len(train_dataset)}개
    Val 샘플: {len(val_dataset)}개

  모델 정보:
    입력 피처: {total_features}개 (10명 × {len(feature_columns)}피처)
    파라미터: {total_params:,}개
    학습 Epochs: {len(train_losses)}

  결과:
    최종 Train Loss: {train_losses[-1]:.4f}
    최저 Val Loss: {best_val_loss:.4f}
    최종 경기 예측 정확도: {accuracy:.0f}% ({correct_count}/{len(analysis_results)})

  생성된 파일:
    ├── {chart_path}
    ├── {loss_path}
    └── {model_path}

  ⚠️ {len(all_matches)}경기는 매우 적은 데이터입니다.
  → 의미 있는 학습을 위해서는 수천 경기가 필요합니다.
  → 현재 결과는 과적합일 가능성이 높습니다.
""")

print("✅ 완료!")
