"""
몇대몇 프로젝트 - Riot API 매치 타임라인 전체 데이터 추출 스크립트
사용법: python fetch_match_data.py [API_KEY]
"""

import requests
import json
import csv
import os
import sys
from datetime import datetime

# ===== 설정 =====
PUUID = "rp-kxAxBcIZE2jC3YyR3OGtKPG4Df4QtFKs0b4JI0HQHrWjtx7LI02JtgKtQtSuSzmYkuQa86czL6Q"
MATCH_ID = "KR_8168169064"

# API 키를 인자로 받거나 직접 입력
if len(sys.argv) > 1:
    API_KEY = sys.argv[1]
else:
    API_KEY = input("Riot API Key를 입력하세요: ").strip()

# ===== API 호출 함수 =====
def api_call(url):
    """Riot API 호출"""
    full_url = f"{url}{'&' if '?' in url else '?'}api_key={API_KEY}"
    print(f"  요청 중: {url[:80]}...")
    response = requests.get(full_url)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"  ❌ 에러: {response.status_code} - {response.text[:200]}")
        return None

# ===== 1. 매치 기본 정보 가져오기 =====
print("\n" + "="*60)
print("📊 매치 기본 정보 가져오기")
print("="*60)

match_info = api_call(f"https://asia.api.riotgames.com/lol/match/v5/matches/{MATCH_ID}")
if not match_info:
    print("매치 정보를 가져올 수 없습니다. API 키를 확인하세요.")
    sys.exit(1)

# 기본 정보 출력
info = match_info["info"]
print(f"\n  매치 ID: {MATCH_ID}")
print(f"  게임 모드: {info['gameMode']}")
print(f"  게임 시간: {info['gameDuration']}초 ({info['gameDuration']//60}분 {info['gameDuration']%60}초)")
print(f"  게임 버전: {info['gameVersion']}")

# 참가자 정보 정리
participants = info["participants"]
print(f"\n  {'팀':>4} | {'포지션':>6} | {'챔피언':<14} | {'KDA':>10} | {'골드':>6} | {'레벨':>3} | {'승패':>4}")
print("  " + "-"*70)

player_info = {}  # participantId → 정보 매핑
for p in participants:
    team = "블루" if p["teamId"] == 100 else "레드"
    win = "승" if p["win"] else "패"
    kda = f"{p['kills']}/{p['deaths']}/{p['assists']}"
    pos = p.get("individualPosition", p.get("teamPosition", "?"))
    print(f"  {team:>4} | {pos:>6} | {p['championName']:<14} | {kda:>10} | {p['goldEarned']:>6} | {p['champLevel']:>3} | {win:>4}")
    
    player_info[p["participantId"]] = {
        "team": team,
        "teamId": p["teamId"],
        "position": pos,
        "champion": p["championName"],
        "win": p["win"],
        "puuid": p["puuid"]
    }

# 트수수트 찾기
my_participant_id = None
for p in participants:
    if p["puuid"] == PUUID:
        my_participant_id = p["participantId"]
        print(f"\n  ⭐ 트수수트 = participantId {my_participant_id} ({p['championName']}, {p.get('individualPosition', '?')})")
        break

# ===== 2. 타임라인 데이터 가져오기 =====
print("\n" + "="*60)
print("📊 타임라인 데이터 가져오기")
print("="*60)

timeline = api_call(f"https://asia.api.riotgames.com/lol/match/v5/matches/{MATCH_ID}/timeline")
if not timeline:
    print("타임라인 데이터를 가져올 수 없습니다.")
    sys.exit(1)

frames = timeline["info"]["frames"]
print(f"  총 {len(frames)}개 프레임 (0분 ~ {len(frames)-1}분)")

# ===== 3. 전체 데이터를 CSV로 저장 =====
print("\n" + "="*60)
print("📊 전체 participantFrames 데이터 → CSV 변환")
print("="*60)

# 3-1. participantFrames에서 모든 필드 추출
all_rows = []

for frame_idx, frame in enumerate(frames):
    timestamp_min = frame["timestamp"] / 60000  # ms → 분
    
    pframes = frame.get("participantFrames", {})
    
    for pid_str, pdata in pframes.items():
        pid = int(pid_str)
        pinfo = player_info.get(pid, {})
        
        row = {
            "frame": frame_idx,
            "timestamp_min": round(timestamp_min, 1),
            "participantId": pid,
            "team": pinfo.get("team", "?"),
            "teamId": pinfo.get("teamId", 0),
            "position": pinfo.get("position", "?"),
            "champion": pinfo.get("champion", "?"),
            "win": pinfo.get("win", False),
            "is_me": pid == my_participant_id,
        }
        
        # 기본 스탯
        row["currentGold"] = pdata.get("currentGold", 0)
        row["totalGold"] = pdata.get("totalGold", 0)
        row["goldPerSecond"] = pdata.get("goldPerSecond", 0)
        row["level"] = pdata.get("level", 0)
        row["xp"] = pdata.get("xp", 0)
        row["minionsKilled"] = pdata.get("minionsKilled", 0)
        row["jungleMinionsKilled"] = pdata.get("jungleMinionsKilled", 0)
        row["timeEnemySpentControlled"] = pdata.get("timeEnemySpentControlled", 0)
        
        # 위치
        pos = pdata.get("position", {})
        row["position_x"] = pos.get("x", 0)
        row["position_y"] = pos.get("y", 0)
        
        # championStats (모든 필드)
        cstats = pdata.get("championStats", {})
        for key, val in cstats.items():
            row[f"cs_{key}"] = val
        
        # damageStats (모든 필드)
        dstats = pdata.get("damageStats", {})
        for key, val in dstats.items():
            row[f"ds_{key}"] = val
        
        all_rows.append(row)

# CSV 저장
output_dir = "match_data"
os.makedirs(output_dir, exist_ok=True)

csv_file_participants = os.path.join(output_dir, f"{MATCH_ID}_participants.csv")
if all_rows:
    fieldnames = list(all_rows[0].keys())
    with open(csv_file_participants, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"  ✅ 저장 완료: {csv_file_participants}")
    print(f"     {len(all_rows)} 행 × {len(fieldnames)} 열")
    print(f"     피처 목록: {', '.join(fieldnames[:10])}... 외 {len(fieldnames)-10}개")

# ===== 4. 이벤트 데이터 → CSV 변환 =====
print("\n" + "="*60)
print("📊 이벤트 데이터 → CSV 변환")
print("="*60)

event_rows = []
for frame_idx, frame in enumerate(frames):
    timestamp_min = frame["timestamp"] / 60000
    
    for event in frame.get("events", []):
        event_row = {
            "frame": frame_idx,
            "timestamp_min": round(timestamp_min, 1),
            "timestamp_ms": event.get("timestamp", 0),
            "type": event.get("type", ""),
            "participantId": event.get("participantId", ""),
            "killerId": event.get("killerId", ""),
            "victimId": event.get("victimId", ""),
            "assistingParticipantIds": str(event.get("assistingParticipantIds", [])),
            "itemId": event.get("itemId", ""),
            "skillSlot": event.get("skillSlot", ""),
            "levelUpType": event.get("levelUpType", ""),
            "wardType": event.get("wardType", ""),
            "creatorId": event.get("creatorId", ""),
            "buildingType": event.get("buildingType", ""),
            "laneType": event.get("laneType", ""),
            "towerType": event.get("towerType", ""),
            "monsterType": event.get("monsterType", ""),
            "monsterSubType": event.get("monsterSubType", ""),
            "teamId": event.get("teamId", ""),
            "bounty": event.get("bounty", ""),
            "killStreakLength": event.get("killStreakLength", ""),
        }
        
        # 위치 정보
        position = event.get("position", {})
        event_row["pos_x"] = position.get("x", "")
        event_row["pos_y"] = position.get("y", "")
        
        # victimDamageDealt / victimDamageReceived (킬 이벤트에 포함)
        if "victimDamageDealt" in event:
            event_row["victimDamageDealt_count"] = len(event["victimDamageDealt"])
        if "victimDamageReceived" in event:
            event_row["victimDamageReceived_count"] = len(event["victimDamageReceived"])
        
        event_rows.append(event_row)

csv_file_events = os.path.join(output_dir, f"{MATCH_ID}_events.csv")
if event_rows:
    # 모든 행에서 키를 모아서 전체 필드명 생성
    all_keys = []
    for row in event_rows:
        for key in row.keys():
            if key not in all_keys:
                all_keys.append(key)
    fieldnames_events = all_keys
    with open(csv_file_events, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_events, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(event_rows)
    print(f"  ✅ 저장 완료: {csv_file_events}")
    print(f"     {len(event_rows)} 행 × {len(fieldnames_events)} 열")

# ===== 5. 팀 단위 집계 → CSV =====
print("\n" + "="*60)
print("📊 팀 단위 집계 데이터 → CSV 변환")
print("="*60)

# 이벤트에서 킬/타워/드래곤 등 누적 카운트
blue_kills = 0
red_kills = 0
blue_towers = 0
red_towers = 0
blue_dragons = 0
red_dragons = 0
blue_barons = 0
red_barons = 0
blue_heralds = 0
red_heralds = 0

team_rows = []

for frame_idx, frame in enumerate(frames):
    timestamp_min = frame["timestamp"] / 60000
    
    # 이벤트에서 누적 카운트 업데이트
    for event in frame.get("events", []):
        etype = event.get("type", "")
        
        if etype == "CHAMPION_KILL":
            killer_id = event.get("killerId", 0)
            if killer_id in [1,2,3,4,5]:
                blue_kills += 1
            elif killer_id in [6,7,8,9,10]:
                red_kills += 1
        
        elif etype == "BUILDING_KILL":
            team_id = event.get("teamId", 0)
            if team_id == 200:  # 레드팀 타워가 파괴됨 = 블루팀이 부숨
                blue_towers += 1
            elif team_id == 100:
                red_towers += 1
        
        elif etype == "ELITE_MONSTER_KILL":
            killer_team = event.get("killerTeamId", event.get("teamId", 0))
            monster = event.get("monsterType", "")
            if monster == "DRAGON":
                if killer_team == 100:
                    blue_dragons += 1
                else:
                    red_dragons += 1
            elif monster == "BARON_NASHOR":
                if killer_team == 100:
                    blue_barons += 1
                else:
                    red_barons += 1
            elif monster == "RIFTHERALD":
                if killer_team == 100:
                    blue_heralds += 1
                else:
                    red_heralds += 1
    
    # participantFrames에서 팀별 합산
    pframes = frame.get("participantFrames", {})
    
    blue_gold = 0
    red_gold = 0
    blue_xp = 0
    red_xp = 0
    blue_cs = 0
    red_cs = 0
    blue_level = 0
    red_level = 0
    blue_dmg = 0
    red_dmg = 0
    blue_dmg_taken = 0
    red_dmg_taken = 0
    
    for pid_str, pdata in pframes.items():
        pid = int(pid_str)
        total_gold = pdata.get("totalGold", 0)
        xp = pdata.get("xp", 0)
        cs = pdata.get("minionsKilled", 0) + pdata.get("jungleMinionsKilled", 0)
        level = pdata.get("level", 0)
        dmg = pdata.get("damageStats", {}).get("totalDamageDoneToChampions", 0)
        dmg_taken = pdata.get("damageStats", {}).get("totalDamageTaken", 0)
        
        if pid <= 5:  # 블루팀
            blue_gold += total_gold
            blue_xp += xp
            blue_cs += cs
            blue_level += level
            blue_dmg += dmg
            blue_dmg_taken += dmg_taken
        else:  # 레드팀
            red_gold += total_gold
            red_xp += xp
            red_cs += cs
            red_level += level
            red_dmg += dmg
            red_dmg_taken += dmg_taken
    
    team_row = {
        "frame": frame_idx,
        "timestamp_min": round(timestamp_min, 1),
        # 블루팀
        "blue_totalGold": blue_gold,
        "blue_totalXp": blue_xp,
        "blue_totalCs": blue_cs,
        "blue_totalLevel": blue_level,
        "blue_totalDmgToChamps": blue_dmg,
        "blue_totalDmgTaken": blue_dmg_taken,
        "blue_kills": blue_kills,
        "blue_towers": blue_towers,
        "blue_dragons": blue_dragons,
        "blue_barons": blue_barons,
        "blue_heralds": blue_heralds,
        # 레드팀
        "red_totalGold": red_gold,
        "red_totalXp": red_xp,
        "red_totalCs": red_cs,
        "red_totalLevel": red_level,
        "red_totalDmgToChamps": red_dmg,
        "red_totalDmgTaken": red_dmg_taken,
        "red_kills": red_kills,
        "red_towers": red_towers,
        "red_dragons": red_dragons,
        "red_barons": red_barons,
        "red_heralds": red_heralds,
        # 차이 (블루 - 레드)
        "diff_gold": blue_gold - red_gold,
        "diff_xp": blue_xp - red_xp,
        "diff_cs": blue_cs - red_cs,
        "diff_level": blue_level - red_level,
        "diff_dmg": blue_dmg - red_dmg,
        "diff_kills": blue_kills - red_kills,
        "diff_towers": blue_towers - red_towers,
        "diff_dragons": blue_dragons - red_dragons,
    }
    
    team_rows.append(team_row)

csv_file_team = os.path.join(output_dir, f"{MATCH_ID}_team_summary.csv")
if team_rows:
    fieldnames_team = list(team_rows[0].keys())
    with open(csv_file_team, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_team)
        writer.writeheader()
        writer.writerows(team_rows)
    print(f"  ✅ 저장 완료: {csv_file_team}")
    print(f"     {len(team_rows)} 행 × {len(fieldnames_team)} 열")

# ===== 6. 원본 JSON도 저장 =====
print("\n" + "="*60)
print("📊 원본 JSON 저장")
print("="*60)

json_file_match = os.path.join(output_dir, f"{MATCH_ID}_match_info.json")
with open(json_file_match, "w", encoding="utf-8") as f:
    json.dump(match_info, f, ensure_ascii=False, indent=2)
print(f"  ✅ 저장 완료: {json_file_match}")

json_file_timeline = os.path.join(output_dir, f"{MATCH_ID}_timeline.json")
with open(json_file_timeline, "w", encoding="utf-8") as f:
    json.dump(timeline, f, ensure_ascii=False, indent=2)
print(f"  ✅ 저장 완료: {json_file_timeline}")

# ===== 7. 요약 출력 =====
print("\n" + "="*60)
print("📋 최종 요약")
print("="*60)

# 블루팀 승패 확인
blue_win = any(p["win"] for p in participants if p["teamId"] == 100)

print(f"""
  매치 ID:    {MATCH_ID}
  게임 시간:  {info['gameDuration']//60}분 {info['gameDuration']%60}초
  결과:       {'블루팀 승리' if blue_win else '레드팀 승리'}
  프레임 수:  {len(frames)}개 (0분 ~ {len(frames)-1}분)
  
  생성된 파일:
  ├── {csv_file_participants}   (개인별 전체 데이터)
  ├── {csv_file_events}         (이벤트 데이터)
  ├── {csv_file_team}           (팀 단위 집계)
  ├── {json_file_match}         (원본 매치 정보 JSON)
  └── {json_file_timeline}      (원본 타임라인 JSON)

  📌 개인별 데이터 피처 수: {len(fieldnames)}개
  📌 이벤트 종류: {len(set(e['type'] for e in event_rows))}종
  📌 팀 집계 피처 수: {len(fieldnames_team)}개
""")

print("  개인별 데이터 전체 피처 목록:")
for i, fn in enumerate(fieldnames):
    print(f"    {i+1:3d}. {fn}")

print(f"\n  이벤트 종류 목록:")
event_types = sorted(set(e["type"] for e in event_rows))
for et in event_types:
    count = sum(1 for e in event_rows if e["type"] == et)
    print(f"    - {et} ({count}건)")

print("\n✅ 완료! match_data 폴더를 확인하세요.")
