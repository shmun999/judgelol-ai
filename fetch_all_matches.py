"""
몇대몇 프로젝트 - 트수수트 전체 매치 데이터 수집
사용법: python fetch_all_matches.py [API_KEY]

트수수트의 최근 5경기 데이터를 모두 수집합니다.
"""

import requests
import json
import csv
import os
import sys
import time

# ===== 설정 =====
PUUID = "rp-kxAxBcIZE2jC3YyR3OGtKPG4Df4QtFKs0b4JI0HQHrWjtx7LI02JtgKtQtSuSzmYkuQa86czL6Q"

MATCH_IDS = [
    "KR_8168169064",  # 이미 수집 완료
    "KR_8168086875",
    "KR_8168011672",
    "KR_8161375887",
    "KR_8161322501",
]

if len(sys.argv) > 1:
    API_KEY = sys.argv[1]
else:
    API_KEY = input("Riot API Key를 입력하세요: ").strip()

OUTPUT_DIR = "match_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def api_call(url):
    """Riot API 호출 (Rate Limit 대응)"""
    full_url = f"{url}{'&' if '?' in url else '?'}api_key={API_KEY}"
    response = requests.get(full_url)
    
    if response.status_code == 200:
        return response.json()
    elif response.status_code == 429:
        # Rate Limit 초과 → 대기 후 재시도
        retry_after = int(response.headers.get('Retry-After', 10))
        print(f"    ⏳ Rate Limit 초과. {retry_after}초 대기...")
        time.sleep(retry_after + 1)
        return api_call(url)  # 재시도
    else:
        print(f"    ❌ 에러: {response.status_code}")
        return None


def process_match(match_id):
    """한 경기의 모든 데이터를 수집하고 CSV로 저장"""
    
    print(f"\n{'='*60}")
    print(f"📊 매치 수집: {match_id}")
    print(f"{'='*60}")
    
    # 이미 수집된 파일이 있으면 스킵
    csv_check = os.path.join(OUTPUT_DIR, f"{match_id}_participants.csv")
    if os.path.exists(csv_check):
        print(f"  ⏩ 이미 수집됨. 스킵합니다.")
        return True
    
    # 1. 매치 기본 정보
    print(f"  [1/2] 매치 정보 가져오는 중...")
    match_info = api_call(f"https://asia.api.riotgames.com/lol/match/v5/matches/{match_id}")
    if not match_info:
        print(f"  ❌ 매치 정보 실패")
        return False
    
    time.sleep(1)  # Rate Limit 방지
    
    # 2. 타임라인 데이터
    print(f"  [2/2] 타임라인 데이터 가져오는 중...")
    timeline = api_call(f"https://asia.api.riotgames.com/lol/match/v5/matches/{match_id}/timeline")
    if not timeline:
        print(f"  ❌ 타임라인 실패")
        return False
    
    time.sleep(1)
    
    # 기본 정보 출력
    info = match_info["info"]
    duration = info["gameDuration"]
    print(f"  게임 시간: {duration//60}분 {duration%60}초")
    
    # 참가자 정보 정리
    participants = info["participants"]
    player_info = {}
    
    blue_win = None
    
    print(f"  {'팀':>4} | {'포지션':>6} | {'챔피언':<14} | {'KDA':>10} | {'승패':>4}")
    print("  " + "-"*50)
    
    for p in participants:
        team = "블루" if p["teamId"] == 100 else "레드"
        win_str = "승" if p["win"] else "패"
        kda = f"{p['kills']}/{p['deaths']}/{p['assists']}"
        pos = p.get("individualPosition", p.get("teamPosition", "?"))
        
        is_me = p["puuid"] == PUUID
        marker = " ⭐" if is_me else ""
        print(f"  {team:>4} | {pos:>6} | {p['championName']:<14} | {kda:>10} | {win_str:>4}{marker}")
        
        player_info[p["participantId"]] = {
            "team": team,
            "teamId": p["teamId"],
            "position": pos,
            "champion": p["championName"],
            "win": p["win"],
            "puuid": p["puuid"]
        }
        
        if p["teamId"] == 100:
            blue_win = p["win"]
    
    # === CSV 1: participants ===
    frames = timeline["info"]["frames"]
    all_rows = []
    
    for frame_idx, frame in enumerate(frames):
        timestamp_min = frame["timestamp"] / 60000
        pframes = frame.get("participantFrames", {})
        
        for pid_str, pdata in pframes.items():
            pid = int(pid_str)
            pinfo = player_info.get(pid, {})
            
            row = {
                "match_id": match_id,
                "frame": frame_idx,
                "timestamp_min": round(timestamp_min, 1),
                "participantId": pid,
                "team": pinfo.get("team", "?"),
                "teamId": pinfo.get("teamId", 0),
                "position": pinfo.get("position", "?"),
                "champion": pinfo.get("champion", "?"),
                "win": pinfo.get("win", False),
                "is_me": pinfo.get("puuid", "") == PUUID,
                "blue_win": blue_win,
            }
            
            row["currentGold"] = pdata.get("currentGold", 0)
            row["totalGold"] = pdata.get("totalGold", 0)
            row["goldPerSecond"] = pdata.get("goldPerSecond", 0)
            row["level"] = pdata.get("level", 0)
            row["xp"] = pdata.get("xp", 0)
            row["minionsKilled"] = pdata.get("minionsKilled", 0)
            row["jungleMinionsKilled"] = pdata.get("jungleMinionsKilled", 0)
            row["timeEnemySpentControlled"] = pdata.get("timeEnemySpentControlled", 0)
            
            pos_data = pdata.get("position", {})
            row["position_x"] = pos_data.get("x", 0)
            row["position_y"] = pos_data.get("y", 0)
            
            for key, val in pdata.get("championStats", {}).items():
                row[f"cs_{key}"] = val
            
            for key, val in pdata.get("damageStats", {}).items():
                row[f"ds_{key}"] = val
            
            all_rows.append(row)
    
    # CSV 저장
    csv_path = os.path.join(OUTPUT_DIR, f"{match_id}_participants.csv")
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"  ✅ 저장: {csv_path} ({len(all_rows)}행 × {len(fieldnames)}열)")
    
    # === CSV 2: team_summary ===
    blue_kills = red_kills = 0
    blue_towers = red_towers = 0
    blue_dragons = red_dragons = 0
    blue_barons = red_barons = 0
    blue_heralds = red_heralds = 0
    
    team_rows = []
    
    for frame_idx, frame in enumerate(frames):
        timestamp_min = frame["timestamp"] / 60000
        
        for event in frame.get("events", []):
            etype = event.get("type", "")
            if etype == "CHAMPION_KILL":
                kid = event.get("killerId", 0)
                if kid in [1,2,3,4,5]: blue_kills += 1
                elif kid in [6,7,8,9,10]: red_kills += 1
            elif etype == "BUILDING_KILL":
                tid = event.get("teamId", 0)
                if tid == 200: blue_towers += 1
                elif tid == 100: red_towers += 1
            elif etype == "ELITE_MONSTER_KILL":
                kt = event.get("killerTeamId", event.get("teamId", 0))
                mt = event.get("monsterType", "")
                if mt == "DRAGON":
                    if kt == 100: blue_dragons += 1
                    else: red_dragons += 1
                elif mt == "BARON_NASHOR":
                    if kt == 100: blue_barons += 1
                    else: red_barons += 1
                elif mt == "RIFTHERALD":
                    if kt == 100: blue_heralds += 1
                    else: red_heralds += 1
        
        pframes = frame.get("participantFrames", {})
        bg = rg = bx = rx = bc = rc = bl = rl = bd = rd = bdt = rdt = 0
        
        for pid_str, pdata in pframes.items():
            pid = int(pid_str)
            g = pdata.get("totalGold", 0)
            x = pdata.get("xp", 0)
            c = pdata.get("minionsKilled", 0) + pdata.get("jungleMinionsKilled", 0)
            l = pdata.get("level", 0)
            d = pdata.get("damageStats", {}).get("totalDamageDoneToChampions", 0)
            dt = pdata.get("damageStats", {}).get("totalDamageTaken", 0)
            
            if pid <= 5:
                bg += g; bx += x; bc += c; bl += l; bd += d; bdt += dt
            else:
                rg += g; rx += x; rc += c; rl += l; rd += d; rdt += dt
        
        team_rows.append({
            "match_id": match_id, "frame": frame_idx, "timestamp_min": round(timestamp_min, 1),
            "blue_totalGold": bg, "blue_totalXp": bx, "blue_totalCs": bc, "blue_totalLevel": bl,
            "blue_totalDmgToChamps": bd, "blue_totalDmgTaken": bdt,
            "blue_kills": blue_kills, "blue_towers": blue_towers,
            "blue_dragons": blue_dragons, "blue_barons": blue_barons, "blue_heralds": blue_heralds,
            "red_totalGold": rg, "red_totalXp": rx, "red_totalCs": rc, "red_totalLevel": rl,
            "red_totalDmgToChamps": rd, "red_totalDmgTaken": rdt,
            "red_kills": red_kills, "red_towers": red_towers,
            "red_dragons": red_dragons, "red_barons": red_barons, "red_heralds": red_heralds,
            "diff_gold": bg - rg, "diff_xp": bx - rx, "diff_cs": bc - rc,
            "diff_level": bl - rl, "diff_dmg": bd - rd,
            "diff_kills": blue_kills - red_kills, "diff_towers": blue_towers - red_towers,
            "diff_dragons": blue_dragons - red_dragons,
            "blue_win": blue_win,
        })
    
    team_csv = os.path.join(OUTPUT_DIR, f"{match_id}_team_summary.csv")
    if team_rows:
        fnames = list(team_rows[0].keys())
        with open(team_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fnames)
            writer.writeheader()
            writer.writerows(team_rows)
        print(f"  ✅ 저장: {team_csv} ({len(team_rows)}행)")
    
    # JSON 저장
    with open(os.path.join(OUTPUT_DIR, f"{match_id}_match_info.json"), "w", encoding="utf-8") as f:
        json.dump(match_info, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, f"{match_id}_timeline.json"), "w", encoding="utf-8") as f:
        json.dump(timeline, f, ensure_ascii=False, indent=2)
    
    print(f"  ✅ JSON 저장 완료")
    return True


# ===== 메인 실행 =====
print("="*60)
print("⚖️  몇대몇 - 전체 매치 데이터 수집")
print(f"  대상: 트수수트#KR1 최근 {len(MATCH_IDS)}경기")
print("="*60)

success = 0
fail = 0

for i, match_id in enumerate(MATCH_IDS):
    print(f"\n[{i+1}/{len(MATCH_IDS)}] {match_id}")
    if process_match(match_id):
        success += 1
    else:
        fail += 1
    
    # 매치 간 대기 (Rate Limit 방지)
    if i < len(MATCH_IDS) - 1:
        print("  ⏳ 2초 대기 (Rate Limit 방지)...")
        time.sleep(2)

print(f"\n{'='*60}")
print(f"📋 수집 완료: 성공 {success}건, 실패 {fail}건")
print(f"  파일 위치: {OUTPUT_DIR}/")
print(f"{'='*60}")
