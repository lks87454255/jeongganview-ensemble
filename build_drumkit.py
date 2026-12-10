#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_drumkit.py
================
정간보 만들기 "리듬" 줄의 녹음 드럼 세트(instruments/drumkit/)를 만듭니다.

원본: Virtuosity Drums (Versilian Studios · Karoryfer Samples), CC0-1.0
  https://github.com/sfzinstruments/virtuosity_drums  (저장소 LICENSE = CC0 1.0 Universal)
  라이선스상 출처 표기 의무는 없지만 pack.json·CREDITS.txt 에 적어 둡니다.

처리:
  1) 악기·세기마다 고른 원본(flac)을 마이크 여러 개(가까운 마이크 + 오버헤드 + 룸)로 받아 섞는다(묵직한 몸통 + 방 울림).
  2) 모노로 합치고 48kHz 로 바꾼 뒤 치는 순간 앞 무음을 1ms 만 남기고 자른다.
  3) 악기마다 길이를 자르고 끝을 30ms 페이드, 피크 정규화(PEAK) → 앱이 세기(velocity)로 크기를 정한다.
  4) pack.json: midi(악기 번호), vel(이 세기 이상에서 쓰는 층, 0~1), rootHz = 그 midi 주파수(앱이 음높이를 바꾸지 않음).

앱 midi 번호(DrumPatterns.kt 와 같게):
  36 킥 · 37 사이드스틱 · 38 스네어 · 42 닫힌 하이햇 · 45 낮은 탐 · 47 높은 탐 · 49 크래시

사용:
  python3 build_drumkit.py            # 받기(캐시 /tmp/vdrums) + instruments/drumkit/ 만들기
"""

import hashlib
import json
import os
import subprocess
import urllib.request
from urllib.parse import quote

import numpy as np
from scipy.io import wavfile

OWNER, REPO, BRANCH = "lks87454255", "jeongganview-ensemble", "main"
SRC_RAW = "https://raw.githubusercontent.com/sfzinstruments/virtuosity_drums/master/Samples"
CACHE = "/tmp/vdrums"
OUT_SR = 48000
PEAK = 0.32          # 앱 SAMPLE_GAIN 3.0 을 곱하면 약 0.96
KEY = "drumkit"

# (midi, 이름, 폴더, 연주법, 길이초, 마이크 섞기 {mic: 이득}, [(vel 하한, [원본 접미사…])])
#   접미사 = 파일 이름의 "_vl…" 부분(예: "vl3_rr1"). 같은 층에 여럿이면 번갈아 친다(round robin).
KIT = [
    (36, "킥", "kick", "kick_snon", 0.70, {"kickmic": 0.85, "oh": 0.45, "room": 0.40},
     [(0.0, ["vl2_rr1", "vl2_rr2"]), (0.45, ["vl3_rr1", "vl3_rr2"]), (0.8, ["vl4_rr1", "vl4_rr2"])]),
    (37, "사이드스틱", "snare", "snare_crossstick", 0.35, {"snaremic": 0.8, "oh": 0.5, "room": 0.3},
     [(0.0, ["vl6", "vl7"]), (0.6, ["vl13", "vl14"])]),
    (38, "스네어", "snare", "snare_center", 0.70, {"snaremic": 0.8, "oh": 0.5, "room": 0.45},
     [(0.0, ["vl14", "vl15"]), (0.45, ["vl24", "vl25"]), (0.8, ["vl33", "vl34"])]),
    (42, "닫힌 하이햇", "hh", "hh_closed", 0.30, {"oh": 0.8, "room": 0.3},
     [(0.0, ["vl2_rr1", "vl2_rr2"]), (0.45, ["vl3_rr1", "vl3_rr2"]), (0.8, ["vl4_rr1", "vl4_rr2"])]),
    (45, "낮은 탐", "ltom", "ltom_center", 0.90, {"mid": 0.6, "oh": 0.5, "room": 0.35},
     [(0.0, ["vl8"]), (0.6, ["vl13"])]),
    (47, "높은 탐", "htom", "htom_center", 0.90, {"mid": 0.6, "oh": 0.5, "room": 0.35},
     [(0.0, ["vl8"]), (0.6, ["vl13"])]),
    (49, "크래시", "crash", "crash_crash", 2.50, {"oh": 0.8, "room": 0.4},
     [(0.0, ["vl2_rr1"]), (0.6, ["vl3_rr1", "vl3_rr2"])]),
]


def raw_url(*parts):
    return f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{BRANCH}/" + "/".join(quote(p, safe="") for p in parts)


def fetch(mic, folder, art, suffix):
    name = f"{mic}_{art}_{suffix}.flac"
    path = os.path.join(CACHE, mic, name)
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = f"{SRC_RAW}/{mic}/{folder}/{name}"
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    return path


def decode_mono(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(OUT_SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def build_one(folder, art, suffix, mics, length):
    parts = [decode_mono(fetch(m, folder, art, suffix)) * g for m, g in mics.items()]
    n = max(len(p) for p in parts)
    y = np.zeros(n)
    for p in parts:
        y[:len(p)] += p
    # 치는 순간: 피크의 5% 를 처음 넘는 곳 − 1ms
    thr = 0.05 * np.max(np.abs(y))
    start = max(0, int(np.argmax(np.abs(y) > thr)) - int(0.001 * OUT_SR))
    y = y[start:start + int(length * OUT_SR)]
    fade = min(len(y), int(0.03 * OUT_SR))
    y[-fade:] *= np.linspace(1, 0, fade)
    y *= PEAK / (np.max(np.abs(y)) + 1e-12)
    return y


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(root, "instruments", KEY)
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".wav"):
            os.remove(os.path.join(out_dir, f))
    samples = []
    for midi, name, folder, art, length, mics, layers in KIT:
        for vel, suffixes in layers:
            for i, suf in enumerate(suffixes):
                y = build_one(folder, art, suf, mics, length)
                fname = f"{KEY}_{midi}_v{int(round(vel * 100)):02d}_{i + 1}.wav"
                path = os.path.join(out_dir, fname)
                wavfile.write(path, OUT_SR, (np.clip(y, -1, 1) * 32767).astype(np.int16))
                data = open(path, "rb").read()
                samples.append({
                    "midi": midi, "name": name, "vel": vel, "fileName": fname,
                    "url": raw_url("instruments", KEY, fname),
                    "sizeBytes": len(data), "sha1": hashlib.sha1(data).hexdigest(),
                    "rootHz": round(440.0 * 2 ** ((midi - 69) / 12.0), 4),
                    "frames": len(y), "source": f"{'+'.join(mics)}/{art}_{suf}",
                })
                print(f"  {name:<6} midi {midi} 세기≥{vel:.2f} {fname} {len(y) / OUT_SR:.2f}초")
    pack = {
        "version": 1, "key": KEY, "name": "드럼", "sustain": False, "sampleRate": OUT_SR, "channels": 1,
        "source": "Virtuosity Drums (Versilian Studios · Karoryfer Samples)",
        "sourceUrl": "https://github.com/sfzinstruments/virtuosity_drums",
        "license": "CC0-1.0",
        "samples": samples,
    }
    with open(os.path.join(out_dir, "pack.json"), "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "CREDITS.txt"), "w", encoding="utf-8") as f:
        f.write("드럼 샘플 원본: Virtuosity Drums (Versilian Studios LLC · Karoryfer Samples)\n"
                "https://github.com/sfzinstruments/virtuosity_drums\n"
                "라이선스: CC0 1.0 Universal (퍼블릭 도메인 헌정). build_drumkit.py 로 마이크를 섞고 잘라 만들었다.\n")
    total = sum(s["sizeBytes"] for s in samples)
    print(f"샘플 {len(samples)}개, {total / 1e6:.2f}MB → {out_dir}")


if __name__ == "__main__":
    main()
