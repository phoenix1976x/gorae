#!/usr/bin/env python3
"""
럭키세븐 777 슬롯 효과음 생성기 (자체 합성 · CC0)
- numpy 로 파형을 직접 합성하고 PyAV(libmp3lame) 로 MP3 로 저장한다.
- 외부 샘플을 쓰지 않으므로 저작권 문제가 없다.
실행: python3 _gen_sfx.py
"""
import numpy as np, av, os

FS = 44100
rng = np.random.default_rng(20261204)

def t_axis(dur):
    return np.arange(int(FS * dur)) / FS

def env_ad(n, attack=0.002, decay=0.2, curve=4.0):
    a = max(1, int(attack * FS))
    e = np.ones(n)
    e[:a] = np.linspace(0, 1, a)
    tail = np.exp(-curve * np.linspace(0, 1, n - a) * (n / FS) / max(decay, 1e-3))
    e[a:] = tail
    return e

def metal(freq, dur, decay=0.12, amp=1.0, partials=(1.0, 2.76, 5.40, 8.93, 13.3), gains=(1, .5, .28, .16, .08)):
    t = t_axis(dur)
    out = np.zeros(len(t))
    for p, g in zip(partials, gains):
        f = freq * p
        if f > FS / 2.2:
            continue
        out += g * np.sin(2 * np.pi * f * t + rng.random() * 6.28) * np.exp(-t / (decay / (1 + p * 0.35)))
    out *= amp
    a = max(1, int(0.001 * FS))
    out[:a] *= np.linspace(0, 1, a)
    return out

def bandnoise(dur, lo, hi, amp=1.0, seed=None):
    n = int(FS * dur)
    r = np.random.default_rng(seed) if seed is not None else rng
    x = r.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / FS)
    mask = np.zeros_like(f)
    band = (f >= lo) & (f <= hi)
    mask[band] = 1.0
    # 부드러운 경사
    lo_fade = (f > lo * 0.7) & (f < lo)
    hi_fade = (f > hi) & (f < hi * 1.4)
    mask[lo_fade] = np.linspace(0, 1, lo_fade.sum())
    mask[hi_fade] = np.linspace(1, 0, hi_fade.sum())
    y = np.fft.irfft(X * mask, n)
    y /= (np.max(np.abs(y)) + 1e-9)
    return y * amp

def lowthud(dur=0.35, f0=95, f1=52, amp=1.0):
    t = t_axis(dur)
    f = np.linspace(f0, f1, len(t))
    ph = 2 * np.pi * np.cumsum(f) / FS
    y = np.sin(ph) * np.exp(-t / 0.075)
    y += 0.4 * np.sin(2 * ph) * np.exp(-t / 0.05)
    a = max(1, int(0.002 * FS))
    y[:a] *= np.linspace(0, 1, a)
    return y * amp

def saw(freq, dur, amp=1.0, detune=0.0, vib=0.0):
    t = t_axis(dur)
    f = freq * (1 + detune)
    if vib:
        f = f * (1 + vib * np.sin(2 * np.pi * 5.2 * t))
    ph = 2 * np.pi * np.cumsum(f) / FS
    y = 2 * ((ph / (2 * np.pi)) % 1.0) - 1.0
    return y * amp

def mix(a, b):
    n = max(len(a), len(b))
    out = np.zeros(n)
    out[:len(a)] += a
    out[:len(b)] += b
    return out

def place(buf, sig, at, gain=1.0, pan=0.0):
    i = int(at * FS)
    n = min(len(sig), len(buf[0]) - i)
    if n <= 0:
        return
    l = np.cos((pan + 1) * np.pi / 4)
    r = np.sin((pan + 1) * np.pi / 4)
    buf[0, i:i + n] += sig[:n] * gain * l
    buf[1, i:i + n] += sig[:n] * gain * r

def reverb(buf, decay=0.32, mix=0.22, seed=7):
    n = int(FS * decay)
    r = np.random.default_rng(seed)
    ir = r.standard_normal(n) * np.exp(-np.linspace(0, 7, n))
    ir[: int(0.004 * FS)] *= np.linspace(0, 1, int(0.004 * FS))
    ir /= np.max(np.abs(ir))
    for ch in range(2):
        wet = np.convolve(buf[ch], ir, mode="full")[: buf.shape[1]]
        buf[ch] = (1 - mix) * buf[ch] + mix * wet
    return buf

def master(buf, peak=0.95, fade_out=0.03):
    n = int(fade_out * FS)
    buf[:, -n:] *= np.linspace(1, 0, n)
    mx = np.max(np.abs(buf))
    if mx > 0:
        buf *= peak / mx
    return np.tanh(buf * 1.05) * 0.92

def newbuf(dur):
    return np.zeros((2, int(FS * dur)))

def save(name, buf):
    arr = buf.astype(np.float32)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    c = av.open(path, "w")
    st = c.add_stream("libmp3lame", rate=FS)
    st.layout = "stereo"
    st.bit_rate = 128000
    frame = av.AudioFrame.from_ndarray(arr, format="fltp", layout="stereo")
    frame.sample_rate = FS
    for p in st.encode(frame):
        c.mux(p)
    for p in st.encode(None):
        c.mux(p)
    c.close()
    print(name, os.path.getsize(path), "bytes", f"{buf.shape[1]/FS:.2f}s")

# ── 1. 레버: 래칫 + 철컥 + 스프링 ─────────────────────────────
def make_lever():
    b = newbuf(1.25)
    # 래칫: 금속 톱니가 걸리는 소리 8번
    for i in range(8):
        at = 0.02 + i * 0.048
        m = metal(1500 + i * 40, 0.09, decay=0.05, amp=0.30)
        place(b, m, at, 0.9, pan=0.25)
        place(b, bandnoise(0.05, 2200, 7000, amp=0.22, seed=100 + i), at, 1.0, pan=0.25)
    # 장력이 올라가는 스프링
    t = t_axis(0.34)
    spr = np.sin(2 * np.pi * np.cumsum(np.linspace(240, 520, len(t))) / FS) * np.exp(-t / 0.34) * 0.09
    place(b, spr, 0.36, 1.0, pan=0.2)
    # 묵직한 해제 클렁
    th = mix(lowthud(0.45, 120, 48, 0.95), metal(220, 0.5, decay=0.16, amp=0.45))
    place(b, th, 0.72, 1.0, 0.0)
    place(b, bandnoise(0.18, 300, 2600, amp=0.5, seed=5) * np.exp(-t_axis(0.18) / 0.05), 0.72, 1.0, 0.0)
    # 릴이 풀리는 금속 마찰
    sc = bandnoise(0.42, 900, 5200, amp=0.16, seed=9) * np.exp(-t_axis(0.42) / 0.28)
    place(b, sc, 0.78, 1.0, -0.1)
    b = reverb(b, 0.34, 0.24)
    return master(b)

# ── 2. 릴 회전(루프용) ────────────────────────────────────────
def make_reel_spin():
    dur = 1.6
    b = newbuf(dur)
    t = t_axis(dur)
    # 모터 웅웅 (58Hz + 배음) + 기계 잡음
    hum = 0.22 * saw(57, dur) + 0.12 * saw(114, dur, detune=0.002) + 0.07 * saw(171, dur)
    hum = np.stack([hum, hum])
    b += hum * np.exp(-t / 6.0) * 0.6
    whirr = bandnoise(dur, 500, 3200, amp=0.20, seed=21)
    am = 0.72 + 0.28 * np.sin(2 * np.pi * 28 * t)[None, :]
    b += np.stack([whirr, whirr]) * am
    # 딸깍 (50개 = 정확히 1.6초에 31.25Hz 주기 → 루프 이음매 일정)
    tick_n = 50
    for i in range(tick_n):
        at = i * (dur / tick_n)
        m = metal(2400, 0.035, decay=0.012, amp=0.16)
        place(b, m, at, 0.9, pan=(-1) ** i * 0.15)
    # 루프 이음매 크로스페이드
    xf = int(0.05 * FS)
    head = b[:, :xf].copy()
    tail = b[:, -xf:].copy()
    ramp = np.linspace(0, 1, xf)
    b[:, :xf] = head * ramp + tail * (1 - ramp)
    b = b[:, :-xf]
    b = reverb(b, 0.15, 0.10)
    mx = np.max(np.abs(b))
    return np.tanh(b / mx * 1.2) * 0.8

# ── 3. 릴 정지 ───────────────────────────────────────────────
def make_reel_stop():
    b = newbuf(0.65)
    th = lowthud(0.4, 130, 55, 0.9)
    th = mix(th[: int(0.4 * FS)], metal(320, 0.4, decay=0.15, amp=0.55))
    place(b, th, 0.0, 1.0, 0.0)
    clack = bandnoise(0.14, 400, 5200, amp=0.6, seed=34) * np.exp(-t_axis(0.14) / 0.03)
    place(b, clack, 0.012, 1.0, 0.05)
    ring = metal(1180, 0.5, decay=0.28, amp=0.18, partials=(1, 2.4, 4.1, 6.7), gains=(1, .5, .3, .15))
    place(b, ring, 0.02, 1.0, -0.15)
    b = reverb(b, 0.28, 0.18)
    return master(b, 0.9)

# ── 4. 당첨: 차임 + 동전 쏟아짐 ───────────────────────────────
def make_win():
    dur = 2.2
    b = newbuf(dur)
    # 밝은 벨 차임 (E5 G5 B5 E6)
    notes = [659.25, 783.99, 987.77, 1318.5, 1567.98]
    for i, f in enumerate(notes):
        bell = metal(f, 0.9, decay=0.5, amp=0.26, partials=(1, 2.0, 3.01, 4.2, 5.4), gains=(1, .45, .3, .18, .1))
        place(b, bell, 0.02 + i * 0.085, 1.0, pan=(-0.4 + i * 0.2))
    # 반짝임
    for i in range(26):
        at = 0.15 + rng.random() * 1.1
        f = 2200 + rng.random() * 4200
        p = metal(f, 0.18, decay=0.05, amp=0.10 + rng.random() * 0.08,
                  partials=(1, 2.7), gains=(1, .4))
        place(b, p, at, 1.0, pan=rng.uniform(-0.8, 0.8))
    # 동전이 트레이에 쏟아지는 소리
    for i in range(46):
        at = 0.28 + rng.random() * 1.3
        f = 2600 + rng.random() * 3600
        d = 0.03 + rng.random() * 0.05
        c = metal(f, d + 0.12, decay=d, amp=0.16 + rng.random() * 0.12,
                  partials=(1, 2.3, 3.7, 5.1), gains=(1, .5, .3, .15))
        place(b, c, at, 1.0, pan=rng.uniform(-0.9, 0.9))
    # 낮은 쿵 (트레이 무게)
    place(b, lowthud(0.3, 110, 60, 0.4), 0.3, 1.0, 0.0)
    b = reverb(b, 0.45, 0.22)
    return master(b, 0.94)

# ── 5. 이벤트: 팡파레 + 종 + 코인 폭포 ────────────────────────
def make_event():
    dur = 4.0
    b = newbuf(dur)
    # 팀파니
    for at, f in [(0.0, 78), (0.0, 117), (0.5, 78), (1.0, 98), (2.0, 78), (2.0, 117)]:
        place(b, lowthud(0.45, f * 1.6, f, 0.55), at, 1.0, 0.0)
    # 브라스 팡파레 (C major)
    chords = [
        (0.0, 0.5, [523.25, 659.25, 783.99]),
        (0.5, 0.5, [587.33, 698.46, 880.0]),
        (1.0, 0.55, [523.25, 659.25, 783.99, 1046.5]),
        (1.6, 0.9, [392.0, 523.25, 659.25, 783.99]),
        (2.5, 1.2, [523.25, 659.25, 783.99, 1046.5]),
    ]
    for at, d, notes in chords:
        for f in notes:
            s = saw(f, d, amp=0.16, detune=0.0015, vib=0.004)
            s += 0.6 * saw(f * 1.003, d, amp=0.1)
            e = np.exp(-t_axis(d) / (d * 0.9))
            e[: int(0.01 * FS)] *= np.linspace(0, 1, int(0.01 * FS))
            place(b, s * e, at, 1.0, rng.uniform(-0.35, 0.35))
    # 심벌
    for at in (0.0, 2.5):
        cym = bandnoise(1.4, 4200, 15000, amp=0.22, seed=int(60 + at * 10)) * np.exp(-t_axis(1.4) / 0.5)
        place(b, cym, at, 1.0, 0.1)
    # 종소리
    for at, f in [(0.0, 1046.5), (1.0, 1318.5), (2.0, 1567.98), (2.5, 2093.0)]:
        place(b, metal(f, 1.6, decay=0.9, amp=0.14, partials=(1, 2.0, 2.98, 4.1, 5.6), gains=(1, .5, .3, .2, .1)), at, 1.0, 0.0)
    # 코인 폭포
    for i in range(90):
        at = 0.9 + rng.random() * 2.6
        f = 2400 + rng.random() * 4200
        d = 0.02 + rng.random() * 0.04
        c = metal(f, d + 0.1, decay=d, amp=0.07 + rng.random() * 0.09,
                  partials=(1, 2.4, 3.9), gains=(1, .5, .25))
        place(b, c, at, 1.0, pan=rng.uniform(-0.95, 0.95))
    b = reverb(b, 0.6, 0.26)
    return master(b, 0.95, 0.12)

if __name__ == "__main__":
    save("lever.mp3", make_lever())
    save("reel_spin.mp3", make_reel_spin())
    save("reel_stop.mp3", make_reel_stop())
    save("win.mp3", make_win())
    save("event.mp3", make_event())
