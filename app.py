import json, math, os, platform, queue, re, shutil, sqlite3, subprocess, threading, time, uuid, wave
from pathlib import Path
import psutil, requests
from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).parent
DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
COMFY = os.getenv("COMFY_URL", "http://127.0.0.1:8188")
IMG_MODEL = os.getenv("IMAGE_MODEL", "sd_xl_base_1.0.safetensors")
VID_MODEL = os.getenv("VIDEO_MODEL", "svd_xt.safetensors")
app = FastAPI(); LOCK = threading.RLock(); JOBS = queue.Queue(); STATUS = {}

def db(sql, args=()):
    with LOCK:
        c = sqlite3.connect(DATA / "projects.db")
        try:
            with c:
                c.execute("create table if not exists p(id text primary key, j text)")
                return c.execute(sql, args).fetchall()
        finally: c.close()
def load(pid):
    r = db("select j from p where id=?", (pid,))
    if not r: raise HTTPException(404, "Project not found")
    return json.loads(r[0][0])
def save(p): db("insert or replace into p values(?,?)", (p["id"], json.dumps(p)))

def hardware():
    gpu, vram = None, 0
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True, timeout=10)
        gpu, mem = o.splitlines()[0].rsplit(",", 1); vram = round(int(mem) / 1024, 1)
    except Exception: pass
    mode = "performance" if vram >= 15 else "balanced" if vram >= 9 else "low"
    return dict(os=platform.platform(), cpu=platform.processor(), ram_gb=round(psutil.virtual_memory().total / 2**30, 1),
                gpu=gpu or "No NVIDIA GPU detected", vram_gb=vram, cuda=bool(gpu),
                disk_free_gb=round(shutil.disk_usage(DATA).free / 2**30, 1), mode=mode, ffmpeg=bool(shutil.which("ffmpeg")))

def models():
    out = {"comfyui": False, IMG_MODEL: False, VID_MODEL: False}
    try:
        for node, m in (("CheckpointLoaderSimple", IMG_MODEL), ("ImageOnlyCheckpointLoader", VID_MODEL)):
            info = requests.get(f"{COMFY}/object_info/{node}", timeout=5).json()
            out[m] = m in info[node]["input"]["required"]["ckpt_name"][0]
        out["comfyui"] = True
    except Exception: pass
    return out

def split_story(text, seconds):
    sents = [s for s in re.split(r"(?<=[.!?۔؟])\s+|\n+", text.strip()) if s.strip()]
    words = len(text.split()); want = max(1, math.ceil(seconds / 8))
    size = max(8, min(30, words / want))
    scenes, cur = [], []
    for s in sents:
        cur.append(s)
        if len(" ".join(cur).split()) >= size: scenes.append(" ".join(cur)); cur = []
    if cur: scenes.append(" ".join(cur))
    return scenes

def scene(text, dur): return dict(id=uuid.uuid4().hex[:10], narration=text, prompt=text, duration=dur, error="")

def comfy(graph):
    r = requests.post(f"{COMFY}/prompt", json={"prompt": graph}, timeout=60)
    if not r.ok: raise RuntimeError("ComfyUI rejected the workflow: " + r.text[:400])
    pid = r.json()["prompt_id"]; end = time.time() + 3600
    while time.time() < end:
        h = requests.get(f"{COMFY}/history/{pid}", timeout=30).json().get(pid)
        if h:
            if h.get("status", {}).get("status_str") == "error": raise RuntimeError(json.dumps(h["status"]["messages"][-1])[:600])
            return [requests.get(f"{COMFY}/view", params=i, timeout=120).content for o in h["outputs"].values() for i in o.get("images", [])]
        time.sleep(2)
    raise RuntimeError("ComfyUI timed out after 1 hour")

def node(t, **i): return {"class_type": t, "inputs": i}
def sampler(model, pos, neg, lat, seed, steps, cfg, name, sch):
    return node("KSampler", model=model, positive=pos, negative=neg, latent_image=lat, seed=seed, steps=steps, cfg=cfg, sampler_name=name, scheduler=sch, denoise=1)
def image_graph(prompt, w, h, seed, steps):
    return {"1": node("CheckpointLoaderSimple", ckpt_name=IMG_MODEL), "2": node("CLIPTextEncode", clip=["1", 1], text=prompt),
            "3": node("CLIPTextEncode", clip=["1", 1], text="text, watermark, deformed face, extra fingers, blurry"),
            "4": node("EmptyLatentImage", width=w, height=h, batch_size=1), "5": sampler(["1", 0], ["2", 0], ["3", 0], ["4", 0], seed, steps, 6.5, "dpmpp_2m", "karras"),
            "6": node("VAEDecode", samples=["5", 0], vae=["1", 2]), "7": node("SaveImage", images=["6", 0], filename_prefix="storyreel")}
def video_graph(image, w, h, seed, frames):
    return {"1": node("ImageOnlyCheckpointLoader", ckpt_name=VID_MODEL), "2": node("LoadImage", image=image),
            "3": node("SVD_img2vid_Conditioning", clip_vision=["1", 1], init_image=["2", 0], vae=["1", 2], width=w, height=h, video_frames=frames, motion_bucket_id=90, fps=6, augmentation_level=0.02),
            "4": node("VideoLinearCFGGuidance", model=["1", 0], min_cfg=1.0), "5": sampler(["4", 0], ["3", 0], ["3", 1], ["3", 2], seed, 20, 2.5, "euler", "karras"),
            "6": node("VAEDecode", samples=["5", 0], vae=["1", 2]), "7": node("SaveImage", images=["6", 0], filename_prefix="storyreel_v")}

def size(aspect, area):
    a, b = map(float, aspect.split(":")); w = math.sqrt(area * a / b)
    return int(round(w / 64) * 64), int(round(area / w / 64) * 64)
def even(n): return int(n) // 2 * 2
def out_size(p):
    a, b = map(float, p["aspect"].split(":")); s = int(p["resolution"])
    return (even(s * a / b), s) if a >= b else (s, even(s * b / a))

def ff(*a):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, a)], capture_output=True, text=True)
    if r.returncode: raise RuntimeError("FFmpeg: " + r.stderr[-500:])

def narrate(text, path):
    """Offline Windows voice. Text is passed through a file, never the command line."""
    txt = path.with_suffix(".txt"); txt.write_text(text, encoding="utf-8")
    cmd = ("Add-Type -AssemblyName System.Speech;$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
           "$s.SetOutputToWaveFile($env:OUT);$s.Speak((Get-Content -Raw -Encoding UTF8 $env:IN));$s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd], env={**os.environ, "IN": str(txt), "OUT": str(path)}, check=True)

def make_image(p, s, d, i):
    low = hardware()["mode"] == "low"
    w, h = size(p["aspect"], 768 * 768 if low else 1024 * 1024)
    chars = [l for l in p["characters"].splitlines() if ":" in l and l.split(":")[0].strip().lower() in (s["prompt"] + s["narration"]).lower()]
    prompt = ", ".join([p["style"], s["prompt"], *chars])
    (d / f'{s["id"]}.png').write_bytes(comfy(image_graph(prompt, w, h, p["seed"] + i, 25))[0])

def make_clip(p, s, d, i, shrink=1.0):
    mode = hardware()["mode"]
    area, n = {"performance": (1024 * 576, 25), "balanced": (768 * 448, 25), "low": (576 * 320, 14)}[mode]
    w, h = size(p["aspect"], area * shrink)
    with open(d / f'{s["id"]}.png', "rb") as f:
        up = requests.post(f"{COMFY}/upload/image", files={"image": (f'{s["id"]}.png', f)}, data={"overwrite": "true"}, timeout=60).json()
    fd = d / f'{s["id"]}_frames'; shutil.rmtree(fd, ignore_errors=True); fd.mkdir()
    for k, b in enumerate(comfy(video_graph(up["name"], w, h, p["seed"] + i, n))): (fd / f"{k:03}.png").write_bytes(b)
    assemble_clip(p, s, d, fd)

def assemble_clip(p, s, d, fd):
    base, wav, out = fd / "base.mp4", d / f'{s["id"]}.wav', d / f'{s["id"]}.mp4'
    ff("-framerate", 7, "-i", fd / "%03d.png", "-filter_complex", "split[a][b];[b]reverse[r];[a][r]concat,format=yuv420p", "-c:v", "libx264", "-crf", 12, base)
    dur = float(s["duration"])
    if p["narration"] and os.name == "nt":
        narrate(s["narration"], wav)
        with wave.open(str(wav)) as w: dur = max(dur, w.getnframes() / w.getframerate() + 0.6)
    audio = ["-i", wav] if wav.exists() and p["narration"] else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    W, H = out_size(p); fps = int(p["fps"]); N = int(dur * fps)
    vf = (f"minterpolate=fps={fps}:mi_mode=blend,scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
          f"zoompan=z='1+0.08*on/{N}':d=1:x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':s={W}x{H}:fps={fps},"
          f"fade=in:d=0.4,fade=out:st={max(0, dur - 0.4):.2f}:d=0.4,format=yuv420p")
    tmp = out.with_suffix(".part.mp4")
    ff("-stream_loop", -1, "-i", base, *audio, "-map", "0:v", "-map", "1:a", "-vf", vf, "-af", "apad", "-t", f"{dur:.2f}",
       "-c:v", "libx264", "-crf", p["crf"], "-c:a", "aac", "-ar", 48000, "-ac", 2, tmp)
    os.replace(tmp, out)

def export(p, d):
    lst = d / "list.txt"; lst.write_text("".join(f"file '{s['id']}.mp4'\n" for s in p["scenes"]))
    codec = ["-c", "copy"] if p["codec"] == "h264" else ["-c:v", "libx265", "-crf", p["crf"], "-tag:v", "hvc1", "-c:a", "copy"]
    ff("-f", "concat", "-safe", 0, "-i", lst, *codec, d / "final.mp4")

def run(pid):
    p = load(pid); d = DATA / pid; total = len(p["scenes"])
    missing = [k for k, v in models().items() if not v] + ([] if shutil.which("ffmpeg") else ["ffmpeg"])
    if missing: raise RuntimeError("Missing: " + ", ".join(missing) + ". See README.")
    if shutil.disk_usage(d).free < 3 * 2**30: raise RuntimeError("Less than 3 GB free disk space")
    failed = 0
    # All images first, then all clips, so ComfyUI swaps models only once
    for kind, ext, fn in (("image", "png", make_image), ("clip", "mp4", make_clip)):
        for i, s in enumerate(p["scenes"]):
            if (d / f'{s["id"]}.{ext}').exists() or (kind == "clip" and not (d / f'{s["id"]}.png').exists()): continue
            STATUS[pid] = f"Generating {kind}, scene {i+1} of {total}"
            for attempt in (1, 2):
                try:
                    fn(p, s, d, i, 0.6) if kind == "clip" and attempt == 2 else fn(p, s, d, i); s["error"] = ""; break
                except Exception as e:
                    s["error"] = str(e)[:600]
                    try: requests.post(f"{COMFY}/free", json={"unload_models": True, "free_memory": True}, timeout=30)
                    except Exception: pass
            failed += bool(s["error"]); save(p)
    if failed: raise RuntimeError(f"{failed} step(s) failed. Finished scenes are kept. Press Generate to resume.")
    STATUS[pid] = "Assembling final video"; export(p, d); STATUS[pid] = "Done"

def worker():
    while True:
        pid = JOBS.get()
        try: run(pid)
        except Exception as e: STATUS[pid] = "Error: " + str(e)
threading.Thread(target=worker, daemon=True).start()

def busy(pid):
    if STATUS.get(pid, "").startswith(("Queued", "Generating", "Assembling")): raise HTTPException(409, "Wait for generation to finish before editing")
def clean(b):
    try:
        out_size(b); assert b["resolution"] in (480, 720, 1080) and b["fps"] in (24, 30, 60) and b["codec"] in ("h264", "h265") and 14 <= b["crf"] <= 30
    except Exception: raise HTTPException(400, "Invalid video settings")

@app.get("/api/system")
def system(): return {"hardware": hardware(), "models": models()}
@app.get("/api/projects")
def projects():
    return [dict(id=p["id"], title=p["title"], status=STATUS.get(p["id"], "Saved")) for p in (json.loads(r[0]) for r in db("select j from p order by rowid desc"))]
@app.post("/api/projects")
def create(b: dict = Body(...)):
    clean(b); story = b["story"].strip()
    if not story: raise HTTPException(400, "Paste a story first")
    parts = split_story(story, b["seconds"]); each = round(min(60, max(3, b["seconds"] / len(parts))), 1)
    p = {**b, "id": uuid.uuid4().hex[:12], "title": story[:60], "seed": int(time.time()), "scenes": [scene(t, each) for t in parts]}
    (DATA / p["id"]).mkdir(); save(p); return p
@app.get("/api/projects/{pid}")
def get(pid: str):
    p = load(pid); d = DATA / pid
    for s in p["scenes"]: s["has_image"] = (d / f'{s["id"]}.png').exists(); s["has_clip"] = (d / f'{s["id"]}.mp4').exists()
    return {**p, "status": STATUS.get(pid, "Saved"), "has_final": (d / "final.mp4").exists()}
@app.put("/api/projects/{pid}/scenes")
def edit(pid: str, scenes: list = Body(...)):
    busy(pid); p = load(pid); d = DATA / pid; old = {s["id"]: s for s in p["scenes"]}; new = []
    for s in scenes:
        o = old.get(s.get("id")); n = {**(o or scene("", 6)), **{k: s[k] for k in ("narration", "prompt", "duration")}}
        n["duration"] = min(60, max(2, float(n["duration"])))
        if o:
            if o["prompt"] != n["prompt"]: (d / f'{o["id"]}.png').unlink(missing_ok=True)
            if any(o[k] != n[k] for k in ("prompt", "narration", "duration")): (d / f'{o["id"]}.mp4').unlink(missing_ok=True)
        new.append(n)
    p["scenes"] = new; (d / "final.mp4").unlink(missing_ok=True); save(p); return get(pid)
@app.delete("/api/projects/{pid}/{sid}/{ext}")
def redo(pid: str, sid: str, ext: str):
    busy(pid); p = load(pid)
    if sid not in [s["id"] for s in p["scenes"]] or ext not in ("png", "mp4"): raise HTTPException(404)
    for e in {ext, "mp4"}: (DATA / pid / f"{sid}.{e}").unlink(missing_ok=True)
    (DATA / pid / "final.mp4").unlink(missing_ok=True); return get(pid)
@app.post("/api/projects/{pid}/generate")
def generate(pid: str):
    load(pid); busy(pid); STATUS[pid] = "Queued"; JOBS.put(pid); return {"ok": True}

app.mount("/files", StaticFiles(directory=DATA), name="files")
@app.get("/")
def index(): return FileResponse(ROOT / "index.html")
