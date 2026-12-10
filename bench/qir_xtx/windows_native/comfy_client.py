
"""Minimal ComfyUI HTTP client + VRAM sampler for QIR-XTX full-model runs (stdlib only)."""
import json, time, urllib.request, urllib.parse, urllib.error, uuid, hashlib, threading

def http_json(base, path, payload=None, timeout=60):
    url = base.rstrip("/") + path
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def wait_ready(base, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            s = http_json(base, "/system_stats", timeout=5)
            return s
        except Exception:
            time.sleep(2)
    raise RuntimeError("ComfyUI not ready")

def build_workflow(*, unet, clip, vae, prompt, negative, width, height, steps, seed,
                   sampler="euler", scheduler="simple", cfg=1.0, filename_prefix="qir_xtx"):
    nid = lambda p: f"{p}_{uuid.uuid4().hex[:8]}"
    u,c,v,pos,neg,lat,ks,dec,save = [nid(x) for x in ("u","c","v","pos","neg","lat","ks","dec","save")]
    return {
        u: {"class_type":"UNETLoader","inputs":{"unet_name":unet,"weight_dtype":"default"}},
        c: {"class_type":"CLIPLoader","inputs":{"clip_name":clip,"type":"qwen_image"}},
        v: {"class_type":"VAELoader","inputs":{"vae_name":vae}},
        pos: {"class_type":"CLIPTextEncode","inputs":{"text":prompt,"clip":[c,0]}},
        neg: {"class_type":"CLIPTextEncode","inputs":{"text":negative,"clip":[c,0]}},
        lat: {"class_type":"EmptyLatentImage","inputs":{"width":width,"height":height,"batch_size":1}},
        ks: {"class_type":"KSampler","inputs":{"seed":seed,"steps":steps,"cfg":cfg,"sampler_name":sampler,
             "scheduler":scheduler,"denoise":1.0,"model":[u,0],"positive":[pos,0],"negative":[neg,0],
             "latent_image":[lat,0]}},
        dec: {"class_type":"VAEDecode","inputs":{"samples":[ks,0],"vae":[v,0]}},
        save: {"class_type":"SaveImage","inputs":{"filename_prefix":filename_prefix,"images":[dec,0]}},
    }

class VramSampler(threading.Thread):
    def __init__(self, base, interval=0.25):
        super().__init__(daemon=True)
        self.base=base; self.interval=interval; self.samples=[]; self.stop=False
    def run(self):
        while not self.stop:
            try:
                s=http_json(self.base,"/system_stats",timeout=5)
                d=s["devices"][0]
                self.samples.append({"t":time.time(),"vram_free":d.get("vram_free"),"vram_total":d.get("vram_total"),
                                     "torch_alloc":d.get("torch_vram_free")})
            except Exception:
                pass
            time.sleep(self.interval)
    def peak_used(self):
        tot=[x["vram_total"] for x in self.samples if x["vram_total"]]
        if not tot: return None
        total=max(tot)
        worst=min((total-x["vram_free"]) for x in self.samples if x["vram_free"] is not None) if any(x["vram_free"] is not None for x in self.samples) else None
        return {"vram_total_bytes": total, "peak_used_bytes": worst,
                "peak_used_gib": (worst/2**30) if worst else None, "n_samples": len(self.samples)}

def run_once(base, wf, out_path=None, timeout=3600):
    sampler=VramSampler(base); sampler.start()
    t0=time.time()
    pid=http_json(base,"/prompt",{"prompt":wf})["prompt_id"]
    hist=None
    while time.time()-t0 < timeout:
        time.sleep(1.0)
        h=http_json(base,f"/history/{pid}")
        if pid in h and h[pid].get("status",{}).get("completed"):
            hist=h[pid]; break
    sampler.stop=True; time.sleep(0.3)
    wall=time.time()-t0
    rec={"prompt_id":pid,"wall_s":wall,"peak":sampler.peak_used(),"status":(hist or {}).get("status")}
    if hist:
        msgs=hist["status"].get("messages",[])
        ts={m[0]:m[1][0] for m in msgs if isinstance(m,list) and len(m)==2 and isinstance(m[1],list) and m[1]}
        rec["server_times"]=ts
        if "execution_start" in ts and "execution_success" in ts:
            rec["gpu_pipeline_wall_s"]=(ts["execution_success"]-ts["execution_start"])/1000.0
        imgs=[]
        for node in hist.get("outputs",{}).values():
            for im in node.get("images",[]): imgs.append(im)
        rec["images"]=imgs
        if imgs and out_path:
            q=urllib.parse.urlencode({"filename":imgs[0]["filename"],"subfolder":imgs[0].get("subfolder",""),"type":imgs[0].get("type","output")})
            with urllib.request.urlopen(base+"/view?"+q, timeout=60) as r: b=r.read()
            open(out_path,"wb").write(b)
            rec["image_sha256"]=hashlib.sha256(b).hexdigest(); rec["image_bytes"]=len(b); rec["image_path"]=out_path
    return rec
