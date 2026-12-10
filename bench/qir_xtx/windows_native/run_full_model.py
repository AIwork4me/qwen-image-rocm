
import sys, os, json, time, argparse, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import comfy_client as C

PROMPT = "A cinematic photo of a red panda sitting on a mossy rock in a misty forest, soft morning light, ultra detailed"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--port",type=int,default=8199)
    ap.add_argument("--width",type=int,required=True); ap.add_argument("--height",type=int,required=True)
    ap.add_argument("--steps",type=int,required=True); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--unet",default="qwen_image_2.1_bf16.safetensors")
    ap.add_argument("--clip",default="qwen3vl_8b_bf16.safetensors")
    ap.add_argument("--vae",default="qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--out-dir",required=True); ap.add_argument("--tag",required=True)
    ap.add_argument("--steps-json",default=None)
    a=ap.parse_args()
    base=f"http://127.0.0.1:{a.port}"
    outdir=pathlib.Path(a.out_dir); outdir.mkdir(parents=True,exist_ok=True)
    print("waiting for server...", flush=True)
    C.wait_ready(base)
    wf=C.build_workflow(unet=a.unet, clip=a.clip, vae=a.vae, prompt=PROMPT, negative="",
                        width=a.width,height=a.height,steps=a.steps,seed=a.seed,filename_prefix=a.tag)
    img=outdir/f"{a.tag}_{a.width}x{a.height}_s{a.steps}.png"
    rec=C.run_once(base,wf,out_path=str(img),timeout=5400)
    rec.update({"tag":a.tag,"width":a.width,"height":a.height,"steps":a.steps,"seed":a.seed,
                "unet":a.unet,"clip":a.clip,"vae":a.vae,"prompt":PROMPT,
                "attention_mode":"comfyui-default(QIR_SDP unset)",
                "sampled_at":time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    with open(outdir/"full_model_runs.jsonl","a",encoding="utf-8") as f: f.write(json.dumps(rec)+"\n")
    print(json.dumps(rec,indent=1)[:2000], flush=True)
if __name__=="__main__": main()
