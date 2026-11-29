import argparse
import json
import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from .core import VidSearch


def main(argv=None):
    p = argparse.ArgumentParser(prog="vidsearch", description="Search inside videos with natural language.")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index", help="Index a video file or folder")
    i.add_argument("path")
    i.add_argument("-o", "--out", default=".vidsearch")
    i.add_argument("--encoder", default="siglip")
    i.add_argument("--index", default="numpy", help="numpy | faiss")
    i.add_argument("--model", help="open_clip model name, e.g. ViT-SO400M-14-SigLIP-384 (more accurate, bigger)")
    i.add_argument("--pretrained", help="open_clip pretrained tag, e.g. webli")
    i.add_argument("--fps", type=float, default=1.0)

    s = sub.add_parser("search", help="Search an existing index")
    s.add_argument("query", nargs="?")
    s.add_argument("--db", default=".vidsearch")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--json", action="store_true")

    a = p.parse_args(argv)
    if a.cmd == "index":
        kw = {k: v for k, v in {"model": a.model, "pretrained": a.pretrained}.items() if v}
        vs = VidSearch(encoder=a.encoder, index=a.index, fps=a.fps, encoder_kw=kw)
        vs.add_path(a.path)
        vs.save(a.out)
        print(f"saved index to {a.out}")
    else:
        vs = VidSearch.load(a.db)
        queries = [a.query] if a.query else iter(lambda: input("query> ").strip(), "")
        for q in queries:
            res = vs.search(q, a.k)
            if a.json:
                print(json.dumps(res, indent=2))
            else:
                top = res[0]["score"] if res else 1
                for r in res:
                    bar = "█" * max(1, round(10 * r["score"] / top)) if top > 0 else ""
                    print(f"{r['time']:>8}  {bar:<10}  {os.path.basename(r['video'])}")


if __name__ == "__main__":
    main()
