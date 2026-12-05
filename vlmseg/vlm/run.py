"""Run the VLMs on the DAD pages (raw outputs are cached) and parse their answers."""
from __future__ import annotations

import json
import random
from pathlib import Path

from tqdm import tqdm

from ..config import work_dir
from ..labels import label_set
from ..names import resolve_pdf
from ..raster import encode_for_model, fit_size, load_page_image
from ..schema import PAGE_MISSING, Page, read_pages, write_pages
from .ollama_client import OllamaClient, OllamaError
from .parse import parse_output
from .prompts import build_prompt, output_schema


def raw_dir(cfg: dict, system: str, target: str) -> Path:
    return work_dir(cfg, "vlm_raw", system, target)


def coord_mode_of(vcfg: dict, system: str) -> str:
    """Coordinate format of a model: vlm.coord_mode_per_model if it names the model, else vlm.coord_mode."""
    return (vcfg.get("coord_mode_per_model") or {}).get(system, vcfg["coord_mode"])


def select_pages(gt_pages: list[Page], limit: int | None = None, sample_seed: int | None = None,
                 shard: tuple[int, int] | None = None, page_ids: set[str] | None = None,
                 sample_docs: int | None = None) -> list[Page]:
    pages = [p for p in gt_pages if page_ids is None or p.page_id in page_ids]
    if sample_docs:   # random sample of whole articles (the bootstrap resamples articles)
        rng = random.Random(sample_seed or 0)
        docs = sorted({p.doc_id for p in pages})
        chosen = set(rng.sample(docs, min(sample_docs, len(docs))))
        pages = [p for p in pages if p.doc_id in chosen]
    if sample_seed is not None and limit:
        rng = random.Random(sample_seed)
        pages = sorted(rng.sample(pages, min(limit, len(pages))), key=lambda p: p.page_id)
    elif limit:
        pages = pages[:limit]
    if shard:
        i, n = shard
        pages = pages[i::n]
    return pages


def page_seconds(rec: dict) -> float | None:
    """Time of one page: the whole request to Ollama minus the loading of the model. Ollama's own
    total_duration leaves out about 2 s per page (measured on the pilot), so it is used only when the
    request time is missing."""
    wall = rec.get("wall_s")
    if wall:
        return max(wall - (rec.get("load_s") or 0), 0.0) or None
    return ((rec.get("total_s") or 0) - (rec.get("load_s") or 0)) or None


def has_answer(path: Path, coord_mode: str | None = None) -> bool:
    """The raw file of a page holds an answer of the model (not a transport error with Ollama) and, if
    coord_mode is given, an answer obtained with that coordinate format."""
    if not path.exists():
        return False
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return False
    return rec.get("error") is None and (coord_mode is None or rec.get("coord_mode", "pixels") == coord_mode)


def run_model(cfg: dict, labels_cfg: dict, system: str, target: str, gt_path: str | Path,
              limit: int | None = None, sample_seed: int | None = None, shard=None,
              page_ids: set[str] | None = None, overwrite: bool = False, sample_docs: int | None = None) -> dict:
    vcfg = cfg["vlm"]
    model = vcfg["models"][system]
    ls = label_set(labels_cfg, target)
    client = OllamaClient(vcfg["ollama_url"], vcfg["timeout_s"], vcfg["retries"])
    out_dir = raw_dir(cfg, system, target)
    mode = coord_mode_of(vcfg, system)
    think = (vcfg.get("think_per_model") or {}).get(system)
    info_path = out_dir / "_model.json"
    try:
        old = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        old = {}
    try:
        version = client.version()
    except Exception:  # noqa: BLE001
        version = None
    if (not old or old.get("coord_mode") != mode or not old.get("digest")
            or (version and old.get("ollama_version") != version)):
        try:
            info = client.show(model) | {"ollama_version": version, "options": vcfg["options"],
                                         "input_size": vcfg["input_size"], "coord_mode": mode, "think": think,
                                         "image_source": vcfg["image_source"]}
            seen = old.get("ollama_versions") or ([old["ollama_version"]] if old.get("ollama_version") else [])
            info["ollama_versions"] = list(dict.fromkeys(seen + ([version] if version else [])))
            info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        except Exception as e:  # metadata is useful but not essential
            print(f"warning: could not read model metadata: {e}")
    fmt = output_schema(ls) if vcfg.get("structured_output") else None
    pages = select_pages(list(read_pages(gt_path)), limit, sample_seed, shard, page_ids, sample_docs)
    # pages already answered are kept; pages whose request failed (transport errors) are run again
    # (and pages answered with another coordinate format, e.g. in the pilot)
    pending = [p for p in pages if overwrite or not has_answer(out_dir / f"{p.page_id}.json", mode)]
    retry = sum((out_dir / f"{p.page_id}.json").exists() for p in pending) if not overwrite else 0
    print(f"{system}/{target} ({mode}): {len(pages) - len(pending)} of {len(pages)} pages already done, "
          f"{len(pending)} to run" + (f" ({retry} after an error of Ollama or in another coordinate format)" if retry else ""))
    done = errors = 0
    secs = 0.0
    bar = tqdm(pending, desc=f"{system}/{target}", unit=" pages", smoothing=0.05)
    for gt in bar:
        dst = out_dir / f"{gt.page_id}.json"
        img = load_page_image(vcfg["image_source"], dad_root=cfg["paths"]["dad_root"],
                              pdf_path=resolve_pdf(cfg["paths"]["pdf_dir"], cfg["paths"]["pdf_pattern"], gt.doc_id),
                              page_id=gt.meta.get("stem", gt.page_id), doc_id=gt.doc_id, page=gt.page,
                              dpi=vcfg["render_dpi"])
        size = fit_size(img.width, img.height, *vcfg["input_size"])
        png, sent = encode_for_model(img, size)
        prompt = build_prompt(ls, sent[0], sent[1], mode)
        rec = {"page_id": gt.page_id, "model": model, "label_set": target, "sent_size": list(sent),
               "source_size": [img.width, img.height], "coord_mode": mode, "ollama_version": version}
        try:
            rec.update(client.chat_image(model, prompt, png, vcfg["options"], fmt, think))
            rec["error"] = None
        except OllamaError as e:
            rec.update({"text": None, "error": str(e)})
            errors += 1
        dst.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        done += 1
        secs += rec.get("wall_s") or 0.0
        bar.set_postfix_str(f"{secs / done:.1f} s/page, {errors} errors")
    return {"system": system, "label_set": target, "processed": done, "transport_errors": errors,
            "selected": len(pages)}


def build_predictions(cfg: dict, labels_cfg: dict, system: str, target: str, gt_path: str | Path,
                      out_path: str | Path | None = None) -> dict:
    """Parse the cached raw outputs into the common format (pages without output are 'missing')."""
    pcfg = cfg["parse"]
    ls = label_set(labels_cfg, target)
    src = raw_dir(cfg, system, target)
    out_path = out_path or work_dir(cfg, "pred") / f"{system}__{target}.jsonl"
    if not src.is_dir() or not any(f.name != "_model.json" for f in src.glob("*.json")):
        return {"system": system, "label_set": target, "skipped": "no answers of the model yet"}
    pages, n_raw = [], 0
    for gt in read_pages(gt_path):
        f = src / f"{gt.page_id}.json"
        page = Page(page_id=gt.page_id, doc_id=gt.doc_id, page=gt.page, width=gt.width, height=gt.height)
        if not f.exists():
            continue  # not run (e.g., pilot subset): absent from the predictions file
        n_raw += 1
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("text") is None:
            page.status = PAGE_MISSING
            page.meta = {"error": rec.get("error")}
        else:
            # the page image before resizing is in the ground-truth frame (DAD image, or PDF at 200 dpi)
            frame = tuple(rec.get("source_size") or (gt.width, gt.height))
            res = parse_output(rec["text"], ls, tuple(rec["sent_size"]), frame,
                               rec.get("coord_mode", "pixels"), pcfg["mode"], pcfg["element_policy"],
                               pcfg["boundary_tolerance_px"])
            res.diag["truncated"] = rec.get("done_reason") == "length"
            page.status, page.regions = res.status, res.regions
            page.time_s = page_seconds(rec)
            page.meta = {"parse": res.diag, "output_tokens": rec.get("output_tokens"),
                         "prompt_tokens": rec.get("prompt_tokens")}
        pages.append(page)
    write_pages(out_path, pages)
    return {"system": system, "label_set": target, "pages": len(pages), "raw": n_raw, "path": str(out_path)}


def estimate(cfg: dict, gt_path: str | Path, systems: list[str], targets: list[str],
             sample_docs: int | None = None, sample_seed: int | None = None) -> list[dict]:
    """Remaining time of the VLM runs, from the time per page measured on the pages already run."""
    pages = select_pages(list(read_pages(gt_path)), sample_docs=sample_docs, sample_seed=sample_seed)
    rows = []
    for system in systems:
        for target in targets:
            src = raw_dir(cfg, system, target)
            times = []
            done = 0
            for p in pages:
                f = src / f"{p.page_id}.json"
                if has_answer(f, coord_mode_of(cfg["vlm"], system)):
                    done += 1
                    rec = json.loads(f.read_text(encoding="utf-8"))
                    t = page_seconds(rec)
                    if t:
                        times.append(t)
            mean = sum(times) / len(times) if times else None
            todo = len(pages) - done
            rows.append({"system": system, "label_set": target, "pages": len(pages), "done": done,
                         "todo": todo, "s_per_page": mean, "proxy": False})
    # a label set not measured yet takes the time of the same model on the other label set
    for r in rows:
        if r["s_per_page"] is None:
            other = [o["s_per_page"] for o in rows if o["system"] == r["system"] and o["s_per_page"]]
            if other:
                r["s_per_page"], r["proxy"] = other[0], True
        r["eta_h"] = r["todo"] * r["s_per_page"] / 3600 if r["s_per_page"] else None
    return rows
