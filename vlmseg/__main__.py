"""Command-line interface: python -m vlmseg <command> [options]

Typical order:
  build-gt        ground truth (CSV export or DAD annotations) -> work/gt/dad.jsonl (+ statistics)
  check-alignment DAD page images vs the 450 PDFs
  inspect-tool    structure of one native output file (to adapt a converter)
  convert-tools   native tool outputs -> work/pred/<tool>__harmonized.jsonl
  run-vlm         query a VLM through Ollama (raw answers cached in work/vlm_raw)
  estimate        remaining time of the VLM runs, from the pages already run
  build-vlm       parse the cached answers -> work/pred/<model>__<label_set>.jsonl
  evaluate        per-page statistics of every available prediction file
  report          tables (LaTeX), figures (PDF), macros, bootstrap
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .config import load_config, load_labels, work_dir


def _gt_path(cfg) -> Path:
    return work_dir(cfg, "gt") / "dad.jsonl"


def cmd_build_gt(cfg, labels, args):
    from .dad import build_ground_truth, class_position_profile, stats
    from .labels import map_gt_page
    from .schema import read_pages, write_pages

    if cfg["dataset"]["source"] == "csv":
        from .csv_sources import load_gt_csv
        pages, rep = load_gt_csv(cfg["dataset"]["gt_csv"], labels, cfg["dataset"]["gt_dpi"],
                                 cfg["paths"]["pdf_dir"], cfg["paths"]["pdf_pattern"],
                                 exclude=cfg["dataset"].get("exclude_articles"),
                                 keep_rows=cfg["dataset"].get("keep_rows"))
        if cfg["dataset"].get("subheadings", "restore") == "restore":
            from .csv_sources import restore_subheadings
            sub = restore_subheadings(pages, cfg["paths"]["dad_root"])
            rep["subheadings"] = {k: v for k, v in sub.items() if k != "csv_to_dad"}
            (work_dir(cfg, "gt") / "csv_to_dad.json").write_text(json.dumps(sub["csv_to_dad"], indent=1),
                                                                 encoding="utf-8")
            print(f"subheadings: {sub['articles_matched']}/{sub['articles']} articles matched to DAD, "
                  f"{sub['subheadings']} of {sub['section_titles']} section titles are subheadings, "
                  f"{sub['unresolved']} unresolved")
        write_pages(_gt_path(cfg), pages)
        st = stats(pages) | {"csv": rep}
        if rep["page_size_source"].get("estimated"):
            print(f"warning: {rep['page_size_source']['estimated']} pages without PDF (check paths.pdf_dir): "
                  "their size is estimated from the boxes")
    else:
        st = build_ground_truth(cfg["paths"]["dad_root"], _gt_path(cfg))
    pages = list(read_pages(_gt_path(cfg)))
    harm = Counter()
    unknown = Counter()
    for p in pages:
        for r in p.regions:
            if r.label not in labels["dad_to_harmonized"] and r.label not in (labels.get("dad_label_merge") or {}):
                unknown[r.label] += 1
        try:
            mp, _ = map_gt_page(p, labels, "harmonized")
            harm.update(r.label for r in mp.regions)
        except KeyError:
            pass
    st["harmonized_regions_per_class"] = dict(harm)
    st["unmapped_dad_labels"] = dict(unknown)
    st["position_profiles"] = {c: class_position_profile(pages, c) for c in ("journal", "note", "core_text", "publisher")}
    out = work_dir(cfg, "gt") / "dad_stats.json"
    out.write_text(json.dumps(st, indent=1), encoding="utf-8")
    print(json.dumps({k: st[k] for k in ("articles", "pages", "regions", "classes", "degenerate_boxes",
                                         "empty_pages", "unmapped_dad_labels", "harmonized_regions_per_class")
                      if k in st} | ({"csv": st["csv"]} if "csv" in st else {}), indent=1))
    print(f"statistics written to {out}")


def cmd_check_alignment(cfg, labels, args):
    from .dad import check_alignment
    from .schema import read_pages

    rep = check_alignment(list(read_pages(_gt_path(cfg))), cfg["paths"]["pdf_dir"], cfg["paths"]["pdf_pattern"])
    out = work_dir(cfg, "gt") / "alignment.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()}, indent=1))
    print(f"details in {out}")


def cmd_inspect_tool(cfg, labels, args):
    from .tools.converters import inspect_file
    print(inspect_file(args.file))


def cmd_convert_tools(cfg, labels, args):
    from .schema import read_pages, write_pages
    from .tools.converters import convert_tool

    gt = list(read_pages(_gt_path(cfg)))
    native = cfg.get("tool_native") or {}
    for tool in args.tools:
        if native.get(tool):   # native outputs instead of the CSV export (e.g. Textract JSON files)
            pages, rep = convert_tool(tool, native[tool], gt, labels, cfg["paths"]["pdf_dir"], cfg["paths"]["pdf_pattern"])
            print(f"{tool}: native files from {native[tool]} ({rep['files_indexed']} files matched to articles)")
        elif cfg["dataset"]["source"] == "csv":
            from .csv_sources import load_tool_csv
            pages, rep = load_tool_csv(tool, cfg["tool_csv"][tool], gt, labels, cfg["dataset"]["gt_dpi"])
            rep.setdefault("errors", {})
        else:
            root = cfg["paths"]["tool_outputs"][tool]
            pages, rep = convert_tool(tool, root, gt, labels, cfg["paths"]["pdf_dir"], cfg["paths"]["pdf_pattern"],
                                      input_dpi=cfg.get("tools", {}).get("ppstructure_input_dpi"))
        out = work_dir(cfg, "pred") / f"{tool}__harmonized.jsonl"
        write_pages(out, pages)
        (work_dir(cfg, "pred") / f"{tool}__conversion.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(f"{tool}: {len(pages)} pages, {rep['pages_missing']} without output, "
              f"{len(rep['errors'])} articles with errors -> {out}")


def _shard(s):
    if not s:
        return None
    i, n = s.split("/")
    return int(i), int(n)


def cmd_run_vlm(cfg, labels, args):
    from .vlm.run import run_model

    for system in args.systems:
        for target in args.label_sets:
            print(run_model(cfg, labels, system, target, _gt_path(cfg), args.limit, args.sample_seed,
                            _shard(args.shard), overwrite=args.overwrite, sample_docs=args.sample_docs))


def cmd_estimate(cfg, labels, args):
    from .vlm.run import estimate

    rows = estimate(cfg, _gt_path(cfg), args.systems, args.label_sets, args.sample_docs, args.sample_seed)
    total = 0.0
    print(f"{'model/label set':28s} {'done':>7s} {'to do':>7s} {'s/page':>7s} {'remaining':>10s}")
    for r in rows:
        eta = r["eta_h"]
        total += eta or 0
        sp = (f"~{r['s_per_page']:.1f}" if r["proxy"] else f"{r['s_per_page']:.1f}") if r["s_per_page"] else "?"
        et = f"{eta:.1f} h" if eta is not None else "run a pilot"
        print(f"{r['system'] + '/' + r['label_set']:28s} {r['done']:7d} {r['todo']:7d} {sp:>7s} {et:>10s}")
    print(f"total remaining: {total:.1f} h = {total / 24:.1f} days (~ = time measured on the other label set; "
          f"? = model not measured yet: run a pilot)")


def cmd_build_vlm(cfg, labels, args):
    from .vlm.run import build_predictions

    for system in args.systems:
        for target in args.label_sets:
            print(build_predictions(cfg, labels, system, target, _gt_path(cfg)))


def cmd_evaluate(cfg, labels, args):
    from .eval.run import evaluate_system

    from .schema import read_pages
    pred_dir = work_dir(cfg, "pred")
    subset = None
    if args.subset:   # evaluate every system on the pages run by one system (e.g. a VLM sample)
        subset = {p.page_id for p in read_pages(pred_dir / f"{args.subset}.jsonl")}
        print(f"evaluating on the {len(subset)} pages of {args.subset}")
    if args.common_articles:   # only articles for which every tool produced an output
        docs = None
        for tool in labels["tools"]:
            f = pred_dir / f"{tool}__harmonized.jsonl"
            if f.exists():
                ok = {p.doc_id for p in read_pages(f) if p.status != "missing"}
                docs = ok if docs is None else docs & ok
        common = {p.page_id for p in read_pages(_gt_path(cfg)) if docs is None or p.doc_id in docs}
        subset = common if subset is None else subset & common
        print(f"evaluating on the {len(docs or [])} articles processed by every tool ({len(subset)} pages)")
    known = set(labels["tools"]) | set(cfg["vlm"]["models"])   # files of systems no longer in the configuration are left out
    for f in sorted(pred_dir.glob("*__*.jsonl")):
        system, target = f.stem.split("__")
        if system not in known or (args.systems and system not in args.systems):
            continue
        if target not in args.label_sets:
            continue
        st = evaluate_system(cfg, labels, system, target, _gt_path(cfg), f, restrict_to_pred_pages=args.pilot,
                             page_ids=subset)
        print(f"{system}/{target}: {st.n_pages} pages evaluated")


def cmd_report(cfg, labels, args):
    from .eval.collect import SystemStats
    from .eval.run import full_report, run_bootstrap, save_json, stats_path
    from .report import figures, tables

    out = work_dir(cfg, "report")
    order = cfg["report"]["systems_order"]
    loaded = {}
    for target in ("harmonized", "dad"):
        loaded[target] = {}
        for s in order:
            p = stats_path(cfg, s, target)
            if p.with_suffix(".npz").exists():
                loaded[target][s] = SystemStats.load(p)
    rep_h = full_report(cfg, loaded["harmonized"]) if loaded["harmonized"] else {}
    rep_d = full_report(cfg, loaded["dad"]) if loaded["dad"] else {}
    boot = None
    if rep_h and not args.no_bootstrap and len(loaded["harmonized"]) > 1:
        boot = run_bootstrap(cfg, loaded["harmonized"])
        save_json(boot, out / "bootstrap.json")
    save_json({"harmonized": rep_h, "dad": rep_d}, out / "results.json")
    tex = []
    qpage = None
    if rep_h:
        tex += ["% Table tab:main", tables.table_main(cfg, rep_h), "",
                "% Table tab:main with 95% CIs", tables.table_main(cfg, rep_h, boot, with_ci=True), "",
                "% Table tab:perclass", tables.table_perclass(cfg, rep_h), "",
                "% Table tab:recloc", tables.table_recloc(cfg, rep_h), "",
                "% Table tab:errors", tables.table_errors(cfg, rep_h), ""]
        figures.f1_vs_iou(cfg, rep_h, out / "fig_f1_iou.pdf")
        figures.iou_histograms(cfg, loaded["harmonized"], out / "fig_iou_hist.pdf", cfg["eval"]["detect_iou"])
        figures.recognition_localization(cfg, rep_h, out / "fig_recloc.pdf")
        figures.error_bars(cfg, rep_h, out / "fig_errors.pdf")
        figures.perclass_heatmap(cfg, rep_h, out / "fig_perclass.pdf", tables.HARMONIZED_SHORT)
        from .report.qualitative import make_qualitative
        qpage = make_qualitative(cfg, labels, rep_h, out / "fig_qualitative.pdf")
        if qpage:
            print(f"qualitative figure on page {qpage}")
    if rep_d:
        tex += ["% Table tab:dad43", tables.table_dad(cfg, rep_d), ""]
    save_json({"harmonized": rep_h, "dad": rep_d, "qualitative_page": qpage}, out / "results.json")
    (out / "tables.tex").write_text("\n".join(tex), encoding="utf-8")
    (out / "macros.tex").write_text(tables.macros(rep_h, boot), encoding="utf-8")
    print(f"report written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vlmseg", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file overriding configs/default.yaml")
    ap.add_argument("--labels", help="YAML file replacing configs/labels.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-gt")
    sub.add_parser("check-alignment")
    p = sub.add_parser("inspect-tool"); p.add_argument("file")
    p = sub.add_parser("convert-tools"); p.add_argument("--tools", nargs="+", default=["mineru", "ppstructure", "textract", "grobid"])
    for name in ("run-vlm", "build-vlm", "estimate"):
        p = sub.add_parser(name)
        p.add_argument("--systems", nargs="+", help="default: all the models of the configuration")
        p.add_argument("--label-sets", nargs="+", default=["harmonized", "dad"])
        if name in ("run-vlm", "estimate"):
            p.add_argument("--sample-docs", type=int, help="random sample of this many articles")
            p.add_argument("--sample-seed", type=int, help="seed of the random sample (pages or articles)")
        if name == "run-vlm":
            p.add_argument("--limit", type=int, help="number of pages (pilot runs)")
            p.add_argument("--shard", help="i/n: process one shard out of n (several GPUs or machines)")
            p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("evaluate")
    p.add_argument("--systems", nargs="*")
    p.add_argument("--label-sets", nargs="+", default=["harmonized", "dad"])
    p.add_argument("--pilot", action="store_true", help="evaluate only the pages present in the predictions")
    p.add_argument("--subset", help="evaluate all systems on the pages of one prediction file, e.g. gemma4__dad")
    p.add_argument("--common-articles", action="store_true",
                   help="evaluate all systems only on the articles processed by every tool")
    p = sub.add_parser("report"); p.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd in ("run-vlm", "build-vlm", "estimate") and not args.systems:
        args.systems = list(cfg["vlm"]["models"])
    labels = load_labels(args.labels)
    if cfg["dataset"].get("source") == "csv":   # the CSV exports use their own native labels
        labels["tools"] = labels["tools_csv"]
    if cfg["dataset"].get("subheadings") == "merge":   # full taxonomy of 41 classes
        labels["dad_label_merge"] = {"subheading": "section_heading"}
        labels["dad"].pop("subheading", None)
        labels["dad"]["section_heading"] = "the heading of a section or subsection"
    {"build-gt": cmd_build_gt, "check-alignment": cmd_check_alignment, "inspect-tool": cmd_inspect_tool,
     "convert-tools": cmd_convert_tools, "run-vlm": cmd_run_vlm, "build-vlm": cmd_build_vlm,
     "evaluate": cmd_evaluate, "report": cmd_report, "estimate": cmd_estimate}[args.cmd](cfg, labels, args)


if __name__ == "__main__":
    sys.exit(main())
