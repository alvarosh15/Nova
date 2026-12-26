#!/usr/bin/env python3
"""Local PDF Arena benchmark runner & live 41-rival leaderboard simulator for NovaPDF.

Usage:
  python3 scripts/bench.py build
  python3 scripts/bench.py gen [--seed 424242] [--monstruos]
  python3 scripts/bench.py run [conforme|corrientes|hostil|interactividad|monstruos|reales|fast|all]
  python3 scripts/bench.py rank
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARENA_DIR = os.environ.get("PDF_ARENA_DIR", "")
ARENA_PY = os.path.join(ARENA_DIR, ".venv", "bin", "python") if ARENA_DIR else ""
NOVAPDF_BIN = os.path.join(REPO_ROOT, "target", "release", "novapdf")
ARENA_BIN = os.path.join(ARENA_DIR, "lectores", "bin", "novapdf") if ARENA_DIR else ""


def ensure_arena():
    if not ARENA_DIR or not os.path.isdir(os.path.join(ARENA_DIR, "medir")) or not os.path.exists(ARENA_PY):
        raise SystemExit(
            "Local pdf-arena bench not found. Set PDF_ARENA_DIR to a local clone of "
            "devruso-php-caca/pdf-arena with numpy+pillow installed in .venv."
        )


def run_cmd(cmd, cwd=None):
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def cmd_build(_args=None):
    ensure_arena()
    run_cmd(["cargo", "build", "--release", "--locked"], cwd=REPO_ROOT)
    os.makedirs(os.path.dirname(ARENA_BIN), exist_ok=True)
    shutil.copy2(NOVAPDF_BIN, ARENA_BIN)
    print(f"Installed {ARENA_BIN}")


def cmd_gen(args):
    ensure_arena()
    seed = str(args.seed)
    run_cmd([ARENA_PY, "conforme.py", "todos", "--semilla", seed], cwd=ARENA_DIR)
    run_cmd([ARENA_PY, "hostil.py", "todos", "--semilla", seed], cwd=ARENA_DIR)
    run_cmd([ARENA_PY, "corrientes.py", "--semilla", seed], cwd=ARENA_DIR)
    if args.monstruos:
        run_cmd([ARENA_PY, "generar.py", "todos", "--semilla", seed], cwd=ARENA_DIR)
        run_cmd([ARENA_PY, "medir/referencia.py"], cwd=ARENA_DIR)


def load_js(name):
    txt = open(os.path.join(ARENA_DIR, "docs", name), encoding="utf-8").read()
    m = re.search(r"=\s*(\{.*\});?\s*$", txt, re.S)
    return json.loads(m.group(1))


def load_jsonl_latest(rel_path, key_fn):
    path = os.path.join(ARENA_DIR, rel_path)
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[key_fn(r)] = r
    return out


def compute_novapdf_scores(A, I, C, E, P, V):
    """Read local novapdf measurements from medir/*.jsonl and score them identically to docs/visor.js."""
    sys.path.insert(0, os.path.join(ARENA_DIR, "medir"))
    import arena as arena_mod  # noqa: E402
    import interactividad as inter_mod  # noqa: E402

    # 1. Conformidad (98)
    conf_data = load_jsonl_latest("medir/conformidad.jsonl", lambda r: (r["lector"], r["prueba"]))
    conf_entries = {p["id"]: conf_data.get(("novapdf", p["id"])) for p in C["pruebas"]}
    conf_measured = any(v is not None for v in conf_entries.values())
    conf_ok = sum(1 for v in conf_entries.values() if v and v.get("clase") == "bien")
    conf = (conf_ok / len(C["pruebas"])) if conf_measured else None

    # 2. Estabilidad (120)
    est_data = load_jsonl_latest("medir/estabilidad.jsonl", lambda r: (r["lector"], r["caso"], r.get("asan", False)))
    est_entries = {c["id"]: est_data.get(("novapdf", c["id"], False)) for c in E["casos"]}
    est_measured = any(v is not None for v in est_entries.values())
    est_ok = sum(1 for v in est_entries.values() if v and v.get("estado") == "aguanta")
    est = (est_ok / len(E["casos"])) if est_measured else None

    # 3. Páginas corrientes (320)
    corr_data = load_jsonl_latest("medir/paginas_corrientes.jsonl", lambda r: r["lector"])
    corr_reg = corr_data.get("novapdf")
    corr = (corr_reg["cuenta"].get("bien", 0) / P["paginas"]) if corr_reg else None

    # 4. PDFs reales (pdf.js + internet)
    import internet as internet_mod  # noqa: E402

    real_data = load_jsonl_latest("medir/reales.jsonl", lambda r: r["lector"])
    real_reg = real_data.get("novapdf")
    net_reg = internet_mod.ultimos().get("novapdf")
    if real_reg and real_reg.get("juzgadas") and net_reg and net_reg.get("juzgadas"):
        real = (
            real_reg["cuenta"].get("bien", 0) + net_reg["cuenta"].get("bien", 0)
        ) / (real_reg["juzgadas"] + net_reg["juzgadas"])
    elif real_reg and real_reg.get("juzgadas"):
        real = real_reg["cuenta"].get("bien", 0) / real_reg["juzgadas"]
    else:
        real = None

    # 5. Interactividad (25% pergamino/abismo + 75% internet PDFs)
    inter_data = load_jsonl_latest("medir/interactividad.jsonl", lambda r: r["lector"])
    inter_reg = inter_data.get("novapdf")
    if inter_reg and net_reg:
        net_corpus = internet_mod.corpus()
        de_net = internet_mod.puntuar(net_reg, net_corpus)
        inter = inter_mod.puntuar(inter_reg, de_net)[1]
    elif inter_reg:
        med = inter_mod.latencias(inter_reg)
        mal = inter_reg.get("dibujo") or {}
        notas = {
            k: 0.0 if k in mal else inter_mod.nota(med[k], inter_mod.SUBPRUEBAS[k][1], inter_mod.SUBPRUEBAS[k][2])
            for k in inter_mod.SUBPRUEBAS
        }
        inter = sum(notas.values()) / len(notas)
    else:
        inter = None

    # 6 & 7. Rendimiento (16) & Fidelidad (14)
    SESIONES = [(p["id"], s["id"], s["pagina"], bool(s.get("referencia"))) for p in A["pruebas"] for s in p["sesiones"]]
    SES_REF_COUNT = sum(1 for _, _, _, has_ref in SESIONES if has_ref)
    res_all = arena_mod.ultimos()
    veredictos = {}
    nova_ses = {k: v for k, v in res_all.items() if k[0] == "novapdf"}
    monster_details = []
    if nova_ses:
        ok_count = 0
        fid_sum = 0.0
        tot_t = 0.0
        for pdf, ses, pag, has_ref in SESIONES:
            r = nova_ses.get(("novapdf", pdf, ses))
            if not r:
                monster_details.append((f"{pdf}:{ses}", "-", None, None, None))
                continue
            clase, s_val, motivo = arena_mod.valor_paso(r, veredictos, "pagina", pag)
            img = arena_mod.dibujo(r, pag) if clase == "ok" else None
            dif = arena_mod.diferencia(img, pdf, pag, r.get("semilla")) if (img and has_ref) else None
            clase, motivo = arena_mod.con_referencia(clase, motivo, pdf, dif)
            monster_details.append((f"{pdf}:{ses}", clase, s_val, dif, motivo))
            if clase == "ok":
                ok_count += 1
                if s_val is not None:
                    tot_t += s_val
                if has_ref and dif is not None:
                    fid_sum += max(0.0, 1.0 - dif / 16.0)
        rend = ok_count / len(SESIONES)
        fid = fid_sum / SES_REF_COUNT
    else:
        ok_count = 0
        tot_t = 0.0
        rend = None
        fid = None

    return {
        "rend": rend,
        "inter": inter,
        "fid": fid,
        "est": est,
        "conf": conf,
        "corr": corr,
        "real": real,
        "ok": ok_count,
        "tot_t": tot_t,
        "monsters": monster_details,
    }


def cmd_rank(_args=None):
    ensure_arena()
    A = load_js("datos.js")
    I = load_js("interactividad.js")
    C = load_js("conformidad.js")
    E = load_js("estabilidad.js")
    P = load_js("corrientes.js")
    V = load_js("reales.js")

    SESIONES = [{**s, "pdf": p["id"]} for p in A["pruebas"] for s in p["sesiones"]]
    SES_REF = [s for s in SESIONES if s.get("referencia")]
    RTOT, ETOT, CTOT, PTOT = len(SESIONES), len(E["casos"]), len(C["pruebas"]), P["paginas"]

    def est_efectivo(celda):
        if not celda:
            return False
        a = celda.get("asan")
        if a and (a.get("estado") == "cierre" or a.get("sanitizer")):
            return False
        return celda.get("estado") == "aguanta" or (celda.get("estado") is None and a and a.get("estado") == "aguanta")

    rows = []
    for l in A["lectores"]:
        if l.get("emoji"):
            continue
        lid = l["id"]
        rend = sum(1 for s in SESIONES if A["resultados"].get(f"{lid}:{s['pdf']}:{s['id']}", {}).get("clase") == "ok") / RTOT
        buenas = [
            A["resultados"].get(f"{lid}:{s['pdf']}:{s['id']}")
            for s in SES_REF
            if A["resultados"].get(f"{lid}:{s['pdf']}:{s['id']}", {}).get("clase") == "ok"
            and A["resultados"].get(f"{lid}:{s['pdf']}:{s['id']}", {}).get("dif") is not None
        ]
        fid = sum(max(0.0, 1.0 - r["dif"] / 16.0) for r in buenas) / len(SES_REF)
        inter = I["resultados"][lid]["inter"] if lid in I["resultados"] else None
        conf = sum(1 for p in C["pruebas"] if C["resultados"].get(lid, {}).get(p["id"], {}).get("clase") == "bien") / CTOT if lid in C["resultados"] else None
        est = sum(1 for c in E["casos"] if est_efectivo(E["resultados"].get(lid, {}).get(c["id"]))) / ETOT if lid in E["resultados"] else None
        corr = (P["resultados"][lid]["cuenta"].get("bien", 0) / PTOT) if lid in P["resultados"] else None
        rv = V["resultados"].get(lid)
        real = (rv["cuenta"].get("bien", 0) / rv["juzgadas"]) if rv and rv.get("juzgadas") else None

        otros = [x for x in (rend, inter, fid, est, conf) if x is not None]
        basico = [x for x in (corr, real) if x is not None]
        nota = (sum(otros) / len(otros)) * (sum(basico) / len(basico)) if otros and basico else 0.0
        rows.append((nota, lid, l["nombre"], rend, inter, fid, est, conf, corr, real))

    # Add NovaPDF (strict official formula: unmeasured axes count as 0.0 for strict rank)
    ns = compute_novapdf_scores(A, I, C, E, P, V)
    strict_otros = [(ns[k] or 0.0) for k in ("rend", "inter", "fid", "est", "conf")]
    strict_basico = [(ns[k] or 0.0) for k in ("corr", "real")]
    strict_nota = (sum(strict_otros) / 5.0) * (sum(strict_basico) / 2.0)

    measured_otros = [ns[k] for k in ("rend", "inter", "fid", "est", "conf") if ns[k] is not None]
    measured_basico = [ns[k] for k in ("corr", "real") if ns[k] is not None]
    partial_nota = (
        (sum(measured_otros) / len(measured_otros))
        * (sum(measured_basico) / len(measured_basico) if measured_basico else 1.0)
        if measured_otros
        else 0.0
    )

    rows.append((
        strict_nota, "novapdf", ">>> NovaPDF <<<",
        ns["rend"], ns["inter"], ns["fid"], ns["est"], ns["conf"], ns["corr"], ns["real"],
    ))
    rows.sort(key=lambda r: (-r[0], r[2]))

    nova_rank = next(i for i, r in enumerate(rows, 1) if r[1] == "novapdf")
    fmt = lambda v: f"{v*100:5.1f}" if v is not None else "    -"

    print(f"\n=== NovaPDF Live Arena Standing (strict 7-axis rank: #{nova_rank} / {len(rows)}) ===")
    print(f"Strict 7-axis score  : {strict_nota*100:5.1f}%  (unmeasured axes = 0%)")
    if len(measured_otros) < 5 or len(measured_basico) < 2:
        print(f"Measured-axes score  : {partial_nota*100:5.1f}%  ({len(measured_otros)}/5 lucimiento, {len(measured_basico)}/2 básico measured)")
    print(f"\n{'#':>2} {'Lector':<24} {'NOTA':>6} | {'Rend':>5} {'Inter':>5} {'Fid':>5} {'Estab':>5} {'Conf':>5} | {'Corr':>5} {'Real':>5}")
    print("-" * 88)
    show_idx = set(range(1, 11)) | set(range(max(1, nova_rank - 3), min(len(rows), nova_rank + 3) + 1))
    last = 0
    for i, (nota, lid, nom, rend, inter, fid, est, conf, corr, real) in enumerate(rows, 1):
        if i not in show_idx:
            continue
        if last and i > last + 1:
            print("   ...")
        print(
            f"{i:>2} {nom[:24]:<24} {nota*100:5.1f}% | "
            f"{fmt(rend)} {fmt(inter)} {fmt(fid)} {fmt(est)} {fmt(conf)} | {fmt(corr)} {fmt(real)}"
        )
        last = i

    if ns.get("monsters"):
        print(f"\n=== NovaPDF Per-Monster Breakdown ({ns['ok']}/16 OK, sum={ns['tot_t']:.2f}s) ===")
        for label, clase, s_val, dif, motivo in ns["monsters"]:
            ts = f"{s_val:6.2f}s" if s_val is not None else "      -"
            ds = f"dif={dif:5.2f}" if dif is not None else "         "
            ms = f"  [{motivo[:70]}]" if motivo else ""
            print(f"  {label:<22} {str(clase):<7} {ts}  {ds}{ms}")


def cmd_run(args):
    cmd_build()
    targets = args.suites or ["fast"]
    expanded = []
    for t in targets:
        if t == "fast":
            expanded.extend(["conforme", "corrientes", "hostil"])
        elif t == "all":
            expanded.extend(["conforme", "corrientes", "hostil", "monstruos", "internet", "interactividad", "reales"])
        else:
            expanded.append(t)

    for suite in expanded:
        print(f"\n========== Running {suite} ==========", flush=True)
        if suite == "conforme":
            run_cmd([ARENA_PY, "medir/conformidad.py", "medir", "--lectores", "novapdf"], cwd=ARENA_DIR)
        elif suite == "corrientes":
            run_cmd([ARENA_PY, "medir/paginas_corrientes.py", "medir", "--lectores", "novapdf"], cwd=ARENA_DIR)
        elif suite == "hostil":
            run_cmd([ARENA_PY, "medir/estabilidad.py", "medir", "--lectores", "novapdf"], cwd=ARENA_DIR)
        elif suite == "monstruos":
            run_cmd([ARENA_PY, "medir/arena.py", "medir", "--lectores", "novapdf"], cwd=ARENA_DIR)
        elif suite == "internet":
            run_cmd([ARENA_PY, "medir/internet.py", "medir", "--lectores", "novapdf"], cwd=ARENA_DIR)
        elif suite == "interactividad":
            run_cmd([ARENA_PY, "medir/interactividad.py", "medir", "--lectores", "novapdf"], cwd=ARENA_DIR)
        elif suite == "reales":
            run_cmd([ARENA_PY, "medir/reales.py", "medir", "--lectores", "novapdf"], cwd=ARENA_DIR)
        else:
            raise SystemExit(f"Unknown suite: {suite}")

    cmd_rank()


def main():
    if os.path.exists(ARENA_PY) and os.path.realpath(sys.executable) != os.path.realpath(ARENA_PY):
        os.execv(ARENA_PY, [ARENA_PY, *sys.argv])

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)

    g = sub.add_parser("gen")
    g.add_argument("--seed", type=int, default=424242)
    g.add_argument("--monstruos", action="store_true", help="Also generate the 13 monsters (~3 GB) + numpy references")
    g.set_defaults(fn=cmd_gen)

    r = sub.add_parser("run")
    r.add_argument("suites", nargs="*", help="conforme|corrientes|hostil|interactividad|monstruos|reales|fast|all")
    r.set_defaults(fn=cmd_run)

    sub.add_parser("rank").set_defaults(fn=cmd_rank)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
