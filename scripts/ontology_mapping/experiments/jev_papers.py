#!/usr/bin/env python3
"""
Per-study paper summaries for the Jev walk (claude/jev-walk-v2-design.md, sample side): the paper(s) Metalog links to
each study (its `pmid` / `doi` items), fetched once per study and summarised once per study by an LLM, so every sample
of the study can carry the same short summary in its Jev state (jev_walk_v2.py build, --paper).

Steps (both need the network: run them on your Mac):
  fetch      studies of the given pilot files -> their PMIDs / DOIs (Metalog *_all_long_<date>.tsv.gz) -> per paper:
             PMC open-access full text (BioC API: title, abstract, methods, figure / table captions) when there is one,
             else the PubMed abstract. -> one JSONL line per study {study, papers: [{pmid, pmcid, doi, source, text}]}.
             Resumable: studies already in --output are skipped. ~0.4 s between NCBI calls (no API key needed).
  summarize  one chat call per study (--model, default gpt-5.1) with a fixed prompt (PROMPT): where and from what the
             samples were taken, per sample group, and what the sample-name codes mean; no ontology terms, no findings.
             -> one JSONL line per study {study, model, sources, chars_in, summary, usage}. Resumable; --dry_run prints
             the token count and cost.

cd scripts/ontology_mapping; F=~/MicrobeAtlasProject/ontology_mapping/experiments/jev/followups
python3 experiments/jev_papers.py fetch --pilots $F/gated_topdown_open.jsonl $F/random_topdown_open.jsonl --output $F/papers_raw.jsonl
python3 experiments/jev_papers.py summarize --raw $F/papers_raw.jsonl --output $F/paper_summaries.jsonl --dry_run
python3 experiments/jev_papers.py summarize --raw $F/papers_raw.jsonl --output $F/paper_summaries.jsonl
(all commands: experiments/run_jev_followups.sh walk_v2)

Caveat for production: Metalog studies are curated from publications, so 73 % of pilot samples have a linked paper;
MicrobeAtlas samples outside Metalog would need a BioProject -> PubMed link, which many lack.
"""
import argparse
import concurrent.futures as cf
import glob
import gzip
import json
import os
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import path  # noqa: E402

TOOL = "metadata_mining_jev_papers"
MAX_PAPERS = 3            # per study (a few studies list 4-5 companion papers)
MAX_CHARS = 60000         # per study, sent to the summariser (~15k tokens)
SECTION_KEEP = ("TITLE", "ABSTRACT", "METHODS", "FIG", "TABLE")
PRICES = {"gpt-5.1": (1.25, 10.0), "gpt-4.1-mini": (0.4, 1.6), "gpt-5-mini": (0.25, 2.0)}

PROMPT = """You help curators annotate microbiome sequencing samples with environment ontology terms: the broad-scale \
environment (biome), the local environment (environmental feature, or the host body site) and the environmental \
material that was sampled (or the host body product, e.g. feces, mucus).

From the paper text below, write a summary (at most 200 words) of everything that tells where and from what this \
study's samples were taken:
- the environments, habitats, sites and locations sampled; for host-associated samples, the host species and the body \
site or body product;
- the material of each sample type (e.g. bulk soil vs rhizosphere soil, water vs sediment, stool vs biopsy);
- each distinct group of samples and how its samples differ (sites, depths, compartments, treatments, time points), \
so that a reader can tell from one sample's metadata which group it belongs to;
- what the codes or abbreviations used in sample names mean, when the paper explains them.
Do not name ontology terms or IDs, do not guess beyond the text, and leave out results about the microbes. \
Write plain sentences or a short list."""


# ----------------------------------------------------------------------------- Metalog: study -> papers
def study_papers(metalog_dir):
    """{study_code: {"pmid": [..], "doi": [..]}} from the latest Metalog snapshot's *_all_long_<date>.tsv.gz files
    (items study_code / pmid / doi; a value may list several, comma-separated)."""
    files = sorted(glob.glob(os.path.join(path(metalog_dir), "*_all_long_*.tsv.gz")))
    dates = sorted({re.search(r"_all_long_(\d{4}-\d{2}-\d{2})", f)[1] for f in files})
    files = [f for f in files if f.endswith(f"_all_long_{dates[-1]}.tsv.gz")]
    study, items = {}, {}
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as handle:
            next(handle)
            for line in handle:
                a = line.rstrip("\n").split("\t")
                if len(a) < 4:
                    continue
                if a[1] == "study_code":
                    study[a[0]] = a[3]
                elif a[1] in ("pmid", "doi") and a[3].strip():
                    items.setdefault(a[0], {}).setdefault(a[1], a[3])
    out = {}
    for alias, it in items.items():
        st = study.get(alias)
        if not st:
            continue
        d = out.setdefault(st, {"pmid": [], "doi": []})
        for k in ("pmid", "doi"):
            for v in re.split(r"[,;\s]+", it.get(k, "")):
                v = v.strip().rstrip(".")
                if v and v.lower() not in ("na", "none", "nan") and v not in d[k]:
                    d[k].append(v)
    return out


# ----------------------------------------------------------------------------- NCBI
_LAST = [0.0]
_LOCK = threading.Lock()
# Certificates. A network that inspects HTTPS (a university or company proxy, security software) signs with its own
# root, which macOS trusts (curl works) but Python's bundles do not ("self-signed certificate in certificate chain").
# truststore makes Python use the operating system's trust store, for urllib here and for the OpenAI client (httpx)
# in `summarize`; without it, certifi's bundle (enough when only the python.org Python's certificates are missing).
try:
    import truststore
    truststore.inject_into_ssl()
    _SSL = None
except ImportError:
    try:
        import certifi
        _SSL = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        _SSL = None


def get(url, tries=4):
    """GET with ~0.4 s between NCBI calls and retries. -> text, or None for 404 / 400."""
    for i in range(tries):
        with _LOCK:
            wait = 0.4 - (time.time() - _LAST[0])
            if wait > 0:
                time.sleep(wait)
            _LAST[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": TOOL})
            with urllib.request.urlopen(req, timeout=60, context=_SSL) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            last = e
            time.sleep(2 * (i + 1))
        except Exception as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"GET failed {tries}x ({type(last).__name__}: {str(last)[:120]}): {url}")


def idconv(ids):
    """PMIDs / DOIs -> [{pmid, pmcid, doi}] (PMC ID converter; the newer endpoint first)."""
    q = urllib.parse.quote(",".join(ids))
    for url in (f"https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?ids={q}&format=json&tool={TOOL}",
                f"https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/?ids={q}&format=json&tool={TOOL}"):
        try:
            t = get(url)
        except RuntimeError:
            t = None
        if t:
            try:
                # the newer endpoint returns PMIDs as numbers: keep every ID a string (they are joined and compared
                # with Metalog's string PMIDs)
                return [{k: (str(r[k]) if r.get(k) is not None else None) for k in ("pmid", "pmcid", "doi")}
                        for r in json.loads(t).get("records", [])]
            except ValueError:
                pass
    return []


def doi_to_pmid(doi):
    t = get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&term="
            + urllib.parse.quote(f"{doi}[doi]"))
    try:
        ids = json.loads(t)["esearchresult"]["idlist"] if t else []
    except (ValueError, KeyError):
        ids = []
    return ids[0] if len(ids) == 1 else None


def bioc_text(pmcid_or_pmid):
    """PMC open-access full text (BioC JSON), kept sections only, in document order, or None."""
    t = get(f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid_or_pmid}/unicode")
    if not t or not t.lstrip().startswith(("[", "{")):
        return None
    try:
        data = json.loads(t)
    except ValueError:
        return None
    colls = data if isinstance(data, list) else [data]
    parts = {s: [] for s in SECTION_KEEP}
    for c in colls:
        for d in c.get("documents", []):
            for p in d.get("passages", []):
                sec = (p.get("infons") or {}).get("section_type", "")
                txt = (p.get("text") or "").strip()
                if sec in parts and txt:
                    parts[sec].append(txt)
    if not parts["METHODS"] and not parts["ABSTRACT"]:
        return None
    caps = "\n".join(parts["FIG"] + parts["TABLE"])
    out = "\n".join(parts["TITLE"][:1]) + "\n\nABSTRACT\n" + "\n".join(parts["ABSTRACT"]) + \
        "\n\nMETHODS\n" + "\n".join(parts["METHODS"]) + ("\n\nFIGURE AND TABLE CAPTIONS\n" + caps if caps else "")
    return out.strip()


def pubmed_abstract(pmid):
    t = get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={pmid}&rettype=abstract&retmode=text")
    return t.strip() if t and t.strip() else None


def fetch_study(study, refs):
    """-> {study, papers: [{pmid, pmcid, doi, source: fulltext / abstract / none, text}]}."""
    pmids = [str(p) for p in refs["pmid"]]
    for doi in refs["doi"]:
        if len(pmids) >= MAX_PAPERS:
            break
        conv = idconv([doi])
        p = (conv[0].get("pmid") if conv else None) or doi_to_pmid(doi)
        p = str(p) if p else None
        if p and p not in pmids:
            pmids.append(p)
    papers = []
    conv = {r["pmid"]: r for r in idconv(pmids[:MAX_PAPERS]) if r.get("pmid")} if pmids else {}
    for p in pmids[:MAX_PAPERS]:
        c = conv.get(p, {})
        text = bioc_text(c["pmcid"]) if c.get("pmcid") else None
        source = "fulltext" if text else None
        if not text:
            text, source = pubmed_abstract(p), "abstract"
        papers.append({"pmid": p, "pmcid": c.get("pmcid"), "doi": c.get("doi"), "source": source if text else "none",
                       "text": text or ""})
    return {"study": study, "refs": refs, "papers": papers}


def pilot_studies(files):
    out = []
    for f in files:
        with open(path(f)) as handle:
            for line in handle:
                if line.strip():
                    s = json.loads(line)["study"]
                    if s not in out:
                        out.append(s)
    return out


def read_done(p):
    done = {}
    if os.path.exists(path(p)):
        with open(path(p)) as handle:
            for line in handle:
                if line.strip():
                    r = json.loads(line)
                    done[r["study"]] = r
    return done


def fetch(args):
    studies = pilot_studies(args.pilots)
    refs = study_papers(args.metalog_dir)
    todo = [s for s in studies if s in refs and (refs[s]["pmid"] or refs[s]["doi"])]
    done = read_done(args.output)
    todo = [s for s in todo if s not in done]
    print(f"{len(studies)} studies in the pilots, {sum(s in refs and bool(refs[s]['pmid'] or refs[s]['doi']) for s in studies)}"
          f" with a PMID / DOI in Metalog; {len(done)} already fetched, {len(todo)} to fetch")
    if args.limit:
        todo = todo[:args.limit]
    lock, errors, n_done = threading.Lock(), [], [0]
    os.makedirs(os.path.dirname(path(args.output)) or ".", exist_ok=True)
    # one quick call first: a network or certificate problem shows at once instead of after every study has failed
    probe = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi?retmode=json"
    try:
        get(probe, tries=1)
    except RuntimeError as e:
        raise SystemExit(f"NCBI is not reachable from this Python ({e}). For a certificate error: pip install "
                         f"truststore (Python then trusts what the operating system trusts), then rerun.")

    def one(s):
        try:
            r = fetch_study(s, refs[s])
        except Exception as e:
            with lock:
                errors.append(f"{s}: {type(e).__name__}: {str(e)[:200]}")
                if len(errors) == 1:
                    print(f"  first failure: {errors[0]}", flush=True)
            return
        with lock, open(path(args.output), "a") as handle:
            handle.write(json.dumps(r) + "\n")
            n_done[0] += 1
            if n_done[0] % 10 == 0 or n_done[0] == len(todo):
                print(f"  {n_done[0]} / {len(todo)} studies fetched", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    allr = read_done(args.output)
    src = [p["source"] for r in allr.values() for p in r["papers"]]
    print(f"{len(allr)} studies in {args.output}: papers full text {src.count('fulltext')}, abstract only "
          f"{src.count('abstract')}, nothing {src.count('none')}; {sum(not r['papers'] for r in allr.values())} "
          f"studies without a paper")
    # fail (non-zero exit) rather than let the walk run on incomplete papers: run_jev_followups.sh stops on it
    if errors:
        raise SystemExit(f"{len(errors)} studies failed (rerun to retry; fetched studies are kept), e.g. {errors[0]}")
    if len(src) >= 20 and src.count("fulltext") == 0:
        raise SystemExit("no paper came with its PMC full text: the PMC ID lookup is likely failing (check idconv)")
    if len(allr) >= 10 and sum(not r["papers"] for r in allr.values()) > len(allr) / 2:
        raise SystemExit("most studies have no paper: the PMID / DOI lookup is likely failing")


# ----------------------------------------------------------------------------- summarise
def study_input(r):
    """The text sent for one study: its papers, each cut to an equal share of MAX_CHARS."""
    papers = [p for p in r["papers"] if p["text"]]
    if not papers:
        return ""
    share = MAX_CHARS // len(papers)
    return "\n\n=====\n\n".join(p["text"][:share] for p in papers)


def summarize(args):
    from rerank_prompt import count_tokens
    raw = read_done(args.raw)
    done = read_done(args.output)
    todo = [r for s, r in raw.items() if s not in done and study_input(r)]
    if args.limit:
        todo = todo[:args.limit]
    n_in = sum(count_tokens(PROMPT) + count_tokens(study_input(r)) for r in todo)
    pin, pout = PRICES.get(args.model, (0, 0))
    n_out = len(todo) * 1500  # summary + some reasoning
    print(f"{len(raw)} studies fetched, {len(done)} summarised, {len(todo)} to send: ~{n_in:,} input / ~{n_out:,} output "
          f"tokens = ${n_in / 1e6 * pin + n_out / 1e6 * pout:.2f} with {args.model}")
    if args.dry_run or not todo:
        return
    from openai import OpenAI
    client = OpenAI(api_key=open(path(args.api_key_path)).read().strip(), max_retries=8)
    lock, errors = threading.Lock(), []

    def one(r):
        text = study_input(r)
        body = {"model": args.model, "messages": [{"role": "system", "content": PROMPT},
                                                   {"role": "user", "content": text}],
                "max_completion_tokens": 4000}
        if args.model.startswith(("gpt-5", "o")):
            body["reasoning_effort"] = args.reasoning_effort
        else:
            body["temperature"] = 0
        try:
            resp = client.chat.completions.create(**body)
        except Exception as e:
            errors.append(f"{r['study']}: {type(e).__name__}: {str(e)[:150]}")
            return
        summary = (resp.choices[0].message.content or "").strip()
        if not summary:
            errors.append(f"{r['study']}: empty summary")
            return
        rec = {"study": r["study"], "model": resp.model, "sources": [p["source"] for p in r["papers"]],
               "pmids": [p["pmid"] for p in r["papers"]], "chars_in": len(text), "summary": summary,
               "usage": {"in": resp.usage.prompt_tokens, "out": resp.usage.completion_tokens}}
        with lock, open(path(args.output), "a") as handle:
            handle.write(json.dumps(rec) + "\n")
    with cf.ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    allr = read_done(args.output)
    tin = sum(r["usage"]["in"] for r in allr.values())
    tout = sum(r["usage"]["out"] for r in allr.values())
    print(f"{len(allr)} summaries in {args.output} ({tin:,} in / {tout:,} out tokens = "
          f"${tin / 1e6 * pin + tout / 1e6 * pout:.2f} in all)")
    if errors:
        raise SystemExit(f"{len(errors)} studies failed (rerun to retry; finished summaries are kept), e.g. {errors[0]}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--pilots", nargs="+", required=True)
    f.add_argument("--metalog_dir", default="~/MicrobeAtlasProject/metalog")
    f.add_argument("--workers", type=int, default=3)
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--output", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--raw", required=True)
    s.add_argument("--model", default="gpt-5.1")
    s.add_argument("--reasoning_effort", default="low")
    s.add_argument("--api_key_path", default="~/MicrobeAtlasProject/my_api_key")
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--dry_run", action="store_true")
    s.add_argument("--output", required=True)
    args = p.parse_args(argv)
    {"fetch": fetch, "summarize": summarize}[args.step](args)


if __name__ == "__main__":
    main()
