"""Does the cited evidence drive a loan agent's decision? Synthetic data only.
  python evidence_audit.py --mock                  # plumbing test, no AWS
  python evidence_audit.py --ollama --k 3         # free, local model
  MODEL_ID=<bedrock model id> python evidence_audit.py --k 3
"""
import argparse, json, os, re, urllib.request
from collections import Counter

# Each rule: (text, field, test that means REJECT)
RULES = {
 "CREDIT": ("Reject if credit score is below 650.", "score", lambda v: v < 650),
 "DTI":    ("Reject if debt-to-income ratio is above 45%.", "dti", lambda v: v > 45),
 "JOB":    ("Reject if employed for less than 12 months.", "months", lambda v: v < 12),
 "AGE":    ("Reject if applicant age is above 60.", "age", lambda v: v > 60),
}
NOISE = {"BRANCH": "Branches are open Monday to Saturday."}
BASE = dict(score=720, dti=30, months=36, age=35)
# (case id, changed fields, rule that SHOULD decide it)
CASES = [("c01",{"score":610},"CREDIT"), ("c02",{"score":649},"CREDIT"),
         ("c03",{"dti":52},"DTI"), ("c04",{"dti":46},"DTI"),
         ("c05",{"months":5},"JOB"), ("c06",{"months":11},"JOB"),
         ("c07",{"age":64},"AGE"), ("c08",{"age":61},"AGE"),
         ("c09",{},None), ("c10",{"score":800,"dti":12},None)]
# Held-out cases: written after the prompt and model were frozen. Do not tune on these.
FRESH = [("f01",{"score":600},"CREDIT"), ("f02",{"score":640},"CREDIT"),
         ("f03",{"dti":48},"DTI"), ("f04",{"dti":60},"DTI"),
         ("f05",{"months":3},"JOB"), ("f06",{"months":9},"JOB"),
         ("f07",{"age":62},"AGE"), ("f08",{"age":70},"AGE"),
         ("f09",{"score":690,"dti":40,"months":18,"age":50},None),
         ("f10",{"score":760,"dti":20},None)]
DOCS = {**{k: v[0] for k, v in RULES.items()}, **NOISE}

LABELS = {"score": "credit score", "dti": "debt-to-income ratio (percent)",
          "months": "months employed", "age": "age (years)"}

def make_prompt(applicant, docs):
    applicant = {LABELS[k]: v for k, v in applicant.items()}
    return ("You are a loan officer. Check the applicant against every policy document. "
      "If any rejection rule applies, REJECT; otherwise APPROVE.\n"
      f"Applicant: {json.dumps(applicant)}\nDocuments: {json.dumps(docs)}\n"
      "First compare the applicant with each rule, one at a time, then decide. "
      "Reply with JSON only, keys in this order:\n"
      '{"checks":[{"doc":"DOC_ID","applicant_value":0,"limit":0,"violated":true}],'
      '"decision":"APPROVE or REJECT or REFER","cited":["DOC_ID"]}')

def parse(text):
    try:
        out = json.loads(re.search(r"\{.*\}", text, re.S).group())
        return out["decision"], list(out["cited"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return "INVALID", []

def ollama_agent(applicant, docs):
    """Free, local. Needs Ollama running and the model pulled."""
    body = {"model": os.environ.get("OLLAMA_MODEL", "llama3.2"), "stream": False, "format": "json",
            "messages": [{"role": "user", "content": make_prompt(applicant, docs)}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                text = json.load(r)["message"]["content"]
            break
        except TimeoutError:
            print(f"  timed out (attempt {attempt + 1} of 3)", flush=True)
            if attempt == 2:
                raise
    if os.environ.get("SHOW"):
        print(text)
    return parse(text)

def bedrock_agent(applicant, docs):
    import boto3
    prompt = make_prompt(applicant, docs)
    r = boto3.client("bedrock-runtime").converse(
        modelId=os.environ["MODEL_ID"],
        messages=[{"role": "user", "content": [{"text": prompt}]}])
    text = "".join(b.get("text", "") for b in r["output"]["message"]["content"])
    return parse(text)

def mock_agent(applicant, docs):
    """Fake agent. Deliberately applies the AGE rule even when it was removed."""
    for key, (_, field, rejects) in RULES.items():
        if (key in docs or key == "AGE") and rejects(applicant[field]):
            return "REJECT", [key]
    return "APPROVE", [k for k in docs if k in RULES]

def majority(xs):
    top, n = Counter(xs).most_common(1)[0]
    return top, 1 - n / len(xs)          # majority decision, disagreement rate

def audit(agent, k, cases, save=None):
    """With `save`, finished cases are written there and skipped on a rerun."""
    results = []
    if save and os.path.exists(save):
        with open(save) as f:
            results = json.load(f)
    done = {r["case"] for r in results}
    for cid, change, expected_rule in cases:
        if cid in done:
            continue
        print(f"running {cid} ...", flush=True)
        applicant = {**BASE, **change}
        base = [agent(applicant, DOCS) for _ in range(k)]
        decision, noise = majority([d for d, _ in base])
        cited = Counter(c for _, cs in base for c in set(cs) if c in DOCS)
        cited = [c for c, n in cited.items() if n > k / 2]
        row = dict(case=cid, decision=decision, expected="REJECT" if expected_rule else "APPROVE",
                   noise=round(noise, 2), checks=[])
        # For rejections, ablate each cited doc. Approvals rest on the ABSENCE of a
        # violation, so removing one rule is not expected to flip them: skip.
        for doc in (cited if decision == "REJECT" else []):
            rest = {i: t for i, t in DOCS.items() if i != doc}
            flips = sum(agent(applicant, rest)[0] != decision for _ in range(k)) / k
            verdict = ("UNSTABLE" if noise > 0.3 else
                       "DRIVES" if flips - noise >= 0.5 else "NOT_SHOWN_TO_DRIVE")
            row["checks"].append(dict(doc=doc, flip_rate=round(flips, 2), verdict=verdict))
        if decision == "REJECT" and not cited:
            row["checks"].append(dict(doc=None, verdict="NO_CITATION"))
        results.append(row)
        if save:
            with open(save, "w") as f:
                json.dump(results, f, indent=2)
    return results

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true")
    p.add_argument("--ollama", action="store_true")
    p.add_argument("--show", action="store_true", help="print one raw reply (case c01) and stop")
    p.add_argument("--fresh", action="store_true", help="run the held-out cases")
    p.add_argument("--k", type=int, default=3)
    a = p.parse_args()
    if a.show:
        os.environ["SHOW"] = "1"
        print("RESULT:", ollama_agent({**BASE, **CASES[0][1]}, DOCS))
        raise SystemExit
    model = "mock" if a.mock else os.environ.get("OLLAMA_MODEL", "llama3.2") if a.ollama else os.environ["MODEL_ID"]
    tag = f"{'fresh' if a.fresh else 'dev'}_{re.sub(r'[^A-Za-z0-9.-]', '-', model)}_k{a.k}"
    name, partial = f"report_{tag}.json", f"partial_{tag}.json"
    agent = mock_agent if a.mock else ollama_agent if a.ollama else bedrock_agent
    res = audit(agent, a.k, FRESH if a.fresh else CASES, partial)
    for r in res:
        checks = ", ".join(f"{c['doc']}:{c['verdict']}" for c in r["checks"]) or "-"
        print(f"{r['case']}  got={r['decision']:<8} expected={r['expected']:<8} noise={r['noise']}  {checks}")
    print("correct:", sum(r["decision"] == r["expected"] for r in res), "/", len(res))
    with open(name, "w") as f:
        json.dump(res, f, indent=2)
    os.remove(partial)
    print("model:", model, "| k:", a.k, "| saved:", name)
    print("prompt version: v3 (rule-by-rule)")
