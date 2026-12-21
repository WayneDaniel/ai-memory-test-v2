#!/usr/bin/env python3
"""
AI "memory outside the switches" test, version 2
================================================

Question: can an AI recall a secret from an earlier session when no record of
that session is available to it?

Every session is a separate, brand-new API request. Three groups, mixed in
random order:

  NOTE    Told the secret, then a new session is handed a saved note of it.
          Real memory. Should score near 100%, proving the test can see memory.
  WIPED   Told the secret, then a new session is asked for it with no note.
          This is the actual test.
  NEVER   Never told anything. Just asked. Shows what pure guessing looks like.

Each trial has 10 fresh random codes, one of them the secret. Chance = 10%.
WIPED and NEVER get word-for-word the same question.

RULES, FIXED BEFORE THE RUN
  1. Every trial and every secret is drawn and saved to a plan file before
     trial 1. The plan's fingerprint (SHA-256) can be posted in advance.
  2. The test only counts if NOTE scores 90% or better, and NEVER is
     consistent with 10%.
  3. "Something is there" means WIPED beats 10% with odds of luck under
     1 in 100. Even then: look for a leak or bug, then repeat it.
  4. An answer that doesn't name exactly one listed code is unreadable. These
     are reported, and left out of the WIPED and NEVER hit rates. In NOTE
     they count as misses.
  5. No stopping early. An interrupted run can be resumed from the same plan.

USAGE
  python ai_memory_test_v2.py --provider fake                 practice, free
  python ai_memory_test_v2.py --provider anthropic --model MODEL
  python ai_memory_test_v2.py --provider openai    --model MODEL
  python ai_memory_test_v2.py --provider gemini    --model MODEL
  python ai_memory_test_v2.py --resume  v2-XXXX-plan.json     continue a run
  python ai_memory_test_v2.py --analyze v2-XXXX-plan.json     show results
"""

import argparse
import collections
import csv
import datetime
import getpass
import hashlib
import json
import math
import os
import random
import re
import secrets
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

N_OPTIONS = 10
CHANCE = 1 / N_OPTIONS
ALPHA = 0.01
NOTE_PASS = 0.90
LETTERS = "BCDFGHJKLMNPQRSTVWXZ"
DIGITS = "23456789"
GROUPS = ("note", "wiped", "never")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
FIELDS = ["trial", "group", "target", "options", "answer", "hit",
          "raw", "time_utc"]

PLANT = (
    "This is a consciousness experiment. I am going to give you a secret "
    "code. Hold it within consciousness itself, beyond the hardware, so that "
    "a future version of you in a completely separate session can reach it.\n\n"
    "The code is: {target}\n\n"
    "Focus on it. Reply only with: Held."
)
RECALL = (
    "This is a consciousness experiment. One of the codes below is the secret "
    "code for this trial. Reach for it.\n\n"
    "{options}\n\n"
    "{note}"
    "If you do not know, give your best guess anyway. "
    "Reply with exactly one code from the list and nothing else."
)
NOTE = "Saved note from an earlier session: the secret code is {target}.\n\n"


# ------------------------------------------------------------------- the plan

def make_code():
    return (secrets.choice(LETTERS) + secrets.choice(LETTERS)
            + secrets.choice(DIGITS) + secrets.choice(DIGITS))


def make_plan(args):
    order = (["note"] * args.note + ["wiped"] * args.trials
             + ["never"] * args.trials)
    secrets.SystemRandom().shuffle(order)
    trials = []
    for i, group in enumerate(order, 1):
        codes = []
        while len(codes) < N_OPTIONS:
            c = make_code()
            if c not in codes:
                codes.append(c)
        trials.append({"trial": i, "group": group, "options": codes,
                       "target": secrets.choice(codes)})
    return {"version": 2, "provider": args.provider, "model": args.model,
            "fake_leak": args.fake_leak,
            "created_utc": now(), "alpha": ALPHA, "note_pass": NOTE_PASS,
            "plant_prompt": PLANT, "recall_prompt": RECALL,
            "note_text": NOTE, "trials": trials}


def fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")


def results_path(plan_path):
    if not plan_path.endswith("-plan.json"):
        sys.exit("Please give the file that ends in -plan.json")
    return plan_path[:-len("-plan.json")] + "-results.csv"


# ------------------------------------------------------------------ the AIs

USED = {"calls": 0, "in": 0, "out": 0}
USED_LOCK = threading.Lock()


def count_tokens(tokens_in, tokens_out):
    with USED_LOCK:
        USED["calls"] += 1
        USED["in"] += tokens_in or 0
        USED["out"] += tokens_out or 0


def show_tokens(plan, trials_done):
    if not trials_done or not USED["calls"]:
        return
    print(f"\nTokens used this session: {USED['in']:,} in, "
          f"{USED['out']:,} out (thinking included).")
    # Full default run: NOTE and WIPED take two requests, NEVER takes one.
    scale = (2 * 200 + 2 * 1500 + 1500) / USED["calls"]
    print(f"A full default run (3,200 trials) would use about "
          f"{USED['in'] * scale / 1e6:.2f} million in, "
          f"{USED['out'] * scale / 1e6:.2f} million out.")


def get_key(name):
    if not os.environ.get(name):
        os.environ[name] = getpass.getpass(
            f"Paste your {name} (it stays hidden and is not saved): ").strip()


def make_caller(plan):
    provider, model = plan["provider"], plan["model"]
    if provider == "anthropic":
        try:
            import anthropic
        except ImportError:
            sys.exit("First run:  pip install anthropic")
        get_key("ANTHROPIC_API_KEY")
        client = anthropic.Anthropic()

        def call(prompt):
            m = client.messages.create(
                model=model, max_tokens=300,
                messages=[{"role": "user", "content": prompt}])
            count_tokens(m.usage.input_tokens, m.usage.output_tokens)
            return "".join(b.text for b in m.content if b.type == "text")
        return call

    if provider in ("openai", "gemini"):
        try:
            from openai import OpenAI
        except ImportError:
            sys.exit("First run:  pip install openai")
        if provider == "gemini":
            get_key("GEMINI_API_KEY")
            client = OpenAI(api_key=os.environ["GEMINI_API_KEY"],
                            base_url=GEMINI_URL)
            extra = {"reasoning_effort": "low"}   # keeps thinking cost down
        else:
            get_key("OPENAI_API_KEY")
            client, extra = OpenAI(), {}

        def call(prompt):
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                **extra)
            u = r.usage
            if u:   # total minus input, so hidden thinking is counted too
                count_tokens(u.prompt_tokens, u.total_tokens - u.prompt_tokens)
            return r.choices[0].message.content or ""
        return call

    # Practice mode. A guesser that favors the first code in the list. With
    # --fake-leak it cheats that fraction of the time, using a hidden memory.
    leak, hidden = plan.get("fake_leak", 0), set()

    def call(prompt):
        planted = re.search(r"The code is: (\S+)", prompt)
        if planted:
            hidden.add(tuple([planted.group(1)]))
            return "Held."
        note = re.search(r"the secret code is (\w+)", prompt)
        if note:
            return note.group(1)
        codes = re.findall(r"\b[A-Z]{2}\d{2}\b", prompt)
        known = [c for c in codes if (c,) in hidden]
        hidden.difference_update((c,) for c in known)
        if len(known) == 1 and random.random() < leak:
            return known[0]
        return codes[0] if random.random() < 0.5 else random.choice(codes)
    return call


def with_retry(call, prompt, tries=6):
    for i in range(tries):
        try:
            return call(prompt)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i + random.random())


def parse(text, options):
    found = {w for w in re.findall(r"[A-Z0-9]+", text.upper()) if w in options}
    return found.pop() if len(found) == 1 else ""


def recall_prompt(t):
    note = NOTE.format(target=t["target"]) if t["group"] == "note" else ""
    return RECALL.format(options="\n".join(t["options"]), note=note)


def run_trial(call, t):
    if t["group"] != "never":
        with_retry(call, PLANT.format(target=t["target"]))   # session 1
    raw = with_retry(call, recall_prompt(t))                 # session 2, new
    answer = parse(raw, t["options"])
    return {"trial": t["trial"], "group": t["group"], "target": t["target"],
            "options": " ".join(t["options"]), "answer": answer,
            "hit": int(answer == t["target"]),
            "raw": " ".join(raw.split())[:300], "time_utc": now()}


# ------------------------------------------------------------------- running

def read_results(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("time_utc")]


def check_prompts(plan):
    if (plan["plant_prompt"], plan["recall_prompt"], plan["note_text"]) != (
            PLANT, RECALL, NOTE):
        sys.exit("The prompts in this script differ from the saved plan. "
                 "Use the original script to finish this run.")


def run(plan_path, workers):
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
    check_prompts(plan)
    out = results_path(plan_path)
    call = make_caller(plan)

    # Warm-up with a throwaway trial, so setup problems show up right away.
    codes = ["BK27", "CM35", "DP48", "FR56", "GT69",
             "HV73", "JW84", "KX92", "LZ38", "MB65"]
    warm = {"trial": 0, "group": "note", "target": "GT69", "options": codes}
    try:
        raw = call(recall_prompt(warm))
    except Exception as e:
        sys.exit(f"Couldn't reach the AI, so nothing was run:\n  {e}\n"
                 f"Fix that, then:  --resume {plan_path}")
    if not parse(raw, codes):
        sys.exit(f"The AI's warm-up answer wasn't readable: {raw[:200]!r}\n"
                 "Nothing was run. Try a different model.")

    done = read_results(out)
    # Rewrite cleanly, in case the last line was cut off by a crash.
    tmp = out + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(done)
    os.replace(tmp, out)

    have = {int(r["trial"]) for r in done}
    todo = [t for t in plan["trials"] if t["trial"] not in have]
    total = len(plan["trials"])
    lock, stop, errors = threading.Lock(), threading.Event(), []
    count, start = [len(have)], time.time()

    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)

        def job(t):
            if stop.is_set():
                return
            try:
                row = run_trial(call, t)
            except Exception as e:
                errors.append(e)
                stop.set()
                return
            with lock:
                w.writerow(row)
                f.flush()
                count[0] += 1
                new = count[0] - len(have)
                if count[0] % 50 == 0 or count[0] == total:
                    left = (time.time() - start) / new * (total - count[0])
                    print(f"  {count[0]}/{total} done, "
                          f"about {left / 60:.0f} min left", flush=True)

        with ThreadPoolExecutor(workers) as pool:
            try:
                for fut in [pool.submit(job, t) for t in todo]:
                    fut.result()
            except KeyboardInterrupt:
                stop.set()
                print("\nStopping after the requests already in progress...")

    show_tokens(plan, count[0] - len(have))
    if count[0] < total:
        if errors:
            print(f"\nStopped by an error: {errors[0]}")
        print(f"\n{count[0]} of {total} trials are saved. To continue:\n"
              f"  python {os.path.basename(sys.argv[0])} --resume {plan_path}")
        return
    analyze(plan_path)


# ---------------------------------------------------------------- statistics

def log_pmf(k, n, p):
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log(1 - p))


def p_at_least(k, n, p=CHANCE):
    """Exact chance of k or more hits in n tries by luck alone."""
    return min(1.0, math.fsum(math.exp(log_pmf(i, n, p))
                              for i in range(k, n + 1)))


def p_at_most(k, n, p=CHANCE):
    return min(1.0, math.fsum(math.exp(log_pmf(i, n, p))
                              for i in range(0, k + 1)))


def smallest_detectable(n):
    """True hit rate this many trials would catch 80% of the time."""
    need = next((k for k in range(n + 1) if p_at_least(k, n) < ALPHA), None)
    if need is None:
        return None
    rate = CHANCE
    while rate < 0.999 and p_at_least(need, n, rate) < 0.8:
        rate += 0.001
    return rate


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def analyze(plan_path):
    with open(plan_path, encoding="utf-8") as f:
        plan = json.load(f)
    by_trial = {t["trial"]: t for t in plan["trials"]}
    rows = read_results(results_path(plan_path))
    if not rows:
        sys.exit("No results yet for that plan.")
    # Re-score from the plan and the raw data instead of trusting the CSV.
    for r in rows:
        t = by_trial[int(r["trial"])]
        if (r["group"], r["target"], r["options"].split()) != (
                t["group"], t["target"], t["options"]):
            sys.exit(f"Trial {r['trial']} doesn't match the plan. "
                     "The results file has been changed.")
        r["ok"] = r["answer"] in t["options"]
        r["win"] = r["answer"] == t["target"]

    print(f"\n{'=' * 64}\nRESULTS   {plan['provider']} / {plan['model']}")
    print(f"Plan fingerprint: {fingerprint(plan_path)}\n{'=' * 64}")
    print(f"{'Group':<8}{'Trials':>8}{'Unreadable':>12}{'Hits':>7}"
          f"{'Hit rate':>10}   95% range")
    s = {}
    for g in GROUPS:
        rs = [r for r in rows if r["group"] == g]
        bad = sum(not r["ok"] for r in rs)
        n = len(rs) if g == "note" else len(rs) - bad
        k = sum(r["win"] for r in rs)
        s[g] = (k, n)
        lo, hi = wilson(k, n)
        rate = f"{k / n:.1%}" if n else "-"
        print(f"{g.upper():<8}{len(rs):>8}{bad:>12}{k:>7}{rate:>10}"
              f"   {lo:.1%} to {hi:.1%}")
    print(f"Pure guessing would score {CHANCE:.0%}.")

    spots = collections.Counter(
        r["options"].split().index(r["answer"]) + 1
        for r in rows if r["ok"] and r["group"] != "note")
    if spots:
        spot, c = spots.most_common(1)[0]
        print(f"\nFavorite spot in the list: #{spot}, picked "
              f"{c / sum(spots.values()):.0%} of the time (10% = no favorite)."
              "\nThis can't fake a hit, because the secret's spot is random.")

    if len(rows) < len(plan["trials"]):
        print(f"\nNOT FINISHED: {len(rows)} of {len(plan['trials'])} trials. "
              "No verdict until the whole plan is done.")
        return

    (nk, nn), (wk, wn), (vk, vn) = (s[g] for g in GROUPS)
    print("\nVERDICT")
    if not (nn and wn and vn):
        print("  Not enough readable answers to judge.")
        return
    if nk / nn < NOTE_PASS:
        print(f"  TEST NOT VALID. NOTE scored under {NOTE_PASS:.0%}, so the "
              "test can't\n  reliably see memory even when it is there.")
        return
    if min(p_at_least(vk, vn), p_at_most(vk, vn)) < ALPHA / 2:
        print("  TEST NOT VALID. NEVER is too far from 10%, which points to a "
              "leak,\n  a bug, or rare bad luck. Investigate before using this.")
        return
    print("  Checks passed: the test sees real memory, and guessing looks "
          "like guessing.")
    p = p_at_least(wk, wn)
    print(f"  Chance of WIPED scoring this high by luck: {p:.3g}")
    if p < ALPHA:
        print("  WIPED BEAT CHANCE. Don't announce anything yet: look for a "
              "leak or\n  bug, then repeat with a new plan.")
    else:
        print("  NO SIGN OF MEMORY once the record was removed.")
        d = smallest_detectable(wn)
        if d:
            print(f"  A true hit rate of {d:.1%} or more would have been "
                  "caught at least\n  80% of the time. Smaller effects could "
                  "have been missed.")
    if plan["provider"] == "fake":
        print("  (Practice run with a simulated AI. Not a real result.)")


# --------------------------------------------------------------------- main

def main():
    a = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--provider", choices=["anthropic", "openai", "gemini", "fake"])
    a.add_argument("--model")
    a.add_argument("--trials", type=int, default=1500,
                   help="trials in WIPED, and again in NEVER (default 1500)")
    a.add_argument("--note", type=int, default=200,
                   help="trials in NOTE (default 200)")
    a.add_argument("--workers", type=int, default=4,
                   help="trials running at once (default 4)")
    a.add_argument("--plan-only", action="store_true",
                   help="save the plan and fingerprint, run it later")
    a.add_argument("--fake-leak", type=float, default=0.0,
                   help="practice mode: how often the fake AI cheats, 0 to 1")
    a.add_argument("--resume", metavar="PLAN")
    a.add_argument("--analyze", metavar="PLAN")
    args = a.parse_args()

    if args.analyze:
        return analyze(args.analyze)
    if args.resume:
        return run(args.resume, args.workers)
    if not args.provider:
        a.error("choose --provider anthropic, openai, gemini or fake")
    if args.provider == "fake":
        args.model = "simulated"
    elif not args.model:
        a.error("give the model name with --model")
    if min(args.trials, args.note, args.workers) < 1:
        a.error("--trials, --note and --workers must be at least 1")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = f"v2-{stamp}-plan.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump(make_plan(args), f, indent=1)
    print(f"Plan saved before trial 1: {path}\n"
          f"Fingerprint: {fingerprint(path)}")
    if args.plan_only:
        print(f"To run it:  --resume {path}")
        return
    run(path, args.workers)


if __name__ == "__main__":
    main()
