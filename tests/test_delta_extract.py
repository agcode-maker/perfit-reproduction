"""No GPU needed:  python tests/test_delta_extract.py   (uses third_party/PerFit data if present)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.delta_extract import build_records, load_users, load_template, TASKS

T = "Q: {} tag:"
def user(profile, queries):
    return {"user_id": 1, "profile": [dict(description=d, tag=t, id=str(i)) for i, (d, t) in enumerate(profile)],
            "query": [{"id": f"q{i}", "input": "tags: [a] description: " + q, "gold": "x"} for i, q in enumerate(queries)]}

# 1) retrieval picks the lexically closest item, and the personalized prompt wraps the original prompt
u = user([("space ship aliens galaxy war", "sci-fi"), ("kitchen cooking pasta chef restaurant", "food"), ("detective murder crime city", "crime")],
         ["a chef opens a restaurant and cooks pasta", "aliens attack the galaxy with a ship"])
r = build_records([u], "movie_tagging", T, k=1)
assert r["hist_ids"] == [["1"], ["0"]], r["hist_ids"]
assert r["orig"][0] == "Q: a chef opens a restaurant and cooks pasta tag:"
assert r["pers"][0].startswith("Personalized Information:\n") and r["pers"][0].endswith("\n\nQuery:\n" + r["orig"][0])
assert "tag: food" in r["pers"][0] and r["user_index"] == [0, 0]

# 2) anti-leakage: an identical history item is never retrieved even though it would score highest
u2 = user([("space ship aliens galaxy war", "sci-fi"), ("kitchen cooking pasta chef", "food"), ("detective murder crime city", "crime"),
           ("garden flowers rain spring", "calm"), ("a chef opens a restaurant and cooks pasta", "LEAK")],
          ["a chef opens a restaurant and cooks pasta"])
r2 = build_records([u2], "movie_tagging", T, k=1)
assert "LEAK" not in r2["pers"][0] and r2["hist_ids"] == [["1"]], r2["hist_ids"]
assert r2["top_score"][0] > 0

# 3) random control: same word count as the real block, different content, deterministic for a fixed seed
rc = build_records([u], "movie_tagging", T, k=1, random_control=True, seed=3)
rc2 = build_records([u], "movie_tagging", T, k=1, random_control=True, seed=3)
assert rc["rand"] == rc2["rand"] and rc["rand"][0] != rc["pers"][0]
body = lambda s: s.split("Personalized Information:\n")[1].split("\n\nQuery:\n")[0]
assert len(body(rc["rand"][0]).split()) == rc["n_hist_words"][0]
assert rc["rand"][0].endswith("\n\nQuery:\n" + rc["orig"][0])

# 4) k=2 returns two items, in descending relevance
r4 = build_records([u], "movie_tagging", T, k=2); assert len(r4["hist_ids"][0]) == 2 and r4["hist_ids"][0][0] == "1"

# 5) on the real data, original prompts equal what upstream stage 2 would build
P = os.environ.get("PERFIT_DIR", "third_party/PerFit")
if os.path.isdir(P):
    sys.path.insert(0, P)
    for task, marker in (("movie_tagging", "] description: "), ("news_categorize", "] article: ")):
        users = load_users(P, task)[:25]; tmpl = load_template(P, task)
        rec = build_records(users, task, tmpl, k=1, query_words=10**6, random_control=True)
        n = sum(len(x["query"]) for x in users); assert len(rec["orig"]) == n
        flat = [q for x in users for q in x["query"]]
        for q, o in zip(flat, rec["orig"]):
            assert o == tmpl.format(q["input"].split(marker, 1)[1]), q["id"]
        assert all(p.endswith(o) for p, o in zip(rec["pers"], rec["orig"])) and len(rec["rand"]) == n
        assert rec["user_index"] == sorted(rec["user_index"]) and max(rec["user_index"]) == 24
        print(f"  {task}: queries with no BM25 signal in first 25 users: {sum(x <= 0 for x in rec['top_score'])}/{n}")
    print("real-data prompt equivalence OK (movie_tagging, news_categorize)")
print("ALL DELTA EXTRACT TESTS PASSED")
