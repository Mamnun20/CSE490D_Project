import sys, json, gzip, re
sys.argv = [sys.argv[0]] + sys.argv[1:]
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game_state_analysis_original as g
def get_json(url, **k):
    m = re.search(r"events/(\d+)\.json", url)
    if m: return json.load(gzip.open(f"cache/events/{m.group(1)}.json.gz"))
    if "matches/2/27" in url: return json.load(open("cache/matches_Premier_League.json"))
    raise ValueError(url)
g.get_json = get_json
g.main()
