"""Follow-up noise variants for Exp. 4: noise in front, other seeds, other distractor pools.

Same rules as exp34/make_variants.py: sentences that share a BM25 term with the query are removed, the order is
random per query with a fixed seed, and the text is cut to the exact word count, so the levels are nested.
The two extra pools were written after the main results were known: treat them as exploratory.
"""
import random
import re
import sys

from run_all4 import RES

sys.path.insert(0, str(RES / "exp34"))
import make_variants as MV  # noqa: E402

FACTS = """Mercury orbits closest to the sun.
Quartz crystals form inside igneous granite.
Nitrogen comprises most of Earth's atmosphere.
Archimedes studied levers and buoyant force.
Basalt rocks cool rapidly near volcanoes.
Prime numbers divide only by themselves.
Chlorophyll absorbs red and violet wavelengths.
Tungsten melts at extremely high temperatures.
Euclid compiled geometry into thirteen volumes.
Tectonic plates drift several centimeters yearly.
Helium remains gaseous near absolute zero.
Kepler described elliptical planetary orbital paths.
Obsidian forms when felsic lava cools.
Botanists classify ferns among vascular plants.
Cobalt imparts deep pigments to ceramics.
Pythagoras explored ratios among integer squares.
Glaciers carve broad valleys across continents.
Sodium reacts vigorously upon meeting oxygen.
Eratosthenes estimated Earth's circumference using shadows.
Feldspar minerals appear throughout continental crust.
Hydrogen represents the lightest chemical element.
Ptolemy catalogued over one thousand stars.
Limestone originates largely from marine shells.
Graphite conducts electricity across carbon layers.
Fibonacci popularized positional numerals across Europe.
Uranus rotates nearly sideways on axis.
Silica constitutes the primary glass ingredient.
Galileo observed four moons orbiting Jupiter.
Bauxite serves as primary aluminum ore.
Mendeleev arranged elements by atomic properties.
Triton orbits Neptune in retrograde motion.
Titanium resists corrosion in saline environments.
Descartes linked algebraic equations with geometry.
Pumice floats because trapped bubbles remain.
Phosphorus glows faintly during slow oxidation.
Copernicus placed Earth among orbiting planets.""".splitlines()

FORUM = """Thanks in advance for your help.
Sorry if this was asked before.
Any quick suggestions would be great.
Appreciate anyone taking time to reply.
Hope this belongs in this section.
Let me know if links work.
Still searching after several long hours.
Would really love any leads here.
Please excuse my rough phrasing today.
Trying again after my earlier thread.
Just checking if anybody remembers this.
Thanks everyone for reading my post.
Hopefully someone recognizes what I mean.
Apologies if my description feels vague.
Grateful for any pointers at all.
Been trying to locate this forever.
Please forgive any typos in here.
Any tips would help tremendously today.
Posting here as my last resort.
Will gladly check every suggestion shared.
Sorry to bother everyone this afternoon.
Really appreciate all the friendly replies.
Let me clarify if anything confuses.
Hopefully this rings something for somebody.
Thanks again for checking this thread.
Would truly value any helpful hints.
Just hoping someone might recall this.
Appreciate your patience with my question.
Feel free to suggest close matches.
Been stuck thinking about this lately.
Thanks so much for your time.
Please ignore if posted wrongly here.
Any direction whatsoever would be awesome.
Sorry for bringing up old topics.
Looking forward to reading your replies.
Many thanks to everyone stopping by.""".splitlines()

POOLS = {"admin": MV.POOL, "facts": FACTS, "forum": FORUM}
for _p in POOLS.values():
    assert len(set(_p)) == 36 and all(len(s.split()) == 6 for s in _p)
    assert not any(MV.BANNED & set(re.findall(r"[a-z]+", s.lower())) for s in _p)


def noise(task, qid, query, rate, pool="admin", seed=MV.SEED, _terms={}):
    terms = _terms.setdefault(task, MV.load_tokenizer(task))
    order = random.Random(f"{seed}|{task}|{qid}").sample(POOLS[pool], len(POOLS[pool]))
    own = set(terms(query))
    words = " ".join(s for s in order if not own & set(terms(s))).split()
    return " ".join(words[:MV.n_added(rate, len(query.split()))])


def variants(task, ids, texts, rate, side, pool="admin", seed=MV.SEED):
    t = [noise(task, q, b, rate, pool, seed) for q, b in zip(ids, texts)]
    return [f"{n} {b}" if side == "front" else f"{b} {n}" for n, b in zip(t, texts)]
