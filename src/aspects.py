import re

ASPECTS = {
    "performance":  ["crash", "lag", "laggy", "lagging", "fps", "frame rate", "framerate", "stutter",
                     "optimiz", "optimis", "unoptimiz", "freez", "load time",
                     "loading", "takes forever", "runs like", "smooth"],
    "bugs":         ["bug", "glitch", "broken", "unplayable", "unstable", "patch"],
    "price":        ["price", "refund", "worth", "money", "paid", "cost",
                     "expensive", "overpriced", "cheap", "sale", "penny", "dlc"],
    "monetization": ["microtransaction", "micro transaction", "pay to win", "p2w",
                     "loot box", "lootbox", "cash grab", "cashgrab", "greed",
                     "paid mod", "creation club", "scam"],
    "launcher/account": ["launcher", "epic games", "account", "login", "log in",
                     "drm", "spyware", "always online", "connection"],
    "developers":   ["dev", "developer", "publisher", "company", "support",
                     "promised", "abandon", "rockstar", "bethesda", "ubisoft"],
    "updates":   ["unfinished", "early access", "current state", "update",
                     "removed", "ruined", "downhill", "used to be"],
    "multiplayer":  ["multiplayer", "online", "server", "matchmaking", "co-op",
                     "coop", "with friends", "community"],
    "cheating":     ["hacker", "hack", "cheater", "cheat", "aimbot", "anti-cheat",
                     "vac", "banned"],
    "story":        ["story", "plot", "narrative", "writing", "character",
                     "dialogue", "ending", "quest", "lore", "journey"],
    "graphics":     ["graphic", "visual", "art style", "artstyle", "animation",
                      "texture"],
    "sound":        ["music", "soundtrack", "voice acting", "audio", "sound design"],
    "gameplay":     ["gameplay", "mechanic", "combat", "controls", "clunky",
                     "puzzle", "level design", "unbalanced", "rng", "ui", "tutorial"],
    "difficulty":   ["difficult", "challenging", "hard",],
    "replayability":["repetitive", "replay", "grind", "tedious", "chore", "content",
                     "hours", "addictive", "addicting", "hooked", "boring", "dull"],
    "atmosphere":   ["atmosphere", "open world", "explore",
                     "adventure", "horror", "realistic"],
    "mods":         ["mod", "workshop", "openiv", "custom"],
}

# Short keywords that must match as whole words, allowing a plural "s"
# (so "dev" matches "devs" but not "device", and "vac" doesn't match "vacation").
WHOLE_WORD = {"ui", "dev", "vac", "rng", "hack", "mod", "lag", "fps", "drm", "p2w", "dlc", "hard", "easy"}


def _pattern(kws):
    parts = [re.escape(k) + (r"s?\b" if k in WHOLE_WORD else "") for k in kws]
    return re.compile(r"\b(" + "|".join(parts) + r")", re.IGNORECASE)


# One regex per aspect. \b at the start means a keyword must begin a word,
# so "mod" matches "mods" but not "model".
ASPECT_PATTERNS = {aspect: _pattern(kws) for aspect, kws in ASPECTS.items()}


def find_aspects(text):
    """Return the list of aspects mentioned in a piece of text."""
    return [a for a, pat in ASPECT_PATTERNS.items() if pat.search(str(text))]
