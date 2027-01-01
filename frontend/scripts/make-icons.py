"""Makes src/styles/icons.css and src/assets/icons.woff2: only those Font Awesome icons that the site uses.
Run it after using a new "fa-..." name:  pip install fonttools brotli  &&  python scripts/make-icons.py  (in frontend/)
"""
import io
import pathlib
import re
import urllib.request

from fontTools import subset
from fontTools.ttLib import TTFont

FROM = "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/"
OWN = {"fa-spin"}  # an animation of the site's own, not an icon
here = pathlib.Path(__file__).resolve().parent.parent


def load(path):
    return urllib.request.urlopen(urllib.request.Request(FROM + path, headers={"User-Agent": "Mozilla/5.0"})).read()


used = set()
for file in (here / "src").rglob("*.js*"):
    used |= set(re.findall(r"\bfa-[a-z0-9-]+", file.read_text(encoding="utf-8")))
codes = {}
for names, code in re.findall(r'((?:\.fa-[a-z0-9-]+:before,?)+)\{content:"\\([0-9a-f]+)"\}', load("css/all.min.css").decode()):
    for name in re.findall(r"fa-[a-z0-9-]+", names):
        codes[name] = code
icons = sorted(used - OWN)
missing = [i for i in icons if i not in codes]
if missing:
    raise SystemExit(f"Not in Font Awesome: {missing}")

font = TTFont(io.BytesIO(load("webfonts/fa-solid-900.woff2")))
options = subset.Options(flavor="woff2", hinting=False)
cut = subset.Subsetter(options)
cut.populate(unicodes=[int(codes[i], 16) for i in icons])
cut.subset(font)
font.flavor = "woff2"
(here / "src/assets").mkdir(exist_ok=True)
font.save(here / "src/assets/icons.woff2")

rules = "\n".join(f'.{i}::before {{ content: "\\{codes[i]}"; }}' for i in icons)
(here / "src/styles/icons.css").write_text(f"""/* Made by scripts/make-icons.py: run it after using a new icon.
   Font Awesome Free 6.4.0 by @fontawesome - https://fontawesome.com - Icons: CC BY 4.0, Fonts: SIL OFL 1.1, Code: MIT */
@font-face {{ font-family: "Site icons"; font-weight: 900; font-display: block; src: url("../assets/icons.woff2") format("woff2"); }}
.fas {{ display: inline-block; font-family: "Site icons"; font-style: normal; font-variant: normal; font-weight: 900; line-height: 1; text-rendering: auto; -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; }}
{rules}
""", encoding="utf-8", newline="\n")
print(len(icons), "icons")
