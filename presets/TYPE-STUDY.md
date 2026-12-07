# Type study (round 3): faces chosen by side-by-side crops at the same scale

Method (`tools/typestudy.py`): crop body text from the reference scans (the presets' fitting and held-out pages, cached
by `presets/fit_presets.py`), measure each crop's x-height (the line profile's sharpest rise and fall), line pitch and
stem width (the mean of the middle half of the horizontal ink runs inside the x-height band), and set each candidate
OFL face at the scan's own x-height in Chromium and measure it the same way. Stem/x-height is scale-free, so scan and
render compare directly. The choice is the face whose set width (characters per line at the same x-height) and
letterforms match, with strokes at or a little under the scan's: the scan's strokes already include ink spread, and the
core's ink model adds that to ours. Weights are pre-ink.

| preset | role | reference look (scan) | real stem/x-ht | face chosen | ours stem/x-ht | x-height, leading |
|---|---|---|---|---|---|---|
| newspaper-1961 | body | Chronicle-Star 9 May 1961, Chronicle 14 Nov 1961 (~330 dpi): wide Excelsior/Corona-class serif, open tracking, ~31 characters a line, x-height/pitch 0.41-0.42 | 0.22-0.24 | **Charis SIL 400**, +0.045 em tracking | 0.206-0.211 | 3.5 pt; 7.3/8.3 pt |
| newspaper-1961 | ad body | as body | | Charis SIL 400 | | 8.0/9.4 pt |
| newspaper-1961 | heads, small-ad heads | condensed gothic and bold serif heads | | League Gothic; small ads from the period pool | | |
| literary-weekly-1960-bw | body, ad body | Florida Wildlife June 1962 p. 9: sturdy Century-class serif | 0.209 | **Charis SIL 400**, +0.02 em | 0.204 | 4.5 pt; 9.3/12.6 pt |
| literary-weekly-1960-bw | think-small heads | Futura-class bold (DDB pages 1959-62) | | Jost 700 | | |
| science-mechanics-1960-backpage | editorial and how-to body | S&M Apr 1960 p. 191, Feb 1960 p. 171: Century/Ionic serif (was set in a grotesque: wrong) | 0.209 | **Charis SIL 400**, +0.02 em | 0.202 | 7.6/8.2 pt |
| science-mechanics-1960-backpage | small-ad body (serif ads) | S&M Apr 1960 p. 227: bold Century-like text | 0.269 | **Libre Baskerville 500** in the serif entries of the face pool | 0.239 | 7.0/7.8 pt |
| science-mechanics-1960-backpage | captions | S&M Apr 1960 p. 219: bold grotesque | 0.336 | **Libre Franklin 700** | 0.300 | 7 pt |
| mail-order-catalog-1963 | body, item text, order lines | Montgomery Ward 1963 Garden Catalog (~500 dpi): Spartan/Twentieth Century-class geometric sans, single-storey a, straight-tailed y, no slabs; set nearly solid (x-height/pitch 0.46) | 0.27-0.28 | **Jost 540**, +0.03 em (round 3 had Jost 450, 0.221: too light) | 0.267 | 3.25 pt; 7.1/7.2 pt |
| mail-order-catalog-1963 | item heads, section heads | heavy geometric (Blueberries), medium geometric caps | | Jost 800 / Jost caps | | |
| mail-order-catalog-1963 | run-in lines | bold slab (New, Improved Hybrid Varieties) | | Besley 700 | | |
| mail-order-catalog-1963 | prices | dollars in the heavy head face, cents raised small ($3⁴⁵) | | Jost 800 with raised cents | | |

Candidates rejected: Libre Baskerville (narrower than the news and Century faces at the same x-height, and heavier at
the Florida Wildlife size), Merriweather (an Excelsior-like design, but its width axis only adds ~3 % and its x-height
is so tall that it sets ~25 % too many characters a line), PT Serif, Source Serif 4, Domine and Gelasio (lighter or
narrower), Public Sans / Work Sans / Libre Franklin for the catalogue (grotesques with double-storey a, too light).
Faces added to the pinned set for the study: News Cycle, Merriweather, PT Serif, Charis SIL, Source Serif 4, Domine,
Gelasio, Public Sans, Work Sans, Archivo, Pathway Gothic One (all SIL OFL 1.1, from the pinned google/fonts commit,
sha256 in `data/font-pins.json`).

## Round 4

**Catalogue body.** The core's side-by-side read the Montgomery Ward body as a geometric slab serif. At 100 % on the
~500 dpi crop it is a geometric sans: `i l r f` carry no slabs, the `y` tail is straight, the `a` single-storey. The
real gap was weight. Measured against the scan's 0.271:

| face | stem/x-ht | notes |
|---|---|---|
| Jost 450 (round 3) | 0.221 | too light |
| Jost 500 / **540** / 550 / 600 | 0.251 / **0.267** / 0.273 / 0.294 | 540 chosen: breaks the scan's lines word for word |
| Bree Serif 400 | 0.244 | single-storey a, but slabs and a cursive y; sets ~10 % narrow |
| Rokkitt 500 / 600 / 700 | 0.244 / 0.261 / 0.311 | double-storey a |
| Kameron 400 / 500 / 600 | 0.196 / 0.247 / 0.299 | double-storey a |
| Josefin Slab 600 / 700 | 0.186 / 0.244 | single-storey a, x-height far too small |
| Arvo 400 / 700 | 0.194 / 0.311 | double-storey a; no in-between weight |
| Podkova 500 / 600 | 0.217 / 0.234 | double-storey a |

None of the pinned slabs has an alternate `a` (checked in GSUB). The slab candidates stay pinned for repeat studies.

**Newspaper body.** Charis SIL 400 against Domine (an Ionic) on both 1961 papers:

| face | Chronicle-Star (real 0.220) | Chronicle (real 0.242) |
|---|---|---|
| **Charis SIL 400** | **0.211** | **0.206** |
| Domine 400 | 0.194 | 0.198 |
| Domine 450 | 0.209 | 0.201 |

Kept Charis: it is closer on stroke on both papers, and at the same x-height Domine's wider, rounder set gives fewer
characters a line than the scans' ~31.


## After blind test 2: period revivals

Blind test 2 (37 of 48 right) named "modern digital typefaces" as its second-strongest tell: Charis SIL read as a
screen serif (Merriweather/Literata), its italic as a modern humanist italic, Libre Franklin as Arial and Archivo
Narrow as Arial Narrow. What read as real was Century-style type. Every candidate below was set in the scan's own words
and line breaks at the scan's x-height and compared at 100 % (`tools/typestudy.py` measures; side-by-side crops by
the same method).

| preset, role | reference | real stem/x-ht | chosen | ours | licence | rejected |
|---|---|---|---|---|---|---|
| weekly, body and ad | Florida Wildlife 1962: Century Schoolbook / Expanded (ball terminals on a and r, open e) | 0.209 | **TeX Gyre Schola 400**, +0.015 em | 0.218 | GUST Font License (LPPL 1.3c) | Charis (narrow, calligraphic), Old Standard (a Modern: hairline contrast), Besley (too heavy-slabbed), TeX Gyre Bonum (Bookman: too wide and round) |
| newspaper, body, ad, classified | Chronicle-Star / Chronicle 1961: Corona/Excelsior-class Century news face, bold paragraphs in Century bold | 0.22-0.24 | **TeX Gyre Schola 400**, +0.03 em | 0.218 | GFL | Charis (read as Baskerville-like), Domine 400/450 (0.19-0.21; wider, rounder), Old Standard |
| back page, editorial and how-to (roman and italic) | S&M Apr 1960 p. 191: Century Expanded with a true Century italic | 0.209 | **TeX Gyre Schola 400 / italic** | 0.219 | GFL | Charis (humanist italic) |
| back page, display-ad and small-ad body | S&M Apr 1960 p. 227: Century Schoolbook regular, inked heavy | 0.269 (printed) | **TeX Gyre Schola 400** (the ink does the rest) | 0.218 | GFL | Schola Bold (0.353: too heavy), Libre Baskerville 500 |
| back page, captions, running heads, bold gothic | S&M Apr 1960 p. 219: News Gothic Bold (single-storey g, narrow, generous spacing) | 0.336 | **Archivo Gothic** = Archivo 780 at 88 % width, +0.045 em | 0.33 | OFL | Libre Franklin 700 (0.30, read as Arial), News Cycle Bold (0.219: right shape, far too light), Archivo at 100 % (too round), Archivo Black (0.39) |
| back page and newspaper, regular gothic (small-ad and classified body) | News Gothic class | | **News Cycle 400** | | OFL | Archivo Narrow (read as Arial Narrow), Libre Franklin |
| captions (weekly) | italic of the text face | | **TeX Gyre Schola italic** | | GFL | Libre Caslon italic |

Fonts from outside google/fonts are fetched from fixed CTAN mirrors and pinned by sha256 like the rest; their licence
texts are in `data/licenses/` (`texgyreschola-GUST-FONT-LICENSE.txt`). **C059** (URW's Century
Schoolbook, from Artifex's urw-base35) is AGPL-3.0 with an exemption that covers embedding in PostScript and PDF
documents only; it says nothing of raster output, so it is not used. TeX Gyre Schola is a derivative of the same URW
design under the GUST Font License.

No free face matched exactly: the catalogue's geometric (kept: Jost 540, see round 4), and a true **Franklin Gothic**
(Libre Franklin reads as a modern grotesque; the bold-gothic roles use Archivo held narrow instead). **Alte Haas
Grotesk** has no clear licence and was not tried.


## After blind test 3: figures, small-ad bodies, one text family per page

- **Figures are lining everywhere** (`font-variant-numeric: lining-nums` on every page and block). Old-style figures were
  turned on for every Century-class body before, and blind test 3 read "1960", "PAGE 23", "350 degrees" and "$6.95" in
  descending figures as the clearest tell. A preset can ask for them (`figures: oldstyle` on a role) only where its
  reference pages show them; none does. Every pinned face was checked: with lining figures on, all set digits at cap
  height (EB Garamond and Libre Bodoni flagged 2 px of overshoot, not descending figures);
  `tests/test_round4.py::test_rendered_figures_are_lining` measures them in set type for all four presets.
- **Small-ad bodies are Century.** S&M Apr 1960 p. 227 sets nearly every small-ad body in Century Schoolbook, with
  gothic (Alternate Gothic, Franklin/News Gothic Bold) for heads and a few bold lines. News Cycle as a body read as "a
  tight, condensed modern grotesque" (0068, 0040), so small-ad bodies and the back page's classified are now TeX Gyre
  Schola; one advertiser per pool is all-gothic (Archivo Gothic).
- **One text family per weekly page.** The weekly's small ads, classified, running head and folio were Libre Caslon
  beside Century text; they are Schola now (Caslon stays as one advertiser's display face).
- **Revival faces that read as digital are out of the advertiser pools:** EB Garamond, Old Standard, Libre Baskerville.
- **0071 ("a roman and italic close to Georgia")** was the back page's how-to set in TeX Gyre Schola roman and italic,
  the face chosen for that role. There is no closer free Century italic (C059 is AGPL and not usable for raster pages).
  It stays, but now with lining figures.

| preset | role | face |
|---|---|---|
| literary weekly | body, ad, caption (italic), classified, running head, folio, small-ad body | TeX Gyre Schola (caption italic) |
| | headlines | Libre Caslon Display; think-small and headline-only ads: Jost 700 |
| | small-ad pool (display / body) | Caslon Display / Caslon Text; Libre Bodoni / Schola; Jost / Schola; TeX Gyre Bonum / Schola |
| newspaper | body, ad, classified, small-ad body | TeX Gyre Schola |
| | headlines | League Gothic (Alternate Gothic) |
| | captions | Archivo Gothic 700 (News Gothic Bold class) |
| | running head | Besley |
| | small-ad pool | League Gothic, Besley, Jost, Archivo Black, Bonum over Schola; one all-Archivo Gothic |
| back page | body (editorial, how-to), ad, classified, small-ad body | TeX Gyre Schola |
| | headlines | League Gothic |
| | captions, running head, folio | Archivo Gothic (780, 88 % width) |
| | small-ad pool | League Gothic, Jost, Archivo Gothic, Besley, Libre Bodoni, Bonum over Schola; Archivo Black over Archivo Gothic |
| catalogue | body, ad, classified, captions, running head, folio | Jost 540 (Spartan class) |
| | item heads, prices | Jost 800 |
| | run-in lines | Besley 700 |


## After blind test 4: advertiser faces and bolds, line-cast spacing

Blind test 4 read "a modern digital Century Schoolbook look" as the top tell, the bold most of all ("ON TODAY",
"Dept. 663"): every small-ad body and the back page's classified had become Schola, so the page was uniform. On S&M
Apr 1960 p. 227 every bold line is a gothic or geometric face, none is Century Schoolbook Bold:

| reference line | class | adopted | licence |
|---|---|---|---|
| "VON SCHRADER MFG. CO.", "Make BIG Money!" | Futura Bold / Bold Italic | Jost 700 / 700 italic | OFL |
| "Just press down—The letters come up!" | News Gothic / Franklin Bold, narrow | Archivo Gothic (Archivo 800 at 88 %) | OFL |
| "MUSTANG AIRCRAFT CO." | extended Franklin / Gothic No. 13 | Archivo Wide (Archivo 800 at 112 %) | OFL |
| (Bookman shops elsewhere in the period) | Bookman Bold | TeX Gyre Bonum Bold | GUST Font License |

Each advertiser in a preset's pool now names its display face, body, **bold face** and a body size of its own
(`small_ad_faces: [display, body, head weight, caps, body weight, bold, bold weight, body scale]`). Bodies are spread
over Century Schoolbook (TeX Gyre Schola), Times (**TeX Gyre Termes**, newly pinned from CTAN, GUST Font License),
Bookman (TeX Gyre Bonum), Futura (Jost), a gothic (Archivo Gothic) and Caslon (weekly only). The back page's classified
is Termes. Schola Bold is set by no shop.

Spacing: no pair kerning (`font-kerning: none`: line-cast matrices had none), greedy line breaking (browsers'
`text-wrap: pretty` evened every line), and each letter's position within a word snapped to an 18-unit grid of its own
size, in whole pixels and only ever opening the fit (the Linotype unit system's coarse, uneven letter fit).


## After blind test 5: catalogue faces by department, a news face for the classified

The reviewer grouped the catalogue crops as "Futura-style type on the same pink-beige paper". The real held-out pages
do not use one face. The 1961 Wards tool pages (crops 0058, 0071) set their listings in a light geometric slab (Memphis /
Stymie Light, with a double-storey a). The 1963 garden book (0043) and the tool tables (0016) use a geometric text sans of
the Spartan / Twentieth Century class, with a larger x-height than Futura. Bold item lines are in a bold of either, or in a
bold grotesque (0027). Each catalogue page now draws one setting, weighted by its department:

| body (listings, descriptions) | names, prices, key letters | departments | period model | licence |
|---|---|---|---|---|
| League Spartan 360 (newly pinned) | League Spartan 600 | garden, home, hobby, sport | Spartan / Twentieth Century Medium | OFL |
| League Spartan 340 | Archivo Gothic 700 | any | Spartan + Franklin Gothic bold | OFL |
| Rokkitt 340 | Rokkitt 600 | workshop, sport, hobby | Stymie / Memphis Light | OFL |
| Rokkitt 380 | Rokkitt 650 | workshop, garden, home | Stymie Light | OFL |

Weights are set so the printed stems stay as thin as the references' at the blind-test crop size (the core adds the
ink spread). Heavier settings printed "thick" strokes over 1 to 4 % of a column, against about 0.3 % on the real
pages, so the harness found no catalogue type crops: League Spartan 420, Arvo 400 (its lightest weight, so Arvo is
out), and Jost 420 or more. Jost (Futura) is out of the pool: blind test 5 grouped and called it.

**Classified (back page):** in blind test 5, TeX Gyre Termes read as modern Times (crops 0005, 0023 and 0031). The
real 1961 newspaper text (Pascagoula Chronicle) is Ionic / Excelsior class: wide, sturdy and low-contrast. Of the
licence-clear faces, TeX Gyre Schola (Century) is the closest. The newspaper preset already uses it for its classified,
and the reviewer could not tell that preset from real. The classified is now set nearly solid (5.8/6.1 pt). The shops
that had a Termes body now use Schola, Bonum or Archivo Gothic.

**Word spacing:** in running text, short runs of words (25 to 35 % of the text) get a base space a little tighter
(-0.025 to -0.06 em) or looser (+0.04 to +0.11 em), and about one run in eight is letterspaced. Justification spreads
each line's slack equally over all its spaces, so the spaces inside a run come out narrower or wider than their
neighbours, and some lines set tight. The back page also hyphenates words from five letters.
