# Fonts

Every font papel uses or provides is fetched on first use (or with `papel fonts fetch`) from a
pinned source and checked against its sha256; nothing is committed but the licences
(`data/licenses/`). Cache: `$PAPEL_CACHE/fonts` (default `~/.cache/papel/fonts`).
`papel fonts check` verifies the cache; `papel fonts export DIR` copies every file flat into DIR
with its licence. Managed by `papel fonts` (`data/font-pins.json`); google/fonts files are pinned at commit
`4662aa00aa3cbe69de11428b65ead922c2ab9683`.

| family | file | source | licence | sha256 |
|---|---|---|---|---|
| Libre Caslon Text | `LibreCaslonText[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librecaslontext/LibreCaslonText[wght].ttf | OFL-1.1 | `c11809dbfd544588…` |
| Libre Caslon Text | `LibreCaslonText-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librecaslontext/LibreCaslonText-Italic[wght].ttf | OFL-1.1 | `60ca1a3aade61c8c…` |
| Libre Caslon Display | `LibreCaslonDisplay-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librecaslondisplay/LibreCaslonDisplay-Regular.ttf | OFL-1.1 | `2340c497181e9446…` |
| EB Garamond | `EBGaramond[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/ebgaramond/EBGaramond[wght].ttf | OFL-1.1 | `ef9512f92f6d579e…` |
| EB Garamond | `EBGaramond-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/ebgaramond/EBGaramond-Italic[wght].ttf | OFL-1.1 | `bba2c4499c93c961…` |
| Libre Baskerville | `LibreBaskerville[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librebaskerville/LibreBaskerville[wght].ttf | OFL-1.1 | `05a95421961341c5…` |
| Libre Baskerville | `LibreBaskerville-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librebaskerville/LibreBaskerville-Italic[wght].ttf | OFL-1.1 | `223959683dc73ec4…` |
| Libre Bodoni | `LibreBodoni[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librebodoni/LibreBodoni[wght].ttf | OFL-1.1 | `0d543665bd869819…` |
| Libre Bodoni | `LibreBodoni-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librebodoni/LibreBodoni-Italic[wght].ttf | OFL-1.1 | `6a9b0c88764dcf6c…` |
| Old Standard | `OldStandard-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/oldstandardtt/OldStandard-Regular.ttf | OFL-1.1 | `42717a1280b523a5…` |
| Old Standard | `OldStandard-Italic.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/oldstandardtt/OldStandard-Italic.ttf | OFL-1.1 | `4b9522f4711317fc…` |
| Old Standard | `OldStandard-Bold.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/oldstandardtt/OldStandard-Bold.ttf | OFL-1.1 | `7d831e9d799ad23e…` |
| Besley | `Besley[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/besley/Besley[wght].ttf | OFL-1.1 | `71f352d8859c7876…` |
| Besley | `Besley-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/besley/Besley-Italic[wght].ttf | OFL-1.1 | `de502a1ab6b06a63…` |
| Libre Franklin | `LibreFranklin[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librefranklin/LibreFranklin[wght].ttf | OFL-1.1 | `2329f394b10ed1c7…` |
| Libre Franklin | `LibreFranklin-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/librefranklin/LibreFranklin-Italic[wght].ttf | OFL-1.1 | `b8d2f40203bd4d90…` |
| Archivo Narrow | `ArchivoNarrow[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/archivonarrow/ArchivoNarrow[wght].ttf | OFL-1.1 | `adbe027f625c8393…` |
| Archivo Narrow | `ArchivoNarrow-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/archivonarrow/ArchivoNarrow-Italic[wght].ttf | OFL-1.1 | `147c09214be086bf…` |
| League Gothic | `LeagueGothic[wdth].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/leaguegothic/LeagueGothic[wdth].ttf | OFL-1.1 | `3b0e998c9a003422…` |
| Oswald | `Oswald[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/oswald/Oswald[wght].ttf | OFL-1.1 | `5b38c246e255a12f…` |
| Jost | `Jost[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/jost/Jost[wght].ttf | OFL-1.1 | `6343b70971000b04…` |
| Jost | `Jost-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/jost/Jost-Italic[wght].ttf | OFL-1.1 | `15a6f7e3e11f9e8e…` |
| Courier Prime | `CourierPrime-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/courierprime/CourierPrime-Regular.ttf | OFL-1.1 | `72f793376f8e2841…` |
| Courier Prime | `CourierPrime-Italic.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/courierprime/CourierPrime-Italic.ttf | OFL-1.1 | `f1b9a5829789f7e5…` |
| Courier Prime | `CourierPrime-Bold.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/courierprime/CourierPrime-Bold.ttf | OFL-1.1 | `ff1f38786c849d1c…` |
| Pinyon Script | `PinyonScript-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/pinyonscript/PinyonScript-Regular.ttf | OFL-1.1 | `4aab130a6ed27f8b…` |
| News Cycle | `NewsCycle-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/newscycle/NewsCycle-Regular.ttf | OFL-1.1 | `8653ccce06d26dcf…` |
| News Cycle | `NewsCycle-Bold.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/newscycle/NewsCycle-Bold.ttf | OFL-1.1 | `97f733a3a414cef6…` |
| Merriweather | `Merriweather[opsz,wdth,wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/merriweather/Merriweather[opsz,wdth,wght].ttf | OFL-1.1 | `d0ed0e359e396af7…` |
| Merriweather | `Merriweather-Italic[opsz,wdth,wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/merriweather/Merriweather-Italic[opsz,wdth,wght].ttf | OFL-1.1 | `f68a8f4989258679…` |
| PT Serif | `PT_Serif-Web-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/ptserif/PT_Serif-Web-Regular.ttf | OFL-1.1 | `a4951fade06ff8f0…` |
| PT Serif | `PT_Serif-Web-Italic.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/ptserif/PT_Serif-Web-Italic.ttf | OFL-1.1 | `f57e95ff9dc85691…` |
| PT Serif | `PT_Serif-Web-Bold.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/ptserif/PT_Serif-Web-Bold.ttf | OFL-1.1 | `038ba7336bd7ea14…` |
| Charis SIL | `CharisSIL-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/charissil/CharisSIL-Regular.ttf | OFL-1.1 | `346337374aa347d6…` |
| Charis SIL | `CharisSIL-Italic.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/charissil/CharisSIL-Italic.ttf | OFL-1.1 | `e776e2961117b39c…` |
| Charis SIL | `CharisSIL-Bold.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/charissil/CharisSIL-Bold.ttf | OFL-1.1 | `68460d2b76c8f781…` |
| Source Serif 4 | `SourceSerif4[opsz,wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/sourceserif4/SourceSerif4[opsz,wght].ttf | OFL-1.1 | `97b2d4da6e3cb494…` |
| Source Serif 4 | `SourceSerif4-Italic[opsz,wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/sourceserif4/SourceSerif4-Italic[opsz,wght].ttf | OFL-1.1 | `15fbc7e4679489a5…` |
| Domine | `Domine[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/domine/Domine[wght].ttf | OFL-1.1 | `c63552cb60c658e9…` |
| Gelasio | `Gelasio[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/gelasio/Gelasio[wght].ttf | OFL-1.1 | `4daecea457258c9e…` |
| Gelasio | `Gelasio-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/gelasio/Gelasio-Italic[wght].ttf | OFL-1.1 | `52559e845a4d3351…` |
| League Spartan | `LeagueSpartan[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/leaguespartan/LeagueSpartan[wght].ttf | OFL-1.1 | `2dbb6290b39ab7c4…` |
| Public Sans | `PublicSans[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/publicsans/PublicSans[wght].ttf | OFL-1.1 | `d75a7dc1a27eb9e3…` |
| Public Sans | `PublicSans-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/publicsans/PublicSans-Italic[wght].ttf | OFL-1.1 | `6ce292b05aa8c66b…` |
| Work Sans | `WorkSans[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/worksans/WorkSans[wght].ttf | OFL-1.1 | `f50f61f2ba738e23…` |
| Work Sans | `WorkSans-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/worksans/WorkSans-Italic[wght].ttf | OFL-1.1 | `0a9f935ea490d347…` |
| Archivo, Archivo Gothic, Archivo Wide, Archivo Condensed | `Archivo[wdth,wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/archivo/Archivo[wdth,wght].ttf | OFL-1.1 | `0e094a7d3c7c4c25…` |
| Archivo, Archivo Gothic, Archivo Wide, Archivo Condensed | `Archivo-Italic[wdth,wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/archivo/Archivo-Italic[wdth,wght].ttf | OFL-1.1 | `305d13b4eb80e62f…` |
| Arvo | `Arvo-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/arvo/Arvo-Regular.ttf | OFL-1.1 | `f41bd41471ec2db7…` |
| Arvo | `Arvo-Italic.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/arvo/Arvo-Italic.ttf | OFL-1.1 | `a2eb63a0771b8d13…` |
| Arvo | `Arvo-Bold.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/arvo/Arvo-Bold.ttf | OFL-1.1 | `6239b2edee762db0…` |
| Bree Serif | `BreeSerif-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/breeserif/BreeSerif-Regular.ttf | OFL-1.1 | `fd080582d70112ef…` |
| Kameron | `Kameron[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/kameron/Kameron[wght].ttf | OFL-1.1 | `b7e9bf8756c3403c…` |
| Josefin Slab | `JosefinSlab[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/josefinslab/JosefinSlab[wght].ttf | OFL-1.1 | `52f8addf239848d1…` |
| Josefin Slab | `JosefinSlab-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/josefinslab/JosefinSlab-Italic[wght].ttf | OFL-1.1 | `2629d8e5c81bf652…` |
| Rokkitt | `Rokkitt[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/rokkitt/Rokkitt[wght].ttf | OFL-1.1 | `737b2881d2e98f85…` |
| Rokkitt | `Rokkitt-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/rokkitt/Rokkitt-Italic[wght].ttf | OFL-1.1 | `acd236589a7fb42b…` |
| Podkova | `Podkova[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/podkova/Podkova[wght].ttf | OFL-1.1 | `a7be6732a489b1c5…` |
| Bitter | `Bitter[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/bitter/Bitter[wght].ttf | OFL-1.1 | `ef2b9a711fb02f1e…` |
| Bitter | `Bitter-Italic[wght].ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/bitter/Bitter-Italic[wght].ttf | OFL-1.1 | `5e6e0af503171c9d…` |
| TeX Gyre Schola | `texgyreschola-regular.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyreschola-regular.otf | GFL (GUST Font License, LPPL-1.3c) | `935b82e25f56b1d1…` |
| TeX Gyre Schola | `texgyreschola-italic.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyreschola-italic.otf | GFL (GUST Font License, LPPL-1.3c) | `2f45b8c394037951…` |
| TeX Gyre Schola | `texgyreschola-bold.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyreschola-bold.otf | GFL (GUST Font License, LPPL-1.3c) | `988c7b2a0ff0eae7…` |
| TeX Gyre Bonum | `texgyrebonum-regular.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyrebonum-regular.otf | GFL (GUST Font License, LPPL-1.3c) | `8ad5a53ae61d710f…` |
| TeX Gyre Bonum | `texgyrebonum-italic.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyrebonum-italic.otf | GFL (GUST Font License, LPPL-1.3c) | `518836a0e5bd71f6…` |
| TeX Gyre Bonum | `texgyrebonum-bold.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyrebonum-bold.otf | GFL (GUST Font License, LPPL-1.3c) | `173710158270252e…` |
| TeX Gyre Termes | `texgyretermes-regular.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyretermes-regular.otf | GFL (GUST Font License, LPPL-1.3c) | `cc3fe7c707b81428…` |
| TeX Gyre Termes | `texgyretermes-italic.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyretermes-italic.otf | GFL (GUST Font License, LPPL-1.3c) | `6dd103a1672e5056…` |
| TeX Gyre Termes | `texgyretermes-bold.otf` | https://ctan.math.illinois.edu/fonts/tex-gyre/opentype/texgyretermes-bold.otf | GFL (GUST Font License, LPPL-1.3c) | `2fb3e952065fa153…` |
| Anton | `Anton-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/anton/Anton-Regular.ttf | OFL-1.1 | `a4ba3a92350ebb03…` |
| Special Elite | `SpecialElite-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/apache/specialelite/SpecialElite-Regular.ttf | Apache-2.0 | `a776fcb4ceb8bdf0…` |
| Archivo Black | `ArchivoBlack-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/archivoblack/ArchivoBlack-Regular.ttf | OFL-1.1 | `dd9a89a019b4849f…` |
| Pathway Gothic One | `PathwayGothicOne-Regular.ttf` | https://raw.githubusercontent.com/google/fonts/<commit>/ofl/pathwaygothicone/PathwayGothicOne-Regular.ttf | OFL-1.1 | `0b2785c0bbd9c676…` |
