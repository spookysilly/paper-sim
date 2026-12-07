# Preset sources

Every preset was fitted by `presets/fit_presets.py` to the scans below (downloaded to a cache, not committed). Committed per preset: the YAML (parameters, provenance, validation scores), compact reference statistics at 1, 0.5 and 0.33 of the scan size (`refstats/<preset>/`), and an 8-bit paper texture bank of bare-paper patches (`banks/<preset>.npz`, no printed content).

## general-weekly-1962-4c

Aliases: life-1962-4c, general-weekly-4c, colour-weekly-1962. Ad page of an early-1960s colour fan/general magazine on coated stock (process colour, fine screen). Fitted to three 1961 Photoplay pages (February, November, December issues); March and April 1961 pages are held out; a 1964 LIFE ad is the different-publication check. Photoplay is a monthly: no public-domain high-resolution LIFE pages were found to fit to. Fitted ruling: 91 lpi at 323 dpi.

Fitted to:
- photoplay-1961-02-cutex.jpg (1961-02): https://upload.wikimedia.org/wikipedia/commons/3/34/Even_a_peacock_could_envy_colors_by_CUTEX%2C_1961.jpg (item https://commons.wikimedia.org/wiki/File:Even_a_peacock_could_envy_colors_by_CUTEX,_1961.jpg). Licence: Public domain as tagged on Wikimedia Commons (Photoplay, February 1961)
- photoplay-1961-12-hudnut.jpg (1961-12): https://upload.wikimedia.org/wikipedia/commons/a/a5/Fashion_%27Quick%27_by_Richard_Hudnut%2C_1961.jpg (item https://commons.wikimedia.org/wiki/File:Fashion_%27Quick%27_by_Richard_Hudnut,_1961.jpg). Licence: Public domain as tagged on Wikimedia Commons (Photoplay, December 1961)
- photoplay-1961-11-maidenform-girdle.jpg (1961-11): https://upload.wikimedia.org/wikipedia/commons/3/37/Toni_Owen%27s_dreams_begin_with_a_maidenform_girdle%2C_1961.jpg (item https://commons.wikimedia.org/wiki/File:Toni_Owen%27s_dreams_begin_with_a_maidenform_girdle,_1961.jpg). Licence: Public domain as tagged on Wikimedia Commons (Photoplay, November 1961)

Pages: fitting ['photoplay-1961-02-cutex.jpg', 'photoplay-1961-12-hudnut.jpg', 'photoplay-1961-11-maidenform-girdle.jpg']; texture bank ['photoplay-1961-02-cutex.jpg', 'photoplay-1961-12-hudnut.jpg', 'photoplay-1961-11-maidenform-girdle.jpg']; held out (other issues) ['photoplay-1961-03-dee-darin.jpg', 'photoplay-1961-04-maidenform-bra.jpg']; held out (same issue) ['photoplay-1961-12-samsonite.jpg', 'photoplay-1961-11-kotex.jpg'].

**Not usable yet:** its fitted pages disagree with each other (leave-one-out 0.34-0.86) and generated pages score below every real page; needs 3-4 high-resolution (>= 300 dpi) full-colour pages from one early-1960s general magazine, which were not found under a public-domain/CC0 statement (searched again Dec 2026: Internet Archive magazine_rack and 1960-63 magazine uploads, Wikimedia Commons, Library of Congress; Internet Archive LIFE 1960s uploads carry a public-domain mark that is not correct, so they were not used)

Held out (not used in fitting or texture):
- photoplay-1961-03-dee-darin.jpg (1961-03): https://upload.wikimedia.org/wikipedia/commons/9/90/Sandra_Dee_%26_Bobby_Darin%2C_Photoplay_March_1961.jpg. Licence: Public domain as tagged on Wikimedia Commons (Photoplay, March 1961 cover)
- photoplay-1961-04-maidenform-bra.jpg (1961-04): https://upload.wikimedia.org/wikipedia/commons/2/22/I_dreamed_I_walked_a_tightrope_in_my_maidenform_bra%2C_1961.jpg. Licence: Public domain as tagged on Wikimedia Commons (Photoplay, April 1961)
- photoplay-1961-12-samsonite.jpg (1961-12): https://upload.wikimedia.org/wikipedia/commons/6/67/Samsonite_Silhouette_Hat_Box%2C_1961.jpg. Licence: Public domain as tagged on Wikimedia Commons (Photoplay, December 1961)
- photoplay-1961-11-kotex.jpg (1961-11): https://upload.wikimedia.org/wikipedia/commons/b/b4/A_new_Kotex_super_napkin_for_extra_protection%2C_1961.jpg. Licence: Public domain as tagged on Wikimedia Commons (Photoplay, November 1961)

Different publication of the same kind (check only):
- life-1964-quaker.jpg (1964): https://upload.wikimedia.org/wikipedia/commons/c/cb/1964_Quaker_state_life_magazine_ad.jpg. Licence: Public domain as tagged on Wikimedia Commons (from Flickr 16314634945)

## literary-weekly-1960-bw

Aliases: newyorker-1960-bw, literary-1960-bw, bw-magazine-1960. Black-and-white editorial magazine page of 1960-64: fine black halftones on smooth uncoated stock, crisp serif text. Fitted to Florida Wildlife pages (a stand-in: no public-domain scans of the New Yorker were found). Fitted ruling: 101 lpi at 376 dpi.

Fitted to:
- fw-1960-11-n22.jpg (1960-11): https://archive.org/download/floridawildlife11-1960/page/n22.jpg (item https://archive.org/details/floridawildlife11-1960). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- fw-1962-06-n8.jpg (1962-06): https://archive.org/download/floridawildlife06-1962/page/n8.jpg (item https://archive.org/details/floridawildlife06-1962). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- fw-1964-02-n17.jpg (1964-02): https://archive.org/download/floridawildlife02-1964/page/n17.jpg (item https://archive.org/details/floridawildlife02-1964). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)

Pages: fitting ['fw-1960-11-n22.jpg', 'fw-1962-06-n8.jpg', 'fw-1964-02-n17.jpg']; texture bank ['fw-1960-11-n22.jpg', 'fw-1962-06-n8.jpg', 'fw-1964-02-n17.jpg']; held out (other issues) ['fw-1961-03-n10.jpg', 'fw-1963-01-n10.jpg']; held out (same issue) ['fw-1960-11-n10.jpg'].

Held out (not used in fitting or texture):
- fw-1961-03-n10.jpg (1961-03): https://archive.org/download/floridawildlife03-1961/page/n10.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- fw-1963-01-n10.jpg (1963-01): https://archive.org/download/floridawildlife01-1963/page/n10.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- fw-1960-11-n10.jpg (1960-11): https://archive.org/download/floridawildlife11-1960/page/n10.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)

Different publication of the same kind (check only):
- illio-1960-p87.jpg (1960): https://upload.wikimedia.org/wikipedia/commons/1/11/Remember_to_order_the_Pepsi%2C_1960.jpg. Licence: Public domain as tagged on Wikimedia Commons (Illio 1960 yearbook; Internet Archive Book Images, no known copyright restrictions)

## mail-order-catalog-1963

Aliases: sears-catalog-1963, catalog-1963, department-store-catalog-1964. Mail-order catalogue page, 1963: letterpress/offset on thin catalogue stock, process-colour and black halftones, dense small type. Fitted to the Montgomery Ward 1963 garden catalogue scanned at 600 ppi (downsampled to ~500 dpi), which resolves the screen. Fitted ruling: 132 lpi at 506 dpi.

Fitted to:
- mw-1963-garden-n10-4200.jpg (1963): https://archive.org/download/MontgomeryWard1963GardenCatalog/page/n10.jpg (item https://archive.org/details/MontgomeryWard1963GardenCatalog). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/) (uploader: APT Building Technology Heritage Library)
- mw-1963-garden-n20-4200.jpg (1963): https://archive.org/download/MontgomeryWard1963GardenCatalog/page/n20.jpg (item https://archive.org/details/MontgomeryWard1963GardenCatalog). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- mw-1963-garden-n40-4200.jpg (1963): https://archive.org/download/MontgomeryWard1963GardenCatalog/page/n40.jpg (item https://archive.org/details/MontgomeryWard1963GardenCatalog). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)

Pages: fitting ['mw-1963-garden-n10-4200.jpg', 'mw-1963-garden-n20-4200.jpg', 'mw-1963-garden-n40-4200.jpg']; texture bank ['mw-1963-garden-n10-4200.jpg', 'mw-1963-garden-n20-4200.jpg', 'mw-1963-garden-n40-4200.jpg']; held out (other issues) ['mw-1961-ss-tools-n10.jpg', 'mw-1961-ss-tools-n20.jpg', 'mw-1961-ss-tools-n30.jpg', 'mw-1961-ss-tools-n40.jpg']; held out (same issue) ['mw-1963-garden-n60-4200.jpg', 'mw-1963-garden-n70-4200.jpg'].

Held out (not used in fitting or texture):
- mw-1961-ss-tools-n10.jpg (1961): https://archive.org/download/montgomery-ward-1961-spr-sum-catalog-tools/page/n10.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- mw-1961-ss-tools-n20.jpg (1961): https://archive.org/download/montgomery-ward-1961-spr-sum-catalog-tools/page/n20.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- mw-1961-ss-tools-n30.jpg (1961): https://archive.org/download/montgomery-ward-1961-spr-sum-catalog-tools/page/n30.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- mw-1961-ss-tools-n40.jpg (1961): https://archive.org/download/montgomery-ward-1961-spr-sum-catalog-tools/page/n40.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- mw-1963-garden-n60-4200.jpg (1963): https://archive.org/download/MontgomeryWard1963GardenCatalog/page/n60.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- mw-1963-garden-n70-4200.jpg (1963): https://archive.org/download/MontgomeryWard1963GardenCatalog/page/n70.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)

Different publication of the same kind (check only):
- wbell-1964-n181.jpg (1964): https://archive.org/download/w-bell-department-store-1964/page/n181.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- wbell-1964-n150.jpg (1964): https://archive.org/download/w-bell-department-store-1964/page/n150.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- wbell-1964-n100.jpg (1964): https://archive.org/download/w-bell-department-store-1964/page/n100.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- wbell-1964-n120.jpg (1964): https://archive.org/download/w-bell-department-store-1964/page/n120.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- gallagher-1962-n10.jpg (1962): https://archive.org/download/helen-gallagher-foster-house-christmas-catalog-1962/page/n10.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)

## newspaper-1961

Aliases: newsprint-1961, newspaper-1960s. 1961 US newspaper page as digitised from microfilm (greyscale): newsprint, coarse halftones, bold body type. Fitted to one paper, the Pascagoula Chronicle / Chronicle-Star (Mississippi, 1961; one publisher, one ~65 lpi screen), from Library of Congress scans fetched at 75 % of the master size (~330 dpi), which resolve the screen; the Holmes County Herald (a finer ~90 lpi screen) is held out as a different publication. Fitted ruling: 62 lpi at 329 dpi.

Fitted to:
- hr-chronicle-1961-11-14-p1.jpg (1961-11-14): https://tile.loc.gov/image-services/iiif/service:ndnp:msar:batch_msar_obsidian_ver01:data:sn87065526:00383345315:1961111401:0207/full/pct:75/0/default.jpg (item https://www.loc.gov/resource/sn87065526/1961-11-14/ed-1/?sp=1). Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)
- hr-chronstar-1961-05-09-p1.jpg (1961-05-09): https://tile.loc.gov/image-services/iiif/service:ndnp:msar:batch_msar_obsidian_ver01:data:sn87065530:00383345303:1961050901:0024/full/pct:75/0/default.jpg (item https://www.loc.gov/resource/sn87065530/1961-05-09/ed-1/?sp=1). Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)
- hr-chronicle-1961-10-17-p1.jpg (1961-10-17): https://tile.loc.gov/image-services/iiif/service:ndnp:msar:batch_msar_obsidian_ver01:data:sn87065526:00383345315:1961101701:0115/full/pct:75/0/default.jpg (item https://www.loc.gov/resource/sn87065526/1961-10-17/ed-1/?sp=1). Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)

Pages: fitting ['hr-chronicle-1961-11-14-p1.jpg', 'hr-chronstar-1961-05-09-p1.jpg', 'hr-chronicle-1961-10-17-p1.jpg']; texture bank ['hr-chronicle-1961-11-14-p1.jpg', 'hr-chronstar-1961-05-09-p1.jpg', 'hr-chronicle-1961-10-17-p1.jpg']; held out (other issues) ['hr-chronicle-1962-12-11-p3.jpg']; held out (same issue) ['hr-chronicle-1961-11-14-p2.jpg'].

Held out (not used in fitting or texture):
- hr-chronicle-1962-12-11-p3.jpg (1962-12-11): https://tile.loc.gov/image-services/iiif/service:ndnp:msar:batch_msar_obsidian_ver01:data:sn87065526:00383345340:1962121101:0185/full/pct:75/0/default.jpg. Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)
- hr-chronicle-1961-11-14-p2.jpg (1961-11-14): https://tile.loc.gov/image-services/iiif/service:ndnp:msar:batch_msar_obsidian_ver01:data:sn87065526:00383345315:1961111401:0208/full/pct:75/0/default.jpg. Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)

Different publication of the same kind (check only):
- hr-holmes-1961-10-05-p3.jpg (1961-10-05): https://tile.loc.gov/image-services/iiif/service:ndnp:msar:batch_msar_kaolin_ver01:data:sn87065333:00383344906:1961100501:0643/full/pct:75/0/default.jpg. Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)
- hr-holmes-1961-10-05-p2.jpg (1961-10-05): https://tile.loc.gov/image-services/iiif/service:ndnp:msar:batch_msar_kaolin_ver01:data:sn87065333:00383344906:1961100501:0642/full/pct:75/0/default.jpg. Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)
- star-1954-04-28-a6.jpg (1954-04-28): https://tile.loc.gov/image-services/iiif/service:ndnp:dlc:batch_dlc_fidello_ver01:data:sn83045462:00280606820:1954042801:0615/full/pct:50/0/default.jpg. Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)
- harlem-1951-02-09-p2.jpg (1951-02-09): https://tile.loc.gov/image-services/iiif/service:ndnp:mthi:batch_mthi_ismay_ver01:data:sn86075250:0051717905A:1951020901:0046/full/pct:50/0/default.jpg. Licence: Library of Congress, Chronicling America: 'The Library of Congress believes that the newspapers in Chronicling America are in the public domain or have no known copyright restrictions' (newspapers less than 95 years old may contain copyrighted third-party material; only paper statistics and bare-paper texture are kept here)

## science-mechanics-1960-backpage

Aliases: science-mechanics-1960, sm-1960-backpage, mail-order-backpage-1960. Back-of-book mail-order ad pages of a 1960 hobby/science monthly: letterpress on groundwood stock, coarse (~80 lpi) black halftones, heavy inky type. Fitted ruling: 78 lpi at 279 dpi.

Fitted to:
- sm-1960-04-n178.jpg (1960-04): https://archive.org/download/science_and_mechanics_1960_04/page/n178.jpg (item https://archive.org/details/science_and_mechanics_1960_04). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/); 'No Copyright renewal found in Stanford or LOC online databases.'
- sm-1960-04-n206.jpg (1960-04): https://archive.org/download/science_and_mechanics_1960_04/page/n206.jpg (item https://archive.org/details/science_and_mechanics_1960_04). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- sm-1960-04-n214.jpg (1960-04): https://archive.org/download/science_and_mechanics_1960_04/page/n214.jpg (item https://archive.org/details/science_and_mechanics_1960_04). Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)

Pages: fitting ['sm-1960-04-n178.jpg', 'sm-1960-04-n206.jpg', 'sm-1960-04-n214.jpg']; texture bank ['sm-1960-04-n178.jpg', 'sm-1960-04-n206.jpg', 'sm-1960-04-n214.jpg']; held out (other issues) ['sm-1960-02-n170.jpg', 'sm-1960-02-n160.jpg', 'sm-1960-02-n180.jpg']; held out (same issue) ['sm-1960-04-n190.jpg', 'sm-1960-04-n170.jpg', 'sm-1960-04-n200.jpg'].

Held out (not used in fitting or texture):
- sm-1960-02-n170.jpg (1960-02): https://archive.org/download/science_and_mechanics_1960_02_partial/page/n170.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/); 'No Copyright renewal found in Stanford or LOC online databases.'
- sm-1960-02-n160.jpg (1960-02): https://archive.org/download/science_and_mechanics_1960_02_partial/page/n160.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- sm-1960-02-n180.jpg (1960-02): https://archive.org/download/science_and_mechanics_1960_02_partial/page/n180.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- sm-1960-04-n190.jpg (1960-04): https://archive.org/download/science_and_mechanics_1960_04/page/n190.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- sm-1960-04-n170.jpg (1960-04): https://archive.org/download/science_and_mechanics_1960_04/page/n170.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)
- sm-1960-04-n200.jpg (1960-04): https://archive.org/download/science_and_mechanics_1960_04/page/n200.jpg. Licence: Internet Archive item marked Public Domain Mark 1.0 (https://creativecommons.org/publicdomain/mark/1.0/)

Different publication of the same kind (check only):
- amazing-1961-11-p3.jpg (1961-11): https://commons.wikimedia.org/wiki/File:Amazing_Stories_v35n11_(1961-11).djvu (page 3). Licence: Public domain on Wikimedia Commons ({{PD-scan|PD-US-not renewed}})

