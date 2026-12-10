#!/bin/bash
# Fetch open-license ancient-language and comparative-linguistics corpora.
# Everything lands on the SSD, never the 54 GB root disk.
# Resumable: existing files/directories are skipped.
set -u

DST=/media/shashwath/subbu/big700/NovelModel/ie_dlen/data/corpora/raw
LOG="$DST/fetch.log"
mkdir -p "$DST"/{gretil,dcs,wals,unimorph,perseus,ud,glottolog,lexibank,lexicon}
exec >>"$LOG" 2>&1
echo "===== fetch start $(date -Is) ====="

fetch() {
  url="$1"; out="$2"
  if [ -s "$out" ]; then echo "skip  $out"; return 0; fi
  echo "get   $url"
  curl -fL --retry 5 --retry-delay 5 --connect-timeout 20 \
       --max-time 1800 -o "$out.part" "$url" || {
    echo "FAIL  $url"; rm -f "$out.part"; return 1; }
  mv "$out.part" "$out"
  echo "ok    $out $(du -h "$out" | cut -f1)"
}

clone() {
  repo="$1"; dir="$2"
  if [ -d "$dir/.git" ]; then echo "skip  $dir"; return 0; fi
  echo "clone $repo"
  git clone --depth 1 --single-branch "https://github.com/$repo.git" "$dir" || {
    echo "FAIL  $repo"; return 1; }
}

# --- Sanskrit and other Indic languages ---------------------------------
fetch https://gretil.sub.uni-goettingen.de/gretil/1_sanskr.zip "$DST/gretil/1_sanskr.zip"
fetch https://gretil.sub.uni-goettingen.de/gretil/2_pali.zip   "$DST/gretil/2_pali.zip"
fetch https://gretil.sub.uni-goettingen.de/gretil/2_prakrt.zip "$DST/gretil/2_prakrt.zip"
for z in "$DST"/gretil/*.zip; do
  [ -s "$z" ] || continue
  echo "unzip $z"
  unzip -q -o "$z" -d "$DST/gretil" || echo "FAIL unzip $z"
done
clone ambuda-org/dcs            "$DST/dcs/ambuda-dcs"
clone cltk/sanskrit_text_dcs    "$DST/dcs/cltk-dcs"
clone sanskrit-lexicon/MWS      "$DST/lexicon/MWS"

# --- Typology, genealogy, loanwords, concepts ---------------------------
clone cldf-datasets/wals        "$DST/wals/wals"
clone glottolog/glottolog-cldf  "$DST/glottolog/glottolog-cldf"
clone concepticon/concepticon-data "$DST/lexibank/concepticon-data"
clone lexibank/abvd             "$DST/lexibank/abvd"
clone lexibank/wold             "$DST/lexibank/wold"

# --- Morphology and parsed classical texts ------------------------------
for code in san lat grc; do
  clone "unimorph/$code" "$DST/unimorph/$code"
done
clone PerseusDL/canonical-greekLit "$DST/perseus/canonical-greekLit"
clone PerseusDL/canonical-latinLit "$DST/perseus/canonical-latinLit"

# --- Universal Dependencies treebanks -----------------------------------
for tb in UD_Sanskrit-Vedic UD_Latin-Perseus UD_Ancient_Greek-Perseus \
          UD_Gothic UD_Old_Church_Slavonic; do
  clone "UniversalDependencies/$tb" "$DST/ud/$tb"
done

# --- Monier-Williams dictionary -----------------------------------------
# The download page does not expose stable hrefs, so try the known
# locations and fall back to the source repository clone above.
if [ ! -s "$DST/lexicon/mw.txt" ]; then
  for u in \
    "https://www.sanskrit-lexicon.uni-koeln.de/scans/MWScan/2020/downloads/mwtxt.zip" \
    "https://www.sanskrit-lexicon.uni-koeln.de/scans/MWScan/2020/web/webtc/mwtxt.zip" \
    "https://www.sanskrit-lexicon.uni-koeln.de/scans/MWScan/2020/web/webtc/downloads/mwtxt.zip"; do
    if fetch "$u" "$DST/lexicon/mwtxt.zip"; then
      unzip -q -o "$DST/lexicon/mwtxt.zip" -d "$DST/lexicon" \
        && { [ -s "$DST/lexicon/mw.txt" ] && break; }
    fi
  done
fi

echo "===== sizes ====="
du -sh "$DST"/* | sort -h
echo "===== fetch done $(date -Is) ====="
