#!/bin/bash
# Checks the md5 of the 14 MARIO parts against Zenodo, joins them, unpacks, then removes the parts.
set -e
cd /home/hoilam/eye/data/MARIO/download
for i in $(seq -w 1 14); do
  f=Task_1.zip.0$i
  want=$(python3 -I -c "import json;d=json.load(open('record.json'));print([x['checksum'][4:] for x in d['files'] if x['key']=='$f'][0])")
  got=$(md5sum $f | cut -d' ' -f1)
  [ "$want" = "$got" ] && echo "md5 ok $f" || { echo "MD5 FAIL $f"; exit 1; }
done
cat Task_1.zip.0?? > Task_1.zip
if unzip -q Task_1.zip -d ../task1; then echo "unzip ok"; else
  echo "unzip error, trying 7z"; conda run -n amd 7z x -y -o../task1 Task_1.zip >/dev/null && echo "7z ok"; fi
echo "files: $(find ../task1 -type f | wc -l)"
rm -f Task_1.zip Task_1.zip.0??
echo MARIO READY
