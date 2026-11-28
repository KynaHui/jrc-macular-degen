#!/bin/bash
# Downloads MARIO task 1 and DRAC 2022 grading from Zenodo, checks md5, unpacks.
set -e
D=/home/hoilam/eye/data
cd $D/MARIO/download
curl -sL https://zenodo.org/api/records/15270469 -o record.json
for i in $(seq -w 1 14); do
  f=Task_1.zip.0$i
  wget -q -c -O $f "https://zenodo.org/records/15270469/files/$f?download=1"
  want=$(python3 -I -c "import json;d=json.load(open('record.json'));print([x['checksum'][4:] for x in d['files'] if x['key']=='$f'][0])")
  got=$(md5sum $f | cut -d' ' -f1)
  [ "$want" = "$got" ] && echo "ok $f" || { echo "MD5 FAIL $f"; exit 1; }
done
cat Task_1.zip.0?? > Task_1.zip
unzip -q Task_1.zip -d ../task1 && echo "MARIO unzip ok" || { echo "unzip failed, trying 7z"; 7z x -o../task1 Task_1.zip.001 >/dev/null && echo "MARIO 7z ok"; }
echo "MARIO files: $(find ../task1 -type f | wc -l)"
cd $D/DRAC2022/download
curl -sL https://zenodo.org/api/records/10280358 -o record.json
f="C. Diabetic Retinopathy Grading.zip"
wget -q -c -O grading.zip "https://zenodo.org/records/10280358/files/C.%20Diabetic%20Retinopathy%20Grading.zip?download=1"
want=$(python3 -I -c "import json;d=json.load(open('record.json'));print([x['checksum'][4:] for x in d['files'] if x['key']=='$f'][0])")
got=$(md5sum grading.zip | cut -d' ' -f1)
[ "$want" = "$got" ] && echo "ok DRAC" || { echo "MD5 FAIL DRAC"; exit 1; }
unzip -q grading.zip -d ../grading && echo "DRAC unzip ok"
echo "DRAC files: $(find ../grading -type f | wc -l)"
echo ALL DONE
