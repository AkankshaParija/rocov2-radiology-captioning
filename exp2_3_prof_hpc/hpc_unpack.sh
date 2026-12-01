#!/bin/bash
# Run ONCE on the HPC login node, from ~/dl_exps, after copying the zips there.
set -eo pipefail
source ~/rocov2_official_baseline/config.sh
mkdir -p "$WORK/exp_data"
for z in b1_files.zip rocov2_concepts.zip exp2c_inputs.zip; do
  echo "unzipping $z"; unzip -q -o ~/dl_exps/$z -d "$WORK/exp_data"
done
ls "$WORK/exp_data" "$WORK/exp_data/emb_biomedclip" "$WORK/exp_data/exp2c_inputs/exp2_v2"
rm -f ~/dl_exps/*.zip   # free the 10 GB /home quota; the data now lives on /scratch
echo "DATA READY in $WORK/exp_data"
