#!/usr/bin/env bash
# BTI-Net, its ablations and the compared methods on BUSI, BRISC and HAM10000 with seeds 42, 43 and 44.
#   bash scripts/run_experiments.sh [btinet|ablations|multitask|references|transfer|conflict|diagnosis|folds]   (default: all)
# transfer: DynU-Net against its two single-task versions only, then the negative-transfer report
# conflict: the same for DynU-Net with PCGrad and with CAGrad, against the same two single-task versions
# diagnosis: DynU-Net with mask guidance, with the diagnosis-preserving loss, with both, and the control
# folds: DynU-Net on the five folds of BUSI, how often its two branches contradict each other, then the two repairs
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT="${1:-all}"
DATASETS="BUSI BRISC HAM10000"
SEEDS="42 43 44"

run () {  # run <output group> <name> <command...>
  local group=$1 name=$2; shift 2
  for ds in $DATASETS; do for s in $SEEDS; do
    out="results/$group/$ds/$name/seed$s"
    [ -f "$out/results.json" ] || "$@" "$ds" "$s" "$out"
  done; done
}

btinet () { python -u train_btinet.py "$1" "$2" "$3" ${ABL:-}; }
compared () { python -u train_compared.py "$1" "$M" "$2" "$3"; }

if [[ "$WHAT" == all || "$WHAT" == btinet ]]; then
  ABL= run btinet full btinet
fi
if [[ "$WHAT" == all || "$WHAT" == ablations ]]; then
  for ABL in no_tim no_c2s no_s2c gate_one gate_half no_gsup no_gctx_pres; do
    run ablations "$ABL" btinet
  done
fi
if [[ "$WHAT" == all || "$WHAT" == multitask ]]; then
  for M in mtan mti_net densemtl mtanet mtl_oca aiw dynunet dynunet_pcgrad dynunet_cagrad; do run multitask "$M" compared; done
fi
if [[ "$WHAT" == all || "$WHAT" == references ]]; then
  for M in unet att_unet unet_pp transunet swin_unet missformer stl_seg stl_clf dynunet_seg dynunet_clf; do run references "$M" compared; done
fi
if [[ "$WHAT" == transfer || "$WHAT" == conflict ]]; then
  MTL=dynunet; [[ "$WHAT" == conflict ]] && MTL="dynunet_pcgrad dynunet_cagrad"
  for M in $MTL; do run multitask "$M" compared; done
  for M in dynunet_seg dynunet_clf; do run references "$M" compared; done
  for ds in $DATASETS; do for M in $MTL; do python -u -m analysis.measure_transfer "$ds" --mtl "$M"; done; done
fi
if [[ "$WHAT" == diagnosis ]]; then
  for M in dynunet dynunet_guided dynunet_diag dynunet_guided_diag dynunet_guided_control; do run multitask "$M" compared; done
  for ds in $DATASETS; do python -u -m analysis.compare_variants "$ds"; done
fi
if [[ "$WHAT" == folds ]]; then
  for M in dynunet dynunet_dice dynunet_gate; do
    for k in 0 1 2 3 4; do
      out="results/folds/BUSI/$M/fold$k"
      [ -f "$out/results.json" ] || python -u train_compared.py BUSI "$M" 42 "$out" "$k"
    done
    [ "$M" != dynunet ] || python -u -m analysis.branch_agreement --figure
  done
  python -u -m analysis.compare_fixes
fi
