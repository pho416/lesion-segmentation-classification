#!/usr/bin/env bash
# BTI-Net, its ablations and the compared methods on BUSI, BRISC and HAM10000 with seeds 42, 43 and 44.
#   bash scripts/run_experiments.sh [btinet|ablations|multitask|references|transfer|conflict|diagnosis|folds|frames|versions|quick|strong|encoders]   (default: all)
# transfer: DynU-Net against its two single-task versions only, then the negative-transfer report
# conflict: the same for DynU-Net with PCGrad and with CAGrad, against the same two single-task versions
# diagnosis: DynU-Net with mask guidance, with the diagnosis-preserving loss, with both, and the control
# folds: DynU-Net on the five folds of BUSI, how often its two branches contradict each other, then the two repairs
# frames: the plain U-Net (v0) with three encoders and with MSCF on the five folds of BUSI, then the choice of the frame
# quick: does DynU-Net rely on darkness (needs the weights of its five folds), then the plain U-Net, the same network
#        blind to brightness, and with random brightness in training, on the five folds of BUSI
# strong: the plain U-Net trained as usual and with methods/strong_recipe.py, five folds of BUSI, seed by seed, with
#        their comparison after each seed
# encoders [data set...]: the plain U-Net with four pretrained encoders; BUSI on five folds, with the darkness test of each
#        encoder, BRISC and HAM10000 on their usual partition; a comparison after each data set
# versions <frame>: v0, v1 and v2 of methods/one_output.py with that frame, then their comparison
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT="${1:-all}"
DATASETS="BUSI BRISC HAM10000"
SEEDS="42 43 44"

fold_runs () {  # fold_runs <method> [seed]: the five folds of BUSI, seed 42 unless given
  local k out s="${2:-42}" group=folds
  [ "$s" = 42 ] || group="folds_seed$s"
  for k in 0 1 2 3 4; do
    out="results/$group/BUSI/$1/fold$k"
    [ -f "$out/results.json" ] || python -u train_compared.py BUSI "$1" "$s" "$out" "$k"
  done
}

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
    fold_runs "$M"
    [ "$M" != dynunet ] || python -u -m analysis.branch_agreement --figure
  done
  python -u -m analysis.compare_fixes
fi
if [[ "$WHAT" == frames ]]; then
  for F in effb4 resnet50 convnext effb4_mscf; do fold_runs "v0_$F"; done
  python -u -m analysis.compare_versions --frame
fi
if [[ "$WHAT" == versions ]]; then
  F="${2:?name the frame, e.g. effb4}"
  for V in v0 v1 v2; do fold_runs "${V}_$F"; done
  python -u -m analysis.compare_versions "$F"
fi
if [[ "$WHAT" == quick ]]; then
  python -u -m analysis.darkness_test dynunet || echo "darkness test not done: see the message above"
  for M in v0_effb4 v0_effb4_struct v0_effb4_bright v0_effb4_invert; do fold_runs "$M"; done
  python -u -m analysis.quick_tests
fi
if [[ "$WHAT" == strong ]]; then
  for S in $SEEDS; do
    for M in v0_effb4 v0_effb4_strong; do fold_runs "$M" "$S"; done
    python -u -m analysis.compare_strong
  done
fi
if [[ "$WHAT" == encoders ]]; then
  shift
  SEEDS=42
  for D in ${@:-BUSI BRISC HAM10000}; do
    for E in effb4 resnet50 convnext convnext_dino; do
      M="v0_$E"
      if [[ "$D" == BUSI ]]; then
        fold_runs "$M"
        [ -f "results/agreement/BUSI_darkness_$M.json" ] || python -u -m analysis.darkness_test "$M"
      else
        DATASETS="$D" run encoders "$M" compared
      fi
    done
    python -u -m analysis.compare_encoders
  done
fi
